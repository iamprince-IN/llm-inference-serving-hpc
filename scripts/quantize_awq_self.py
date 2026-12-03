"""
Quantise Qwen2.5-3B-Instruct to 4-bit AWQ myself (llm-compressor), then check the result.

  CUDA_VISIBLE_DEVICES=0 python scripts/quantize_awq_self.py --out /tmp/qwen3b-selfawq

Why: the main runs used Qwen's own AWQ checkpoint, so "who did the quantisation, and can it be done
and checked?" had no first-hand answer. Here I run AWQ end to end and check it two ways:
  1. perplexity of the 16-bit model and of MY saved 4-bit checkpoint, same code, same WikiText-2
     windows as eval/perplexity.py (100 non-overlapping windows of 1,024 tokens), computed in
     Hugging Face Transformers so it works even if vLLM cannot load the checkpoint on a T4;
  2. (in the notebook) serving it with vLLM and benchmarking it against Qwen's AWQ checkpoint.

Calibration data: 128 blocks of 512 tokens from the Pile validation set (what AutoAWQ uses by
default). Deliberately NOT WikiText, which is the evaluation set.
Scheme: 4-bit weights, groups of 128, with zero points (W4A16_ASYM) = the same format as Qwen's AWQ.

Writes results/extra/selfawq.json
"""
import argparse
import json
import math
import pathlib
import time

import torch
import torch.nn.functional as F
from datasets import Dataset, load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "extra"


def wikitext_windows(tok, W=1024, n=100):
    try:
        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    except Exception:
        ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    ids = tok("\n\n".join(ds["text"])).input_ids          # same text and split as eval/perplexity.py
    return [ids[i:i + W] for i in range(0, len(ids) - W + 1, W)][:n]


@torch.no_grad()
def perplexity(model, windows):
    dev = next(p for p in model.parameters() if p.device.type == "cuda").device \
        if any(p.device.type == "cuda" for p in model.parameters()) else torch.device("cuda:0")
    nll, n, t0 = 0.0, 0, time.time()
    for w in windows:
        x = torch.tensor([w], device=dev)
        logits = model(x).logits[0, :-1].float()
        nll += F.cross_entropy(logits, x[0, 1:], reduction="sum").item()
        n += len(w) - 1
    return {"perplexity": math.exp(nll / n), "tokens_scored": n, "seconds": time.time() - t0}


def calibration(tok, n_samples=128, seq_len=512):
    ds = load_dataset("mit-han-lab/pile-val-backup", split="validation", streaming=True)
    buf, blocks = [], []
    for ex in ds:
        buf.extend(tok(ex["text"].strip()).input_ids)
        while len(buf) >= seq_len and len(blocks) < n_samples:
            blocks.append(buf[:seq_len])
            buf = buf[seq_len:]
        if len(blocks) == n_samples:
            break
    return Dataset.from_dict({"input_ids": blocks, "attention_mask": [[1] * seq_len for _ in blocks]})


def build_recipe(scheme):
    from llmcompressor.modifiers.awq import AWQModifier
    fields = getattr(AWQModifier, "model_fields", {})
    if "scheme" in fields:      # one-modifier API
        return AWQModifier(ignore=["lm_head"], scheme=scheme, targets=["Linear"]), "AWQModifier(scheme)"
    from llmcompressor.modifiers.quantization import QuantizationModifier   # two-modifier API
    return [AWQModifier(), QuantizationModifier(ignore=["lm_head"], scheme=scheme, targets=["Linear"])], \
        "AWQModifier + QuantizationModifier"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--out", default="/tmp/qwen3b-selfawq")
    ap.add_argument("--scheme", default="W4A16_ASYM")
    ap.add_argument("--samples", type=int, default=128)
    ap.add_argument("--seq-len", type=int, default=512)
    a = ap.parse_args()
    try:
        from llmcompressor import oneshot
    except ImportError:
        from llmcompressor.transformers import oneshot
    import llmcompressor

    OUT.mkdir(parents=True, exist_ok=True)
    res = {"model": a.model, "scheme": a.scheme, "calibration": f"pile-val-backup, {a.samples} x {a.seq_len} tokens",
           "llmcompressor": getattr(llmcompressor, "__version__", None), "torch": torch.__version__}
    tok = AutoTokenizer.from_pretrained(a.model)
    windows = wikitext_windows(tok)

    # T4 has no bf16, so everything runs in fp16, exactly as vLLM does
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float16, device_map="cuda:0")
    res["ppl_fp16_hf"] = perplexity(model, windows)
    print("fp16:", res["ppl_fp16_hf"])

    recipe, res["recipe_api"] = build_recipe(a.scheme)
    calib = calibration(tok, a.samples, a.seq_len)
    t0 = time.time()
    oneshot(model=model, dataset=calib, recipe=recipe, max_seq_length=a.seq_len,
            num_calibration_samples=a.samples)
    res["quantise_seconds"] = time.time() - t0
    print(f"quantised in {res['quantise_seconds'] / 60:.1f} min")
    try:   # the in-memory model applies quantise-dequantise in its forward pass: a fallback check
        res["ppl_selfawq_inmemory"] = perplexity(model, windows)
    except Exception as e:
        res["ppl_selfawq_inmemory"] = f"failed: {type(e).__name__}: {e}"[:300]
    (OUT / "selfawq.json").write_text(json.dumps(res, indent=2))     # partial result, in case saving fails

    model.save_pretrained(a.out, save_compressed=True)
    tok.save_pretrained(a.out)
    res["checkpoint_bytes"] = sum(p.stat().st_size for p in pathlib.Path(a.out).glob("*.safetensors"))
    print(f"saved {res['checkpoint_bytes'] / 2**30:.2f} GiB to {a.out}")

    # Check the artifact that will be deployed, not the in-memory model
    del model
    torch.cuda.empty_cache()
    try:
        q = AutoModelForCausalLM.from_pretrained(a.out, torch_dtype=torch.float16, device_map="cuda:0")
        res["ppl_selfawq_hf"] = perplexity(q, windows)
        res["ppl_selfawq_source"] = "reloaded saved checkpoint"
    except Exception as e:
        res["ppl_selfawq_hf"] = None
        res["ppl_selfawq_error"] = f"{type(e).__name__}: {e}"[:400]
    print("self-AWQ:", res.get("ppl_selfawq_hf"))
    (OUT / "selfawq.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
