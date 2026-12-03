"""
Prompt sets for the extra experiments (run once; commit the .jsonl files).

  python scripts/make_extra_prompts.py

  prompts/long_2k.jsonl           100 long prompts (~2,000 tokens): several Dolly contexts + "summarise".
                                  Used by E10 (how much prompt work goes into one step). With the short
                                  Dolly prompts (median 45 tokens) prompt work is too small to matter.
  prompts/dolly_200_olmoe.jsonl   the SAME 200 Dolly instructions as prompts/dolly_200.jsonl (same seed,
                                  same filter), formatted with OLMoE's own chat template. Used by E11.
"""
import json
import pathlib
import random

from datasets import load_dataset
from transformers import AutoTokenizer

HERE = pathlib.Path(__file__).resolve().parent.parent / "prompts"
QWEN = "Qwen/Qwen2.5-3B-Instruct"
OLMOE = "allenai/OLMoE-1B-7B-0924-Instruct"


def chat(tok, content):
    return tok.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                   add_generation_prompt=True)


def main(seed=42, n_long=100, target=2000, n_dolly=200, max_input=1024):
    qtok = AutoTokenizer.from_pretrained(QWEN)
    ds = load_dataset("databricks/databricks-dolly-15k", split="train")

    # 1) long prompts: concatenate contexts until ~target tokens
    rng = random.Random(seed)
    ctx = [r["context"].strip() for r in ds if len(r["context"].strip()) > 200]
    out = []
    while len(out) < n_long:
        parts, body = [], ""
        while True:
            parts.append(rng.choice(ctx))
            body = "Here are some notes:\n\n" + "\n\n---\n\n".join(parts) + \
                   "\n\nSummarise the key points of these notes in a few sentences."
            n = len(qtok(chat(qtok, body)).input_ids)
            if n >= target:
                break
        if n <= target + 600:              # keep the length tight so every request does similar work
            out.append({"prompt": chat(qtok, body), "input_tokens": n})
    with open(HERE / "long_2k.jsonl", "w") as f:
        for o in out:
            f.write(json.dumps(o) + "\n")
    lens = sorted(o["input_tokens"] for o in out)
    print(f"long_2k.jsonl: {len(out)} prompts, tokens min={lens[0]} median={lens[len(lens) // 2]} max={lens[-1]}")

    # 2) the same Dolly selection as prompts/make_prompts.py, in OLMoE's chat format
    otok = AutoTokenizer.from_pretrained(OLMOE)
    sel = []
    for ex in ds.shuffle(seed=seed):
        content = ex["instruction"] + (f"\n\nContext:\n{ex['context']}" if ex["context"].strip() else "")
        if len(qtok(chat(qtok, content)).input_ids) > max_input:   # same filter as the Qwen set
            continue
        p = chat(otok, content)
        sel.append({"prompt": p, "input_tokens": len(otok(p).input_ids), "category": ex["category"]})
        if len(sel) == n_dolly:
            break
    with open(HERE / "dolly_200_olmoe.jsonl", "w") as f:
        for o in sel:
            f.write(json.dumps(o) + "\n")
    lens = sorted(o["input_tokens"] for o in sel)
    print(f"dolly_200_olmoe.jsonl: {len(sel)} prompts, tokens median={lens[len(lens) // 2]}")


if __name__ == "__main__":
    main()
