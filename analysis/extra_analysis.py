"""
Tables for the extra experiments (E7c, E7d, E10, E11, E12, self-AWQ, traces), each next to the
prediction that was written down before it ran (results/extra/predictions.json).

  python -m benchmarks.metrics && python analysis/extra_analysis.py
Writes results/extra/*.csv and results/extra/extra_summary.md
"""
import json
import pathlib
import re

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
X = ROOT / "results" / "extra"
X.mkdir(parents=True, exist_ok=True)
S = pd.read_csv(ROOT / "results" / "summary.csv")
md = ["# Extra experiments: predictions vs measurements\n"]
pred = json.loads((X / "predictions.json").read_text()) if (X / "predictions.json").exists() else {}
status = json.loads((X / "status.json").read_text()) if (X / "status.json").exists() else {}


def have(cfg):
    return cfg in set(S.config)


def v(cfg, u, col="out_tok_per_s_mean"):
    d = S[(S.config == cfg) & (S.users == u)]
    return float(d[col].iloc[0]) if len(d) else np.nan


def users(cfg):
    return sorted(S[S.config == cfg].users.unique())


def table(df):
    try:
        return df.round(3).to_markdown(index=False) + "\n"
    except ImportError:                       # tabulate not installed
        return "```\n" + df.round(3).to_string(index=False) + "\n```\n"


def section(key, title, df=None, note=None):
    md.append(f"\n## {title}\n")
    if key in pred:
        md.append(f"**Prediction (written before the run):** {pred[key]}\n")
    if df is not None and len(df):
        df.to_csv(X / f"{key}.csv", index=False)
        md.append(table(df))
    elif df is not None:
        md.append("_No measurements._\n")
    if note:
        md.append(note + "\n")


# ------------------------------------------------------------------ two GPUs: split / pipeline / copy
ONE16 = "C7_control_fp16" if have("C7_control_fp16") else "E3_vllm_fp16"
ONE4 = "C8_control_awq" if have("C8_control_awq") else "E4_vllm_awq"
rows = []
for u in sorted(set(users("E7c_vllm_awq_tp2")) | set(users("E7d_vllm_fp16_pp2")) | set(users("E7a_vllm_fp16_tp2"))):
    r = {"users": u, "fp16_1gpu": v(ONE16, u), "fp16_tp2": v("E7a_vllm_fp16_tp2", u),
         "fp16_pp2": v("E7d_vllm_fp16_pp2", u), "fp16_replicas": v("E7b_vllm_fp16_2replicas", u),
         "awq_1gpu": v(ONE4, u), "awq_tp2": v("E7c_vllm_awq_tp2", u)}
    for k in ("fp16_tp2", "fp16_pp2", "fp16_replicas"):
        r[f"{k}_speedup"] = r[k] / r["fp16_1gpu"]
    r["awq_tp2_speedup"] = r["awq_tp2"] / r["awq_1gpu"]
    for k in ("fp16_1gpu", "fp16_tp2", "fp16_pp2", "awq_1gpu", "awq_tp2"):
        cfg = {"fp16_1gpu": ONE16, "fp16_tp2": "E7a_vllm_fp16_tp2", "fp16_pp2": "E7d_vllm_fp16_pp2",
               "awq_1gpu": ONE4, "awq_tp2": "E7c_vllm_awq_tp2"}[k]
        r[f"{k}_tpot_ms"] = 1000 * v(cfg, u, "tpot_mean_mean")
        r[f"{k}_ttft_p95_s"] = v(cfg, u, "ttft_p95_mean")
    rows.append(r)
section("E7c", "4-bit model split over two GPUs (E7c) and pipeline parallelism (E7d)", pd.DataFrame(rows),
        f"One-GPU references: {ONE16} and {ONE4} (same-session controls when available). "
        "Speed-up = throughput / one-GPU throughput at the same number of users (strong scaling); "
        "efficiency = speed-up / 2.")
if "E7d" in pred:
    md.append(f"\n**E7d prediction:** {pred['E7d']}\n")

# ------------------------------------------------------------------ self-quantisation
sq = X / "selfawq.json"
if sq.exists():
    q = json.loads(sq.read_text())
    ppl_v = ROOT / "results" / "eval"
    vllm_self = next((json.loads(p.read_text())["perplexity"] for p in ppl_v.glob("ppl_*selfawq*.json")), np.nan)
    get = lambda k: (q.get(k) or {}).get("perplexity", np.nan) if isinstance(q.get(k), dict) else np.nan
    tab = pd.DataFrame([
        {"model": "16-bit (Qwen)", "ppl_hf": get("ppl_fp16_hf"), "ppl_vllm": 9.51},
        {"model": "AWQ by Qwen", "ppl_hf": np.nan, "ppl_vllm": 10.14},
        {"model": "AWQ by me (saved checkpoint)", "ppl_hf": get("ppl_selfawq_hf"), "ppl_vllm": vllm_self},
        {"model": "AWQ by me (in memory, fallback)", "ppl_hf": get("ppl_selfawq_inmemory"), "ppl_vllm": np.nan},
    ])
    speed = pd.DataFrame([{"users": u, "qwen_awq_tok_s": v(ONE4, u), "self_awq_tok_s": v("E4s_vllm_selfawq", u),
                           "ratio": v("E4s_vllm_selfawq", u) / v(ONE4, u)} for u in users("E4s_vllm_selfawq")])
    section("E4s", "Quantising the model myself (llm-compressor AWQ)", tab,
            f"Quantisation took {q.get('quantise_seconds', float('nan')) / 60:.1f} min on one T4; checkpoint "
            f"{q.get('checkpoint_bytes', float('nan')) / 2**30:.2f} GiB; recipe API: {q.get('recipe_api')}; "
            f"llm-compressor {q.get('llmcompressor')}; calibration: {q.get('calibration')}.")
    if len(speed):
        speed.to_csv(X / "E4s_speed.csv", index=False)
        md.append(table(speed))
else:
    section("E4s", "Quantising the model myself (llm-compressor AWQ)", pd.DataFrame())

# ------------------------------------------------------------------ prompt work per step
rows = []
for cfg in sorted(c for c in S.config.unique() if c.startswith("E10_")):
    mbt = int(re.search(r"mbt(\d+)", cfg).group(1))
    for u in users(cfg):
        rows.append({"max_batched_tokens": mbt, "users": u, "tok_s": v(cfg, u),
                     "ttft_p50_s": v(cfg, u, "ttft_p50_mean"), "ttft_p95_s": v(cfg, u, "ttft_p95_mean"),
                     "tpot_ms": 1000 * v(cfg, u, "tpot_mean_mean"),
                     "worst_gap_p95_ms": 1000 * v(cfg, u, "itl_max_p95_mean")})
section("E10", "How much prompt work goes into one step (long ~2k-token prompts)",
        pd.DataFrame(rows).sort_values(["users", "max_batched_tokens"]) if rows else pd.DataFrame(),
        "worst_gap = the longest pause between two tokens of one answer (p95 over requests): "
        "the stall other users feel while a long prompt is processed.")

# ------------------------------------------------------------------ expert parallelism
rows = []
for u in sorted(set(users("E11a_olmoe_tp2")) | set(users("E11b_olmoe_tp2_ep"))):
    rows.append({"users": u, "tp_tok_s": v("E11a_olmoe_tp2", u), "ep_tok_s": v("E11b_olmoe_tp2_ep", u),
                 "ep_vs_tp": v("E11b_olmoe_tp2_ep", u) / v("E11a_olmoe_tp2", u),
                 "tp_tpot_ms": 1000 * v("E11a_olmoe_tp2", u, "tpot_mean_mean"),
                 "ep_tpot_ms": 1000 * v("E11b_olmoe_tp2_ep", u, "tpot_mean_mean")})
section("E11", "Expert parallelism vs tensor parallelism (OLMoE-1B-7B, 64 experts, 8 active)", pd.DataFrame(rows))


# ------------------------------------------------------------------ speculative decoding
def acceptance(cfg):
    txt = "".join(p.read_text(errors="ignore") for p in (ROOT / "results" / "logs").glob(f"{cfg}_server*.log"))
    rate = [float(x) for x in re.findall(r"[Aa]cceptance rate:\s*([\d.]+)%", txt)]
    length = [float(x) for x in re.findall(r"[Mm]ean acceptance length:\s*([\d.]+)", txt)]
    return (np.mean(rate) if rate else np.nan), (np.mean(length) if length else np.nan)


rows = []
for cfg in ("E12a_spec_draft", "E12b_spec_ngram"):
    acc, ln = acceptance(cfg)
    for u in users(cfg):
        rows.append({"method": cfg.split("_")[-1], "users": u, "tok_s": v(cfg, u), "baseline_tok_s": v(ONE16, u),
                     "speedup": v(cfg, u) / v(ONE16, u), "tpot_ms": 1000 * v(cfg, u, "tpot_mean_mean"),
                     "baseline_tpot_ms": 1000 * v(ONE16, u, "tpot_mean_mean"),
                     "acceptance_pct": acc, "mean_accepted_len": ln})
section("E12", "Speculative decoding (0.5B draft model, and n-gram lookup)", pd.DataFrame(rows),
        f"Baseline: {ONE16}. Caveat: requests use ignore_eos, so text after the natural end of an answer "
        "often repeats, which can inflate acceptance (especially for n-gram).")

# ------------------------------------------------------------------ traces
tr = X / "trace_summary.csv"
section("F", "Traced runs (PyTorch profiler / CUPTI)", pd.read_csv(tr) if tr.exists() else pd.DataFrame(),
        "gpu_busy_pct = union of GPU kernel time / wall time over the ~2 s window. "
        "comm_mean_us = mean duration of one NCCL kernel (includes waiting for the other GPU).")

md.append("\n## Run status (every step, including failures)\n")
for k, s_ in status.items():
    md.append(f"- **{k}**: {s_.get('status')} ({s_.get('minutes', 0):.0f} min). {s_.get('error', '')}")
    if s_.get("status") != "ok" and s_.get("log_tail"):
        md.append("```\n" + s_["log_tail"][-1500:] + "\n```")
(X / "extra_summary.md").write_text("\n".join(md))
print("\n".join(md))
print(f"\nwrote {X / 'extra_summary.md'}")
