"""
Roofline view of every measured configuration on one Tesla T4.

For each point:
  arithmetic intensity I = FLOPs per step / bytes read per step
      decode step with B users:  FLOPs = B x 2P,  bytes = weight bytes + B x (avg context) x KV bytes/token
      prefill of n tokens:       FLOPs = n x 2P,  bytes = weight bytes
  achieved performance      = tokens/s x 2P
  roof at I                 = min(peak compute, peak bandwidth x I)

  python -m benchmarks.metrics && python analysis/roofline.py
Writes results/roofline.csv and plots/roofline.png
"""
import json
import os
import pathlib

os.environ["MPLBACKEND"] = "Agg"
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
PEAK_FLOPS, PEAK_BW = 65e12, 320e9        # T4 datasheet: fp16 tensor FLOP/s, memory bytes/s
P = 3.09e9                                 # Qwen2.5-3B parameters
FLOP_PER_TOKEN = 2 * P
KV_PER_TOKEN = 36864                       # bytes, Eq. (2) of the report
AVG_CONTEXT = 110 + 64                     # mean prompt + half of the 128 generated tokens
GIB = 2 ** 30
WEIGHTS = {"fp16": 5.79 * GIB, "awq": 1.95 * GIB}   # from the vLLM "Model loading took" log lines
USERS = [1, 8, 32, 128]

INK, MUTED, GRID = "#1E252B", "#5A6B72", "#DDE5E8"
SERIES = {  # colour + marker: identity never relies on colour alone
    "vLLM 16-bit decode": ("#12A08A", "o"),
    "vLLM 4-bit (AWQ) decode": ("#E8A33D", "s"),
    "Naive baseline decode": ("#D0563E", "D"),
    "Prefill, 512-token prompt": ("#5468D4", "^"),
}


def roof(i):
    return np.minimum(PEAK_FLOPS, PEAK_BW * np.asarray(i, dtype=float))


def points():
    s = pd.read_csv(ROOT / "results" / "summary.csv")
    prof = json.loads((ROOT / "results" / "profiling" / "prefill_decode.json").read_text())

    def tps(cfg, u):
        return float(s[(s.config == cfg) & (s.users == u)].out_tok_per_s_mean.iloc[0])

    rows = []
    for u in USERS:
        # single-user 16-bit value from the same-session control (see report, Section 6.4)
        cfg16 = "C3_control_nocache" if u == 1 and "C3_control_nocache" in set(s.config) else "E3_vllm_fp16"
        for name, cfg, w in [("vLLM 16-bit decode", cfg16, WEIGHTS["fp16"]),
                             ("vLLM 4-bit (AWQ) decode", "E4_vllm_awq", WEIGHTS["awq"])]:
            rows.append({"series": name, "users": u,
                         "intensity": u * FLOP_PER_TOKEN / (w + u * AVG_CONTEXT * KV_PER_TOKEN),
                         "achieved": tps(cfg, u) * FLOP_PER_TOKEN})
    wb = prof["weight_bytes"]
    rows.append({"series": "Naive baseline decode", "users": 1,
                 "intensity": FLOP_PER_TOKEN / (wb + (prof["prompt_len"] + prof["gen"] / 2) * KV_PER_TOKEN),
                 "achieved": prof["decode_tok_per_s"] * FLOP_PER_TOKEN})
    n = prof["prompt_len"]
    rows.append({"series": "Prefill, 512-token prompt", "users": 1,
                 "intensity": n * FLOP_PER_TOKEN / wb, "achieved": prof["prefill_tok_per_s"] * FLOP_PER_TOKEN})
    df = pd.DataFrame(rows)
    df["roof"] = roof(df.intensity)
    df["fraction_of_roof"] = df.achieved / df.roof
    df["bound_by"] = np.where(df.intensity < PEAK_FLOPS / PEAK_BW, "memory", "compute")
    return df


def plot(df, path, dpi=200, figsize=(7.2, 4.6), base=11, small=9, label_users=(1, 8, 32, 128),
         roof_label_xy=(1.6, 0.85)):
    """base/small = font sizes; the slide version uses a smaller canvas with larger text."""
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": base})
    fig, ax = plt.subplots(figsize=figsize)
    ridge = PEAK_FLOPS / PEAK_BW
    xi = np.logspace(np.log10(0.35), 3.2, 300)
    ax.plot(xi, roof(xi) / 1e12, color=INK, lw=2, zorder=2)
    ax.axvline(ridge, color=MUTED, lw=1, ls=(0, (3, 3)), zorder=1)
    ax.text(ridge * 1.08, 0.075, f"ridge ≈ {ridge:.0f} FLOP/byte", color=MUTED, fontsize=small + 0.5)
    ax.text(*roof_label_xy, "memory roof: 320 GB/s", color=MUTED, fontsize=small + 0.5, rotation=31)
    ax.text(340, 75, "compute roof: 65 TFLOP/s", color=MUTED, fontsize=small + 0.5)

    for name, (col, mk) in SERIES.items():
        d = df[df.series == name].sort_values("intensity")
        if len(d) > 1:
            ax.plot(d.intensity, d.achieved / 1e12, color=col, lw=2, zorder=3)
        ax.scatter(d.intensity, d.achieved / 1e12, color=col, marker=mk, s=70, zorder=4,
                   edgecolors="white", linewidths=1.5, label=name)
        for _, r in d.iterrows():
            if name.startswith("vLLM") and r.users not in label_users:
                continue
            if name.startswith("vLLM"):
                lab = f"{int(r.users)} user" + ("s" if r.users > 1 else "")
                # 16-bit labels sit above-left of their point, 4-bit labels below-right
                if "16-bit" in name:
                    off, ha = ((0, 11), "center") if r.users == 128 else ((6, 5), "left")
                else:
                    off, ha = (8, -15), "left"
                ax.annotate(lab, (r.intensity, r.achieved / 1e12), textcoords="offset points",
                            xytext=off, fontsize=small, color=INK, ha=ha, zorder=3.5,
                            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.9))
            else:
                left = name.startswith("Naive")        # keep clear of the 16-bit "1 user" label
                ax.annotate(f"{100 * r.fraction_of_roof:.0f}% of roof", (r.intensity, r.achieved / 1e12),
                            textcoords="offset points", xytext=(9, -12) if left else (9, -10), fontsize=small,
                            color=INK, ha="left")

    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(0.35, 1600); ax.set_ylim(0.06, 150)
    ax.set_xlabel("arithmetic intensity (FLOPs per byte read from memory)", color=INK)
    ax.set_ylabel("achieved TFLOP/s", color=INK)
    ax.tick_params(colors=MUTED)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(GRID)
    ax.grid(True, which="major", color=GRID, lw=0.6)
    ax.legend(loc="upper left", fontsize=small, frameon=False, borderaxespad=0.2)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def main():
    df = points()
    df.to_csv(ROOT / "results" / "roofline.csv", index=False)
    plot(df, ROOT / "plots" / "roofline.png")
    plot(df, ROOT / "plots" / "roofline_slide.png", figsize=(6.2, 3.95), base=12.5, small=10.5,
         label_users=(1, 128), roof_label_xy=(0.5, 0.5))
    show = df.assign(intensity=df.intensity.round(1), achieved_TFLOPs=(df.achieved / 1e12).round(3),
                     roof_TFLOPs=(df.roof / 1e12).round(2), pct_of_roof=(100 * df.fraction_of_roof).round(1))
    print(show[["series", "users", "intensity", "achieved_TFLOPs", "roof_TFLOPs", "pct_of_roof", "bound_by"]]
          .to_string(index=False))
    print("wrote results/roofline.csv, plots/roofline.png and plots/roofline_slide.png")


if __name__ == "__main__":
    main()
