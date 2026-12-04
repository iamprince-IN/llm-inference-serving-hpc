"""
All figures for the report (vector PDF, column width) and the slides (PNG, larger type), from the
committed results only.

  python -m benchmarks.metrics && python analysis/paper_figures.py
Writes plots/paper/*.pdf and plots/slides/*.png

Colour follows the configuration in every figure (never its rank):
  HF baseline grey, vLLM 16-bit blue, vLLM 4-bit red, 16-bit split (TP) green,
  4-bit split (TP) purple, two copies ochre, pipeline black.
"""
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager

ROOT = pathlib.Path(__file__).resolve().parent.parent
S = pd.read_csv(ROOT / "results" / "summary.csv")
OUT_P, OUT_S = ROOT / "plots" / "paper", ROOT / "plots" / "slides"
OUT_P.mkdir(parents=True, exist_ok=True)
OUT_S.mkdir(parents=True, exist_ok=True)

# Palatino-like serif to match the report (TeX Gyre Pagella); falls back to DejaVu Serif
for f in pathlib.Path("/usr/share/texmf/fonts/opentype/public/tex-gyre").glob("texgyrepagella-*.otf"):
    font_manager.fontManager.addfont(str(f))
SERIF = "TeX Gyre Pagella" if any("Pagella" in f.name for f in font_manager.fontManager.ttflist) else "DejaVu Serif"

INK, MUTED, GRID = "#1F2328", "#6A737D", "#E3E6E8"
C = {"hf": "#555555", "fp16": "#2B63A8", "awq": "#C0462B", "tp16": "#2A8A5C", "tp4": "#7A55B0",
     "rep": "#D08C1E", "pp": "#1F2328"}
MK = {"hf": "D", "fp16": "o", "awq": "s", "tp16": "^", "tp4": "v", "rep": "P", "pp": "X"}
NAME = {"hf": "HF baseline", "fp16": "vLLM 16-bit", "awq": "vLLM 4-bit", "tp16": "16-bit, split over 2 GPUs",
        "tp4": "4-bit, split over 2 GPUs", "rep": "two copies (2 GPUs)", "pp": "pipeline (2 GPUs)"}
CFG = {"hf": "E0_hf_fp16", "fp16": "E3_vllm_fp16", "awq": "E4_vllm_awq", "tp16": "E7a_vllm_fp16_tp2",
       "tp4": "E7c_vllm_awq_tp2", "rep": "E7b_vllm_fp16_2replicas", "pp": "E7d_vllm_fp16_pp2"}

STYLE = {"paper": dict(w=3.45, h=2.35, fs=8, lw=1.3, ms=4.2, dpi=300, ext="pdf", out=OUT_P),
         "slide": dict(w=6.4, h=3.7, fs=13, lw=2.2, ms=7.5, dpi=200, ext="png", out=OUT_S)}


def val(cfg, u, col="out_tok_per_s_mean"):
    d = S[(S.config == cfg) & (S.users == u)]
    return float(d[col].iloc[0]) if len(d) else np.nan


def users(cfg):
    return sorted(S[S.config == cfg].users.unique())


def series(cfg, col="out_tok_per_s_mean", fix1=None):
    us = users(cfg)
    ys = [val(cfg, u, col) for u in us]
    if fix1 and 1 in us:                      # same-session control replaces the single-user outlier
        ys[us.index(1)] = val(fix1, 1, col)
    return np.array(us, float), np.array(ys, float)


def setup(st, w=None, h=None, ncols=1):
    s = STYLE[st]
    plt.rcParams.update({"font.family": SERIF, "font.size": s["fs"], "axes.edgecolor": GRID,
                         "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.titlesize": s["fs"], "legend.fontsize": s["fs"] - 1, "pdf.fonttype": 3})
    fig, ax = plt.subplots(1, ncols, figsize=(w or s["w"], h or s["h"]))
    for a in np.atleast_1d(ax):
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
        a.grid(True, color=GRID, lw=0.6)
        a.set_axisbelow(True)
    return fig, ax, s


def save(fig, name, s):
    fig.tight_layout(pad=0.3)
    fig.savefig(s["out"] / f"{name}.{s['ext']}", dpi=s["dpi"])
    plt.close(fig)


def users_axis(ax, ticks=(1, 2, 4, 8, 16, 32, 64, 128)):
    ax.set_xscale("log", base=2)
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(t) for t in ticks])
    ax.set_xlabel("concurrent users")


def line(ax, key, x, y, s, label=None, ls="-", **kw):
    ax.plot(x, y, ls, color=C[key], lw=s["lw"], marker=MK[key], ms=s["ms"], mec="white", mew=0.8,
            label=label if label is not None else NAME[key], **kw)


# ----------------------------------------------------------------------------- figures
def fig_wait(st):
    fig, ax, s = setup(st)
    for k, fix in (("hf", None), ("fp16", "C3_control_nocache"), ("awq", None), ("tp4", None)):
        x, y = series(CFG[k], "ttft_p95_mean", fix)
        line(ax, k, x, y, s)
    ax.axhline(1, color=MUTED, lw=0.8, ls=(0, (4, 3)))
    ax.text(128, 0.85, "objective: 1 s", color=MUTED, fontsize=s["fs"] - 1.5, ha="right", va="top")
    ax.set_yscale("log")
    ax.set_ylabel("95th-percentile wait for first token (s)")
    users_axis(ax)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.0, 1.0), fontsize=s["fs"] - 1.5)
    save(fig, "wait", s)


def fig_throughput(st):
    fig, ax, s = setup(st)
    for k, fix in (("hf", None), ("fp16", "C3_control_nocache"), ("awq", None)):
        x, y = series(CFG[k], fix1=fix)
        line(ax, k, x, y, s)
    ax.annotate("24.5×", (32, val("E3_vllm_fp16", 32)), xytext=(8, -16), textcoords="offset points",
                fontsize=s["fs"], color=C["fp16"], arrowprops=dict(arrowstyle="-", color=C["fp16"], lw=0.7))
    ax.set_ylabel("output tokens per second")
    users_axis(ax)
    ax.legend(frameon=False, loc="upper left")
    save(fig, "throughput", s)


def fig_attribution(st):
    static = {r["batch"]: r["out_tok_per_s"] for r in
              json.loads((ROOT / "results/profiling/static_batching.json").read_text()) if "out_tok_per_s" in r}
    steps = [("HF, one request at a time", val("E0_hf_fp16", 32), C["hf"]),
             ("+ static batching (offline, best case)", static.get(32, np.nan), "#9AA4AD"),
             ("+ continuous batching, paged KV", val("E3_vllm_fp16", 32), C["fp16"]),
             ("+ 4-bit weights", val("E4_vllm_awq", 32), C["awq"]),
             ("+ second GPU, model split", val("E7c_vllm_awq_tp2", 32), C["tp4"])]
    fig, ax, s = setup(st, h=STYLE[st]["h"] * 0.95)
    base = steps[0][1]
    for i, (lab, v, col) in enumerate(steps):
        ax.barh(i, v, color=col, height=0.62)
        ax.text(v + 15, i, f"{v:,.0f}  ({v / base:.1f}×)", va="center", fontsize=s["fs"] - 1, color=INK)
    ax.set_yticks(range(len(steps)))
    ax.set_yticklabels([x[0] for x in steps])
    ax.invert_yaxis()
    ax.set_xlim(0, max(v for _, v, _ in steps) * 1.6)
    ax.set_xlabel("tok/s at 32 users")
    ax.grid(axis="y", visible=False)
    save(fig, "attribution", s)


def fig_memory(st):
    rows = {"16-bit": (5.79, 0.27 + 0.24 + 0.51, 6.05, "176k tokens"),
            "4-bit": (1.95, 0.25 + 0.56 + 0.55, 9.77, "285k tokens (1.62×)")}
    fig, ax, s = setup(st, h=STYLE[st]["h"] * 0.6)
    for i, (k, (w, rt, kv, lab)) in enumerate(rows.items()):
        ax.barh(i, w, color=C["fp16"] if k == "16-bit" else C["awq"], height=0.55)
        ax.barh(i, rt, left=w, color="#B8C0C7", height=0.55)
        ax.barh(i, kv, left=w + rt, color="#E8EDF1", height=0.55, edgecolor="#9AA4AD", lw=0.6)
        ax.text(w / 2, i, "weights", ha="center", va="center", color="white", fontsize=s["fs"] - 1)
        ax.text(w + rt + kv / 2, i, f"KV pool: {lab}", ha="center", va="center", color=INK, fontsize=s["fs"] - 1)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(list(rows))
    ax.invert_yaxis()
    ax.set_xlabel("GiB on one T4 (grey: runtime, activations, CUDA graphs)")
    ax.grid(axis="y", visible=False)
    save(fig, "memory", s)


def fig_two_gpu(st):
    fig, ax, s = setup(st, h=STYLE[st]["h"] * 1.2)
    pairs = [("tp16", "E7a_vllm_fp16_tp2", "E3_vllm_fp16"), ("rep", "E7b_vllm_fp16_2replicas", "E3_vllm_fp16"),
             ("pp", "E7d_vllm_fp16_pp2", "C7_control_fp16"), ("tp4", "E7c_vllm_awq_tp2", "C8_control_awq")]
    for k, a, b in pairs:
        us = [u for u in users(a) if u >= 8 or k in ("pp", "tp4")]
        line(ax, k, us, [val(a, u) / val(b, u) for u in us], s)
    ax.axhline(2, color=MUTED, lw=0.8, ls=(0, (4, 3)))
    ax.axhline(1, color=MUTED, lw=0.8)
    ax.text(1.05, 2.03, "ideal: 2×", color=MUTED, fontsize=s["fs"] - 1.5, va="bottom")
    ax.set_ylim(0.8, 2.15)
    ax.set_ylabel("speed-up over one GPU, same load")
    users_axis(ax, (1, 8, 32, 64, 128))
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=s["fs"] - 1.5)
    save(fig, "two_gpu", s)


def fit(x, y):
    k, t0 = np.polyfit(x, y, 1)
    return t0, k


def fig_model(st):
    fig, ax, s = setup(st)
    xs = np.linspace(1, 128, 100)
    fits = {}
    for k, cfg, fix in (("fp16", "E3_vllm_fp16", "C3_control_nocache"), ("awq", "E4_vllm_awq", None),
                        ("tp16", "E7a_vllm_fp16_tp2", None)):
        x, y = series(cfg, "tpot_mean_mean", fix)
        y = 1000 * y
        t0, kk = fit(x, y)
        fits[k] = (t0, kk)
        ax.plot(xs, t0 + kk * xs, color=C[k], lw=s["lw"] * 0.8, alpha=0.9)
        ax.plot(x, y, MK[k], color=C[k], ms=s["ms"], mec="white", mew=0.8,
                label=f"{NAME[k]}: {t0:.1f} + {kk:.2f}·users")
    # out-of-sample: 4-bit split predicted from the 4-bit fit and the measured all-reduce cost
    t0p = fits["awq"][0] / 2 + (fits["tp16"][0] - fits["fp16"][0] / 2)
    kp = fits["awq"][1] * fits["tp16"][1] / fits["fp16"][1]
    ax.plot(xs, t0p + kp * xs, color=C["tp4"], lw=s["lw"] * 0.9, ls=(0, (4, 2)))
    x, y = series("E7c_vllm_awq_tp2", "tpot_mean_mean")
    ax.plot(x, 1000 * y, MK["tp4"], color=C["tp4"], ms=s["ms"], mec="white", mew=0.8,
            label=f"4-bit split: predicted {t0p:.1f} + {kp:.2f}·users (dashed)")
    ax.set_xlabel("concurrent users (batch size)")
    ax.set_ylabel("time per output token (ms)")
    ax.legend(frameon=False, loc="upper left", fontsize=s["fs"] - 1.8)
    ax.set_xlim(0, 132)
    save(fig, "model", s)
    return t0p, kp


def fig_goodput(st):
    fig, ax, s = setup(st)
    x, y = series("E3_vllm_fp16")
    _, ok = series("E3_vllm_fp16", "slo_ok_frac_mean")
    ax.plot(x, y, "-", color=C["fp16"], lw=s["lw"], marker="o", ms=s["ms"], mec="white", label="throughput")
    ax.fill_between(x, 0, y * ok, color=C["fp16"], alpha=0.18, lw=0)
    ax.plot(x, y * ok, color=C["fp16"], lw=s["lw"], ls=(0, (1.5, 1.5)), label="goodput (served on time)")
    i = int(np.nanargmax(y * ok))
    ax.annotate(f"knee: {y[i] * ok[i]:.0f} tok/s\nat {int(x[i])} users", (x[i], y[i] * ok[i]), xytext=(-45, 30),
                textcoords="offset points", fontsize=s["fs"] - 1, ha="center",
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.7))
    ax.set_ylabel("tokens per second, one T4")
    users_axis(ax)
    ax.legend(frameon=False, loc="upper left")
    save(fig, "goodput", s)


def fig_goodput_bars(st):
    S["gp"] = S.out_tok_per_s_mean * S.slo_ok_frac_mean
    rows = [("HF baseline", "E0_hf_fp16", "hf", 1), ("1 GPU: 16-bit", "E3_vllm_fp16", "fp16", 1),
            ("1 GPU: 4-bit", "E4_vllm_awq", "awq", 1), ("2 GPUs: two copies", "E7b_vllm_fp16_2replicas", "rep", 2),
            ("2 GPUs: split, 16-bit", "E7a_vllm_fp16_tp2", "tp16", 2), ("2 GPUs: split, 4-bit", "E7c_vllm_awq_tp2", "tp4", 2)]
    fig, ax, s = setup(st, h=STYLE[st]["h"] * 0.95)
    for i, (lab, cfg, k, g) in enumerate(rows):
        d = S[S.config == cfg]
        b = d.loc[d.gp.idxmax()]
        ax.barh(i, b.gp, color=C[k], height=0.62)
        ax.text(b.gp + 15, i, f"{b.gp:,.0f} ({int(b.users)} users)",
                va="center", fontsize=s["fs"] - 1.5)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, 1750)
    ax.set_xlabel("peak goodput (tok/s served on time)")
    ax.grid(axis="y", visible=False)
    save(fig, "goodput_bars", s)


def fig_spec(st, cross):
    fig, ax, s = setup(st)
    for cfg, col, mk, lab in (("E12a_spec_draft", "#2A8A5C", "o", "draft model (0.5B), 43% of guesses accepted"),
                              ("E12b_spec_ngram", "#D08C1E", "s", "n-gram lookup, 3% accepted")):
        us = users(cfg)
        ax.plot(us, [val(cfg, u) / val("C7_control_fp16", u) for u in us], "-", color=col, marker=mk,
                lw=s["lw"], ms=s["ms"], mec="white", label=lab)
    ax.axhline(1, color=MUTED, lw=0.8)
    ax.axvline(cross, color=MUTED, lw=0.8, ls=(0, (4, 3)))
    ax.text(cross * 1.06, 1.33, f"model: break-even\nat ≈{cross:.0f} users", color=MUTED, fontsize=s["fs"] - 1.5)
    ax.set_ylabel("speed-up over plain 16-bit, same session")
    users_axis(ax, (1, 4, 8, 32))
    ax.legend(frameon=False, loc="lower left", fontsize=s["fs"] - 1.5)
    save(fig, "spec", s)


def fig_chunk(st):
    fig, axs, s = setup(st, w=STYLE[st]["w"] * (1.45 if st == "paper" else 1.0), h=STYLE[st]["h"] * 0.85, ncols=3)
    budgets = [256, 1024, 8192]
    cols = ["#2B63A8", "#7A8FA6", "#C0462B"]
    metrics = [("itl_max_p95_mean", 1, "longest pause in an\nanswer, p95 (s)"),
               ("ttft_p50_mean", 1, "median wait for\nfirst token (s)"),
               ("tpot_mean_mean", 1000, "mean time per\ntoken (ms)")]
    for ax, (col, sc, lab) in zip(axs, metrics):
        v = [val(f"E10_mbt{b}", 4, col) * sc for b in budgets]
        ax.bar(range(3), v, color=cols, width=0.68)
        for i, x in enumerate(v):
            ax.text(i, x, f"{x:.1f}" if x < 100 else f"{x:.0f}", ha="center", va="bottom", fontsize=s["fs"] - 1.5)
        ax.set_xticks(range(3))
        ax.set_xticklabels([str(b) for b in budgets], fontsize=s["fs"] - 1.5)
        ax.set_title(lab, fontsize=s["fs"] - 1, color=INK)
        ax.grid(axis="x", visible=False)
        ax.set_ylim(0, max(v) * 1.2)
    axs[1].set_xlabel("prompt tokens allowed per step (4 users, ~2,300-token prompts)", fontsize=s["fs"] - 1.5)
    save(fig, "chunk", s)


def fig_pareto(st):
    fig, ax, s = setup(st, h=STYLE[st]["h"] * 1.25)
    sets = [("fp16", "E3_vllm_fp16", 1, "C3_control_nocache"), ("awq", "E4_vllm_awq", 1, None),
            ("tp16", "E7a_vllm_fp16_tp2", 2, None), ("tp4", "E7c_vllm_awq_tp2", 2, None),
            ("rep", "E7b_vllm_fp16_2replicas", 2, None), ("pp", "E7d_vllm_fp16_pp2", 2, None)]
    pts = []
    for k, cfg, g, fix in sets:
        x, tp = series(cfg, fix1=fix)
        _, tpot = series(cfg, "tpot_mean_mean", fix)
        keep = x >= (8 if k == "rep" else 1)
        speed, per_gpu = 1 / tpot[keep], tp[keep] / g
        line(ax, k, speed, per_gpu, s)
        pts += list(zip(speed, per_gpu))
    pts = sorted(pts, key=lambda p: -p[0])
    front, best = [], -1
    for p in pts:
        if p[1] > best:
            front.append(p)
            best = p[1]
    fx, fy = zip(*front)
    ax.plot(fx, fy, color=MUTED, lw=4 if st == "slide" else 2.5, alpha=0.25, zorder=0, solid_capstyle="round")
    ax.set_xscale("log")
    ax.set_xlabel("tokens per second seen by each user (log)")
    ax.set_ylabel("throughput per GPU (tok/s)")
    ax.text(0.98, 0.97, "better ↗", transform=ax.transAxes, ha="right", va="top", color=MUTED, fontsize=s["fs"] - 1)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=s["fs"] - 1.5)
    save(fig, "pareto", s)


def fig_energy(st):
    rows = [("HF baseline", "E0_hf_fp16", "hf"), ("two copies", "E7b_vllm_fp16_2replicas", "rep"),
            ("pipeline", "E7d_vllm_fp16_pp2", "pp"), ("split, 16-bit", "E7a_vllm_fp16_tp2", "tp16"),
            ("vLLM 16-bit", "E3_vllm_fp16", "fp16"), ("split, 4-bit", "E7c_vllm_awq_tp2", "tp4"),
            ("vLLM 4-bit", "E4_vllm_awq", "awq")]
    fig, ax, s = setup(st, h=STYLE[st]["h"] * 0.95)
    for i, (lab, cfg, k) in enumerate(rows):
        v = val(cfg, 32, "joules_per_token_mean")
        ax.barh(i, v, color=C[k], height=0.62)
        ax.text(v * 1.08, i, f"{v:.3f} J", va="center", fontsize=s["fs"] - 1.5)
    ax.set_xscale("log")
    ax.set_xlim(0.04, 8)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlabel("GPU energy per output token at 32 users (J, log)")
    ax.grid(axis="y", visible=False)
    save(fig, "energy", s)


def fig_moe(st):
    fig, ax, s = setup(st)
    for cfg, col, mk, lab in (("E11a_olmoe_tp2", C["tp16"], "^", "tensor parallel"),
                              ("E11b_olmoe_tp2_ep", "#D08C1E", "P", "expert parallel")):
        us = users(cfg)
        ax.plot(us, [1000 * val(cfg, u, "tpot_mean_mean") for u in us], "-", color=col, marker=mk, lw=s["lw"],
                ms=s["ms"], mec="white", label=lab)
    # memory-roof estimate per step: at most all 6.9 GB of a GPU's experts read at ~220 GB/s
    ax.axhline(6.9e9 / 220e9 * 1000, color=MUTED, lw=0.8, ls=(0, (4, 3)))
    ax.text(1.05, 6.9e9 / 220e9 * 1000 * 1.2, "memory-bound estimate (≈31 ms)", color=MUTED, fontsize=s["fs"] - 1.5)
    ax.set_yscale("log")
    ax.set_ylabel("time per output token (ms, log)")
    users_axis(ax, (1, 8, 32, 64))
    ax.legend(frameon=False, loc="upper left")
    save(fig, "moe", s)


def fig_roofline(st):
    import importlib.util
    spec = importlib.util.spec_from_file_location("roofline", ROOT / "analysis" / "roofline.py")
    rl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rl)
    rl.SERIES = {"vLLM 16-bit decode": (C["fp16"], "o"), "vLLM 4-bit (AWQ) decode": (C["awq"], "s"),
                 "Naive baseline decode": (C["hf"], "D"), "Prefill, 512-token prompt": (INK, "^")}
    rl.INK, rl.MUTED, rl.GRID = INK, MUTED, GRID
    df = rl.points()
    s = STYLE[st]
    plt.rcParams.update({"pdf.fonttype": 3})
    kw = dict(figsize=(s["w"], s["h"] * (1.15 if st == "slide" else 1.45)), base=s["fs"], small=s["fs"] - 1.5, label_users=(1, 128),
              roof_label_xy=(0.5, 1.25) if st == "slide" else (0.45, 1.9), family=SERIF,
              legend_kw=None if st == "slide" else dict(loc="upper center", bbox_to_anchor=(0.45, -0.22), ncol=2))
    rl.plot(df, s["out"] / f"roofline.{s['ext']}", dpi=s["dpi"], **kw)


def main():
    for st in ("paper", "slide"):
        fig_wait(st)
        fig_throughput(st)
        fig_attribution(st)
        fig_memory(st)
        fig_two_gpu(st)
        t0p, kp = fig_model(st)
        fig_goodput(st)
        fig_goodput_bars(st)
        c7 = fit(*[np.array(a) for a in (users("C7_control_fp16"),
                                         [1000 * val("C7_control_fp16", u, "tpot_mean_mean") for u in users("C7_control_fp16")])])
        sd = fit(*[np.array(a) for a in (users("E12a_spec_draft"),
                                         [1000 * val("E12a_spec_draft", u, "tpot_mean_mean") for u in users("E12a_spec_draft")])])
        cross = (c7[0] - sd[0]) / (sd[1] - c7[1])
        fig_spec(st, cross)
        fig_chunk(st)
        fig_pareto(st)
        fig_energy(st)
        fig_moe(st)
        fig_roofline(st)
    print(f"4-bit split predicted: t0={t0p:.2f} ms, k={kp:.3f} ms/user; spec break-even ≈ {cross:.1f} users")
    print("wrote", OUT_P, "and", OUT_S)


if __name__ == "__main__":
    main()
