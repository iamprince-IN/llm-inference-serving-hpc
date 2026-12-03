"""
Traced runs: PyTorch-profiler (CUPTI) traces of the vLLM engine under a known load, plus a summary.

  python profiling/trace_vllm.py                  # all cases below
  python profiling/trace_vllm.py --only fp16      # cases whose name contains "fp16"
  python profiling/trace_vllm.py --analyse-only   # re-summarise existing traces

For each server configuration: start vLLM with the profiler enabled, run closed-loop load at each
user level, record ~2 s of steady state (POST /start_profile ... /stop_profile), stop the load.
Traces open in https://ui.perfetto.dev.

The summary answers, from the GPU timeline itself rather than from models:
  * how busy the GPU really is (union of kernel time / wall time), vs nvidia-smi's "99%";
  * where GPU time goes: matrix multiplies, attention, GPU-to-GPU communication (NCCL), the rest;
  * the average duration of one NCCL all-reduce kernel under tensor parallelism (model says ~39 us).
Writes results/traces/<case>/u<users>/*.json.gz and results/extra/trace_summary.csv
"""
import argparse
import asyncio
import gzip
import json
import pathlib
import shutil
import sys
import time
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
TRACES = ROOT / "results" / "traces"

M = "Qwen/Qwen2.5-3B-Instruct"
BASE = f"vllm serve {M} --dtype half --max-model-len 4096 --gpu-memory-utilization 0.90 --port 8000 --no-enable-prefix-caching"
CASES = {
    "fp16":       {"cmd": BASE, "gpus": "0", "users": [1, 32]},
    "fp16_eager": {"cmd": BASE + " --enforce-eager", "gpus": "0", "users": [1]},
    "fp16_tp2":   {"cmd": BASE + " --tensor-parallel-size 2", "gpus": "0,1", "users": [1, 32]},
}


def post(url, timeout=900):
    req = urllib.request.Request(url, data=b"{}", method="POST", headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status


async def load_and_profile(url, prompts, users, warm=6.0, window=2.0, tail=3.0):
    from benchmarks.loadgen import run_load
    task = asyncio.create_task(run_load([url], M, prompts, users, warm + window + tail, 128, seed=0))
    await asyncio.sleep(warm)                       # let the batch fill up to steady state
    await asyncio.to_thread(post, url + "/start_profile")
    await asyncio.sleep(window)
    t0 = time.time()
    await asyncio.to_thread(post, url + "/stop_profile")   # flushes the trace; can take a while
    print(f"  trace flushed in {time.time() - t0:.0f}s")
    await task


def run_case(name, case, prompts):
    from benchmarks.common import wait_for_server
    from run_experiment import start_servers, stop_servers
    d = TRACES / name
    d.mkdir(parents=True, exist_ok=True)
    prof = json.dumps({"profiler": "torch", "torch_profiler_dir": str(d), "torch_profiler_with_stack": False,
                       "torch_profiler_record_shapes": False})
    cfg = {"name": f"trace_{name}",
           "servers": [{"cmd": case["cmd"] + f" --profiler-config '{prof}'",
                        "env": {"CUDA_VISIBLE_DEVICES": case["gpus"]}, "url": "http://localhost:8000"}]}
    logdir = ROOT / "results" / "logs"
    logdir.mkdir(parents=True, exist_ok=True)
    procs = start_servers(cfg, logdir)
    try:
        wait_for_server("http://localhost:8000", 1200, procs[0][0])
        for u in case["users"]:
            before = set(d.glob("*"))
            print(f"[trace] {name} users={u}")
            asyncio.run(load_and_profile("http://localhost:8000", prompts, u))
            time.sleep(3)
            dest = d / f"u{u}"
            dest.mkdir(exist_ok=True)
            for f in set(d.glob("*")) - before:       # files written by this profiling session
                if f.is_file():
                    shutil.move(str(f), dest / f.name)
    finally:
        stop_servers(procs)


# --------------------------------------------------------------------------- analysis
def category(name):
    n = name.lower()
    if "nccl" in n or "allreduce" in n or "all_reduce" in n or "cross_device" in n:
        return "communication"
    if any(k in n for k in ("attention", "attn", "paged", "flash", "reshape_and_cache")):
        return "attention"
    if any(k in n for k in ("gemm", "cutlass", "s1688", "s16816", "xmma", "matmul", "awq", "gemv", "sgemm", "hgemm")):
        return "matmul"
    if any(k in n for k in ("memcpy", "memset")):
        return "memory copy"
    return "other (norm, activation, sampling, ...)"


def union(intervals):
    total, end = 0.0, -1.0
    for s, e in sorted(intervals):
        if s > end:
            total += e - s
            end = e
        elif e > end:
            total += e - end
            end = e
    return total


def summarise_trace(path):
    op = gzip.open if path.suffix == ".gz" else open
    with op(path, "rt") as f:
        ev = json.load(f).get("traceEvents", [])
    gpu = [e for e in ev if e.get("ph") == "X" and e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")
           and "dur" in e]
    if not gpu:
        return None
    iv = [(e["ts"], e["ts"] + e["dur"]) for e in gpu]
    span = max(b for _, b in iv) - min(a for a, _ in iv)
    busy = union(iv)
    by = {}
    for e in gpu:
        by[category(e.get("name", "") if e["cat"] == "kernel" else e["cat"])] = \
            by.get(category(e.get("name", "") if e["cat"] == "kernel" else e["cat"]), 0) + e["dur"]
    nccl = [e["dur"] for e in gpu if category(e.get("name", "")) == "communication"]
    launches = sum(1 for e in ev if e.get("cat") == "cuda_runtime" and
                   e.get("name", "") in ("cudaLaunchKernel", "cudaLaunchKernelExC", "cuLaunchKernel"))
    graphs = sum(1 for e in ev if e.get("cat") == "cuda_runtime" and e.get("name", "") == "cudaGraphLaunch")
    row = {"span_ms": span / 1e3, "gpu_busy_pct": 100 * busy / span if span else None,
           "kernels": sum(1 for e in gpu if e["cat"] == "kernel"),
           "kernel_launches_from_cpu": launches, "cuda_graph_launches": graphs,
           "comm_kernels": len(nccl), "comm_mean_us": (sum(nccl) / len(nccl)) if nccl else None}
    tot = sum(by.values())
    for k, v in by.items():
        row[f"share_{k}_pct"] = 100 * v / tot
    return row


def analyse():
    import csv
    rows = []
    for f in sorted(TRACES.glob("*/u*/*.json*")):
        try:
            r = summarise_trace(f)
        except Exception as e:
            print(f"  could not read {f}: {e}")
            continue
        if r:
            r = {"case": f.parent.parent.name, "users": int(f.parent.name[1:]), "file": f.name, **r}
            rows.append(r)
            print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()})
    if rows:
        out = ROOT / "results" / "extra" / "trace_summary.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("case", "users", "file"), k))
        with open(out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
        print("wrote", out)
    else:
        print("no traces found")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only")
    ap.add_argument("--analyse-only", action="store_true")
    a = ap.parse_args()
    if not a.analyse_only:
        from benchmarks.loadgen import load_prompts
        prompts = load_prompts(ROOT / "prompts" / "dolly_200.jsonl")
        for name, case in CASES.items():
            if a.only and a.only not in name:
                continue
            if any((TRACES / name / f"u{u}").glob("*.json*") for u in case["users"]):
                print(f"[trace] {name}: traces present, skipped")
                continue
            run_case(name, case, prompts)
    analyse()


if __name__ == "__main__":
    main()
