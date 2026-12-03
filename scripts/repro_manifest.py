"""
Record everything needed to reproduce a run: commit, environment, model revisions, container and seeds.

  python scripts/repro_manifest.py            # writes results/manifest.json

Covers the two gaps found after the main experiments: the model checkpoint was loaded as revision=main
(not a pinned commit) and the container image was not recorded.
"""
import hashlib
import json
import os
import pathlib
import platform
import re
import subprocess
from importlib import metadata

ROOT = pathlib.Path(__file__).resolve().parent.parent


def run(cmd):
    try:
        return subprocess.check_output(cmd, shell=True, text=True, stderr=subprocess.DEVNULL, cwd=ROOT).strip()
    except Exception:
        return None


def packages():
    pkgs = sorted(f"{d.metadata['Name']}=={d.version}" for d in metadata.distributions() if d.metadata["Name"])
    return pkgs, hashlib.sha256("\n".join(pkgs).encode()).hexdigest()


def container():
    info = {"os_release": None, "container_id": None, "image_env": {}}
    p = pathlib.Path("/etc/os-release")
    if p.exists():
        info["os_release"] = dict(re.findall(r'^(PRETTY_NAME|VERSION_ID)="?([^"\n]*)"?', p.read_text(), re.M))
    for f in ("/proc/self/cgroup", "/proc/1/cpuset"):
        try:
            m = re.search(r"([0-9a-f]{64})", pathlib.Path(f).read_text())
            if m:
                info["container_id"] = m.group(1)
                break
        except Exception:
            pass
    # only variables that name an image; never tokens or secrets
    info["image_env"] = {k: v for k, v in os.environ.items()
                         if re.search(r"(DOCKER_IMAGE|IMAGE_(ID|NAME|DIGEST|TAG)|CONTAINER_IMAGE)", k)
                         and not re.search(r"(TOKEN|KEY|SECRET|PASS|PROXY)", k)}
    return info


def model_revisions(models):
    out = {}
    try:
        from huggingface_hub import model_info
    except ImportError:
        return {m: "huggingface_hub not installed" for m in models}
    for m in models:
        try:
            out[m] = model_info(m).sha      # the exact commit that "main" resolves to today
        except Exception as e:
            out[m] = f"unavailable: {type(e).__name__}"
    return out


def main():
    configs = sorted((ROOT / "configs").glob("*.json"))
    models = sorted({json.loads(c.read_text())["model"] for c in configs})
    pkgs, pkg_hash = packages()
    manifest = {
        "git_commit": run("git rev-parse HEAD"),
        "git_dirty": bool(run("git status --porcelain")),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "key_packages": {n: next((p.split("==")[1] for p in pkgs if p.lower().startswith(n + "==")), None)
                         for n in ("vllm", "torch", "transformers", "nixl")},
        "packages_sha256": pkg_hash,
        "gpu": run("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader"),
        "cpus": os.cpu_count(),
        "container": container(),
        "model_revisions": model_revisions(models),
        "seeds": {"prompt_sampling": 42, "load_generator": "1000 * repeat + user", "evaluation": 0,
                  "decoding": "greedy (temperature 0)"},
    }
    out = ROOT / "results" / "manifest.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=2))
    (ROOT / "results" / "packages.lock.txt").write_text("\n".join(pkgs) + "\n")
    print(json.dumps({k: v for k, v in manifest.items() if k != "container"}, indent=2))
    print(f"wrote {out} and results/packages.lock.txt")


if __name__ == "__main__":
    main()
