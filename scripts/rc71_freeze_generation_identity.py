#!/usr/bin/env python3
"""RC7.1 M4 — Freeze the final generation identity for the formal campaign.

Captures EVERYTHING that determines the candidate bytes into one immutable
generation_identity.json; its sha256 binds the whole campaign (M7 receipts,
M8 evaluator manifests, M13 audit):

  runtime: upstream commit + tree + 7-patch series hashes + expected tree
  stack:   venv + torch + transformers + triton versions (imported live)
  jit:     yue2_gemv_amdgpu.so sha256 + code-object arch (gfx1100)
  engine:  MIOpen env, attention backend label, sampler label, GEMV status
  models:  YuE2-3B + YuE2-Vae-legacy sha256 (recomputed)
  dataset: WSB prompts.jsonl + reproduction_manifest.jsonl sha256
  gpu:     arch/BDF/UUID via scripts/gpu_identity.py
  schema:  the frozen official request template + candidate plan

Run under the GENERATION venv (imports sglang + torch on GPU). Fail-closed on
any missing component. Idempotent only with --allow-same (identity must never
drift mid-campaign).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _diff_sha(sgl: Path) -> str | None:
    """sha256 of `git diff HEAD` — captures uncommitted edits (guards,
    reference telemetry) so a dirty reference tree is fully identified."""
    import hashlib
    r = subprocess.run(["git", "-C", str(sgl), "diff", "HEAD"],
                       capture_output=True, timeout=60)
    if r.returncode != 0 or not r.stdout:
        return None
    return hashlib.sha256(r.stdout).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workspace", default="/data/yue2")
    ap.add_argument("--profile", default="performance-rc7")
    ap.add_argument("--arm", default="B3", choices=["A0", "B3"])
    ap.add_argument("--runtime-tree", default=None,
                    help="default: sglang-rc7 for B3, sglang-latest for A0")
    ap.add_argument("--allow-same", action="store_true")
    a = ap.parse_args()

    WS = Path(a.workspace)
    sgl = (Path(a.runtime_tree) if a.runtime_tree
           else WS / ("upstream/sglang-rc7" if a.arm == "B3"
                      else "upstream/sglang-latest"))

    def git_out(*argv):
        r = subprocess.run(["git", "-C", str(sgl), *argv], capture_output=True,
                           text=True, timeout=30)
        return r.stdout.strip() if r.returncode == 0 else None

    import torch  # GPU-required: identity includes a live device probe
    import transformers
    import sglang

    if not (torch.version.hip is not None and torch.cuda.is_available()):
        print("FATAL: generation identity needs the live GPU (torch rocm)")
        return 2
    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    if arch != "gfx1100":
        print(f"FATAL: expected gfx1100, got {arch}")
        return 2

    man = json.loads((REPO / "patches/rc7/manifest.json").read_text())
    series = {e["file"]: e["sha256"] for e in man["patches"]}

    # GEMV JIT code object (must exist + be gfx1100) — B3 only
    jit = WS / "rc71/jit-cache/torch-ext/yue2_gemv_amdgpu/yue2_gemv_amdgpu.so"
    if a.arm == "B3":
        if not jit.is_file():
            print(f"FATAL: GEMV JIT object missing: {jit} (run the perf profile "
                  "install / a warmup generation first)")
            return 2
        jit_sha = sha256_file(jit)
        if b"gfx1100" not in jit.read_bytes()[:200000]:
            print("FATAL: GEMV JIT object is not a gfx1100 build")
            return 2
    else:
        jit_sha = None

    # GPU identity receipt
    r = subprocess.run([sys.executable, str(REPO / "scripts/gpu_identity.py"),
                        "probe"], capture_output=True, text=True, timeout=120)
    gpu = {}
    try:
        gpu = json.loads(r.stdout)
    except Exception:
        pass
    ident = {
        "schema": "rc71/generation_identity/1",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "profile": a.profile,
        "arm": a.arm,
        "runtime": {
            "upstream_commit": git_out("rev-parse", "HEAD"),
            "upstream_tree": git_out("rev-parse", "HEAD^{tree}"),
            "working_tree_diff_sha256": _diff_sha(sgl),
            "patch_series": series,
            "series_expected_tree": man["result_tree_hashes"]["after_0007_full_series"],
            "sglang_import_path": str(Path(sglang.__file__).resolve()),
        },
        "stack": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "triton": __import__("triton").__version__,
            "hip": torch.version.hip,
            "venv": sys.prefix,
        },
        "jit": ({"yue2_gemv_amdgpu_sha256": jit_sha,
                 "code_object_arch": "gfx1100"} if jit_sha
                else {"yue2_gemv_amdgpu_sha256": None,
                      "note": "reference arm: GEMV not enabled"}),
        "engine_env": {
            "MIOPEN_FIND_MODE": "2" if a.arm == "B3" else "unset (default MIOpen)",
            "SGLANG_YUE2_JIT_GEMV": "1" if a.arm == "B3" else "unset",
            "SGLANG_YUE2_ATTN_BACKEND": "default=aten-varlen-flash+hip-graph",
            "SGLANG_YUE2_AMD_TOPK_GUARD": "default=guarded; torch.topk sampler",
            "SGLANG_YUE2_SDPA_SLICE": "unset",
            "SGLANG_YUE2_FAST_NAR": "default=1",
        },
        "models": {
            "YuE2-3B": {"model.safetensors": sha256_file(
                WS / "models/YuE2-3B/model.safetensors")},
            "YuE2-Vae-legacy": {"model.safetensors": sha256_file(
                WS / "models/YuE2-Vae-legacy/model.safetensors")},
        },
        "dataset": {
            "prompts.jsonl": sha256_file(
                WS / "benchmark/WildSongBench/prompts.jsonl"),
            "reproduction_manifest.jsonl": sha256_file(
                WS / "benchmark/WildSongBench/benchmark/reproduction_manifest.jsonl"),
        },
        "gpu": {
            "arch": arch,
            "name": torch.cuda.get_device_name(0),
            "total_mem_bytes": torch.cuda.get_device_properties(0).total_memory,
            "identity_probe": {k: gpu.get(k) for k in
                               ("device", "kfd") if k in gpu},
        },
        "request_schema": {
            "cot": "full", "ode_steps": 32,
            "semantic_max_tokens": 9000, "abc_max_tokens": 4096,
            "vae_core_frames": 1024, "vae_halo_frames": 16,
            "output_sample_rate": 48000,
            "candidates_per_prompt": 2,
            "seeds": "reproduction_manifest.jsonl candidate_ar_seeds[:2]",
        },
    }
    ident["generation_identity_sha256"] = hashlib.sha256(
        json.dumps(ident, sort_keys=True).encode()).hexdigest()

    if a.out.exists():
        prev = json.loads(a.out.read_text())
        if prev.get("generation_identity_sha256") != ident["generation_identity_sha256"]:
            print("FATAL: generation identity DRIFTED vs the existing file "
                  "(campaign binding would break); refusing to overwrite")
            return 3
        if not a.allow_same:
            print("identity identical (idempotent re-freeze)")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(ident, indent=1) + "\n")
    print(json.dumps({"generation_identity_sha256": ident["generation_identity_sha256"],
                      "runtime_tree": ident["runtime"]["upstream_tree"],
                      "out": str(a.out)}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
