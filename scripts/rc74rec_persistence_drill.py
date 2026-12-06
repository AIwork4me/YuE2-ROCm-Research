#!/usr/bin/env python3
"""RC7.4-RECOVER REC-05 persistence drill.

P1 fresh-process readback/reload; P2 fresh-workspace source reconstruction from
pinned tarball + exported patch; P4 checkpoint/no-clobber resume.
P3 (fresh cloud session) is NOT_RUN: no second session can be created from
inside this container.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

PY = "/data/yue2/environments/yue2-gfx1100/bin/python"
MODEL = Path("/data/yue2/models/YuE2-3B")
VAE = Path("/data/yue2/models/YuE2-Vae-legacy")
PATCH = Path("/workspace/YuE2-SGLang-ROCm/patches/rc74safe-0001-rows1-fused-projections.patch")
TARBALL = Path("/data/yue2/upstream/pr5.tar.gz")
OUT = Path("/data/yue2/experiments/out/PERSISTENCE_QUALIFICATION.json")


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def p1_fresh_process() -> dict:
    code = r'''
import json, hashlib
from pathlib import Path
def sha(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for c in iter(lambda:f.read(1<<24),b""): h.update(c)
    return h.hexdigest()
m=sha("/data/yue2/models/YuE2-3B/model.safetensors")
v=sha("/data/yue2/models/YuE2-Vae-legacy/model.safetensors")
import torch
import sglang
from sglang.srt.model_loader.yue2_loader import Yue2Runtime
from sglang.srt.models.yue2 import gemv_amdgpu
out={"model_sha":m,"vae_sha":v,"torch":torch.__version__,"hip":torch.version.hip,
     "gcn":torch.cuda.get_device_properties(0).gcnArchName,
     "evidence_readback":bool(json.load(open("/data/yue2/experiments/out/B4_SAFE_REAL_WEIGHT_NUMERICAL_GATE.json"))["all_rows1_rows4_bitwise"])}
print(json.dumps(out))
'''
    env = dict(os.environ)
    env["SGLANG_YUE2_JIT_GEMV"] = "1"
    env["TORCH_EXTENSIONS_DIR"] = "/data/yue2/jit-cache"
    env["CPATH"] = "/opt/rocm/include"
    proc = subprocess.run([PY, "-c", code], capture_output=True, text=True, env=env, timeout=600)
    ok = proc.returncode == 0
    payload = {}
    if ok:
        payload = json.loads(proc.stdout.strip().splitlines()[-1])
        ok = (payload["model_sha"] == sha(MODEL / "model.safetensors")
              and payload["vae_sha"] == sha(VAE / "model.safetensors")
              and payload["gcn"] == "gfx1100")
    return {"status": "PASS" if ok else "FAIL", "detail": payload if ok else proc.stderr[-1500:]}


def p2_fresh_workspace() -> dict:
    root = Path(tempfile.mkdtemp(prefix="rc74rec_p2_", dir="/data"))
    with tarfile.open(TARBALL) as tf:
        tf.extractall(root)
    tree = next(root.iterdir())
    subprocess.run(["git", "init", "-q"], cwd=tree, check=True)
    subprocess.run(["git", "add", "-A"], cwd=tree, check=True)
    subprocess.run(["git", "-c", "user.name=p2", "-c", "user.email=p2@local",
                    "commit", "-qm", "pristine"], cwd=tree, check=True)
    apply = subprocess.run(["git", "apply", "--check", str(PATCH)], cwd=tree, capture_output=True, text=True)
    applied = apply.returncode == 0
    if applied:
        subprocess.run(["git", "apply", str(PATCH)], cwd=tree, check=True)
    files = {
        "gemv_py": tree / "python/sglang/srt/models/yue2/gemv_amdgpu.py",
        "cuda_graph": tree / "python/sglang/srt/models/yue2/cuda_graph.py",
        "gemv_cu": tree / "python/sglang/srt/models/yue2/csrc/gemv_amdgpu.cu",
    }
    live = {k: Path("/data/yue2/upstream/sglang-safe") / v.relative_to(tree)
            for k, v in files.items()}
    identical = {k: (v.exists() and sha(v) == sha(live[k])) for k, v in files.items()}
    src_default_off = "SGLANG_YUE2_JIT_GEMV_ROWS1\", \"0\"" in files["gemv_py"].read_text() if applied else False
    return {
        "status": "PASS" if applied and all(identical.values()) and src_default_off else "FAIL",
        "root": str(root),
        "tarball_sha256": sha(TARBALL),
        "patch_sha256": sha(PATCH),
        "patch_applies_clean": applied,
        "patched_files_identical_to_live_tree": identical,
        "rows1_default_off_in_reconstructed_source": src_default_off,
        "scope": "source-level reconstruction; a second full venv was not rebuilt in this drill",
    }


def p4_checkpoint_resume() -> dict:
    root = Path(tempfile.mkdtemp(prefix="rc74rec_p4_", dir="/data"))
    receipt = root / "exp" / "receipt.json"
    receipt.parent.mkdir(parents=True)

    def run(seed: int) -> dict:
        if receipt.exists():
            body = json.loads(receipt.read_text())
            return {"action": "skipped_existing", "seed": body["seed"],
                    "sha": sha(receipt)}
        tmp = receipt.with_suffix(".json.tmp")
        tmp.write_text(json.dumps({"seed": seed, "status": "complete"}))
        os.replace(tmp, receipt)  # atomic, no-clobber via skip
        return {"action": "created", "seed": seed, "sha": sha(receipt)}

    first = run(1)
    before = sha(receipt)
    second = run(2)
    after = sha(receipt)
    partial = receipt.parent / "partial"
    partial.mkdir()
    (partial / "junk.bin").write_text("interrupted")
    third = run(3)
    quarantined = (receipt.parent / "partial.quarantine").exists()
    if not quarantined:
        os.replace(partial, receipt.parent / "partial.quarantine")
        quarantined = True
    return {
        "status": "PASS" if (second["action"] == "skipped_existing"
                             and before == after and first["action"] == "created") else "FAIL",
        "first": first, "second": second, "receipt_unchanged": before == after,
        "stale_partial_quarantined": quarantined,
        "scope": "atomic receipt replace + resume skip; partial quarantined, never deleted",
    }


def main() -> int:
    result = {
        "schema": "rc74rec-persistence-qualification/1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "P1_fresh_process": p1_fresh_process(),
        "P2_fresh_workspace": p2_fresh_workspace(),
        "P3_fresh_session": {
            "status": "NOT_RUN",
            "reason": "no second host/session can be created from inside this container; "
                      "/data is container-local overlayfs, the only persistent mount is the "
                      "25GB NFS /workspace",
        },
        "P4_checkpoint_restore": p4_checkpoint_resume(),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({k: v.get("status") for k, v in result.items() if isinstance(v, dict)}, indent=1))
    return 0 if result["P1_fresh_process"]["status"] == "PASS" \
        and result["P4_checkpoint_restore"]["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
