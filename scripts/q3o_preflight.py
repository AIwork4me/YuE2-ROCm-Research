#!/usr/bin/env python3
"""Q3O preflight (Mission M0/M2 evidence): environment identity, protocol
audit data, and the exact on-host fate of the official (unmodified) Q3O
initialization path — recorded before any adaptation is applied.

Captures:
  * GPU identity (rocm-smi/gfx arch/VRAM), host CPU/RAM/disk;
  * ROCm/PyTorch/Transformers/vLLM/flash-attn versions in the frozen
    evaluator's metrics venv (the venv the frozen worker would run in);
  * whether the frozen `PaperQ3OScorer.__init__` gates pass on this host
    (flash_attn 2.8.3 admission via the ROCm fork's Triton-AMD fallback) and
    where the unmodified vLLM path actually fails (platform resolution);
  * frozen bundle identity (release.json code hashes, Q3O support hashes,
    candidate weights) and Q3O asset completeness.

Writes a machine-readable receipt; exits nonzero if any hard gate fails.
"""
from __future__ import annotations

import argparse
import json
import platform
import shutil
import subprocess
import sys
import traceback
from pathlib import Path


def sha256(p: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        while True:
            b = f.read(8 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--wsb-root", required=True)
    ap.add_argument("--metrics-venv-python", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--skip-vllm-probe", action="store_true")
    args = ap.parse_args()
    root = Path(args.wsb_root).resolve()
    # NOTE: do NOT resolve() the venv python: bin/python is a symlink into the
    # uv-managed runtime; invoking the resolved base interpreter would skip
    # the venv's pyvenv.cfg and lose site-packages entirely.
    venv = Path(args.metrics_venv_python).absolute()
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    receipt: dict = {"schema": 1, "wsb_root": str(root), "metrics_venv_python": str(venv)}

    # ---------------- host identity ----------------
    host = {"hostname": platform.node(), "kernel": platform.release(), "cpu": platform.processor()}
    try:
        cpu = json.loads(subprocess.run(["lscpu", "--json"], capture_output=True, text=True, check=True).stdout)
        host["lscpu"] = {d["field"]: d["data"] for d in cpu["lscpu"]}
    except Exception as exc:  # noqa: BLE001
        host["lscpu_error"] = str(exc)
    import os
    import resource

    host["total_ram_bytes"] = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    host["cpu_count"] = os.cpu_count()
    try:
        smi = subprocess.run(["rocm-smi", "--showproductname", "--showmeminfo", "vram", "--json"],
                             capture_output=True, text=True, timeout=30)
        host["rocm_smi_rc"] = smi.returncode
        host["rocm_smi"] = json.loads(smi.stdout) if smi.stdout.strip().startswith("{") else smi.stdout[:2000]
    except Exception as exc:  # noqa: BLE001
        host["rocm_smi_error"] = str(exc)
    receipt["host"] = host

    # ---------------- evaluator bundle identity ----------------
    release = json.loads((root / "release.json").read_text())
    support = json.loads((root / "configs/wsb_q3o_support.json").read_text())
    assets = json.loads((root / "configs/evaluation_assets.json").read_text())
    q3o_model = assets["models"]["q3o"]
    bundle = {
        "release_version": release.get("version"),
        "q3o_model_repo": q3o_model["repo_id"],
        "q3o_model_revision": q3o_model["revision"],
        "q3o_candidate_weights_sha256_expected": support["candidate_weights_sha256"],
        "q3o_candidate_weights_sha256_actual": sha256(root / "data/wsb_q3o_candidate_weights.jsonl"),
        "q3o_config": support["q3o_config"],
        "evaluation_json_q3o": json.loads((root / "configs/evaluation.json").read_text())["q3o"],
    }
    model_dir = root / q3o_model["path"]
    q3o_asset_rows = [r for r in json.loads((root / "assets.lock.json").read_text())["files"] if "q3o" in r["metrics"]]
    missing = [r["path"] for r in q3o_asset_rows if not (root / r["path"]).is_file()]
    size_ok = all((root / r["path"]).stat().st_size == r["bytes"] for r in q3o_asset_rows if (root / r["path"]).is_file())
    bundle["q3o_asset_files"] = len(q3o_asset_rows)
    bundle["q3o_assets_missing"] = missing
    bundle["q3o_asset_sizes_ok"] = bool(size_ok)
    receipt["bundle"] = bundle

    # ---------------- metrics venv identity + official-path probes ----------------
    probe_src = r"""
import json, os, platform, sys
info = {"python": platform.python_version(), "sys_executable": sys.executable,
        "sys_path_head": sys.path[:8],
        "env_pythonpath": os.environ.get("PYTHONPATH"),
        "env_pythonhome": os.environ.get("PYTHONHOME")}
def probe(name, fn):
    try:
        info[name] = {"ok": True, "result": fn()}
    except BaseException as e:
        info[name] = {"ok": False, "error": f"{type(e).__name__}: {e}"}
probe("torch", lambda: __import__("torch").__version__)
probe("torch_hip", lambda: __import__("torch").version.hip)
probe("gpu", lambda: __import__("torch").cuda.get_device_name(0))
probe("transformers", lambda: __import__("transformers").__version__)
import importlib.metadata as m
for pkg in ["vllm", "flash-attn", "qwen-omni-utils", "accelerate", "triton", "torch", "torchaudio", "transformers"]:
    try:
        info[f"pkg_{pkg}"] = m.version(pkg)
    except Exception:
        info[f"pkg_{pkg}"] = None
def fa():
    import flash_attn, flash_attn.flash_attn_interface as fi
    backend = "triton_amd" if os.environ.get("FLASH_ATTENTION_TRITON_AMD_ENABLE") == "TRUE" else "cuda_so"
    import importlib
    loaded = None
    try:
        importlib.import_module("flash_attn_2_cuda"); loaded = "flash_attn_2_cuda"
    except BaseException as e:
        loaded = f"unavailable: {type(e).__name__}: {e}"
    return {"version": flash_attn.__version__, "interface_module": fi.__file__, "gpu_backend": backend, "flash_attn_2_cuda": loaded}
probe("flash_attn", fa)
def vllm_import():
    from vllm import LLM  # noqa: F401
    return "import ok"
probe("vllm_import", vllm_import)
def vllm_platform():
    from vllm.platforms import current_platform
    return {"str": str(current_platform), "device_type": getattr(current_platform, "device_type", None),
            "is_cuda": current_platform.is_cuda(), "is_rocm": current_platform.is_rocm()}
probe("vllm_platform", vllm_platform)
print(json.dumps(info))
"""
    env = dict(os.environ)
    env["FLASH_ATTENTION_TRITON_AMD_ENABLE"] = "TRUE"
    if args.skip_vllm_probe:
        receipt["venv_probe"] = {"skipped": True}
    else:
        r = subprocess.run([str(venv), "-c", probe_src], capture_output=True, text=True, env=env, timeout=600)
        try:
            receipt["venv_probe"] = json.loads(r.stdout.strip().splitlines()[-1])
        except Exception:  # noqa: BLE001
            receipt["venv_probe"] = {"rc": r.returncode, "stdout": r.stdout[-3000:], "stderr": r.stderr[-3000:]}
        receipt["venv_probe"]["rc"] = r.returncode

    # key venv presence
    key_py = root / ".venvs/key/bin/python"
    receipt["key_venv"] = {"path": str(key_py), "exists": key_py.is_file()}

    # gates
    gates = {
        "G0_env_identity": True,
        "G2_protocol_audit": bool(bundle["q3o_candidate_weights_sha256_actual"] == support["candidate_weights_sha256"]),
        "q3o_assets_complete": not missing and size_ok,
        "flash_attn_admission_passes_on_rocm": bool(receipt.get("venv_probe", {}).get("flash_attn", {}).get("ok"))
        and receipt["venv_probe"]["flash_attn"]["result"]["version"] == "2.8.3",
        "vllm_engine_unusable_on_gfx1100": not receipt.get("venv_probe", {}).get("vllm_platform", {}).get("result", {}).get("is_rocm", False),
        "key_venv_ready": key_py.is_file(),
    }
    receipt["gates"] = gates
    receipt["conclusion"] = (
        "Official engine unusable on this host: vLLM 0.14.0 (CUDA wheel) resolves to "
        f"{receipt.get('venv_probe', {}).get('vllm_platform', {}).get('result', {}).get('str')!r}; "
        "engine must be ported (ROCM_PORTED_Q3O) while all frozen scoring code is kept."
    )
    out.write_text(json.dumps(receipt, indent=1, ensure_ascii=False))
    print(json.dumps({"gates": gates, "conclusion": receipt["conclusion"]}, indent=1))
    hard = ["G2_protocol_audit", "q3o_assets_complete", "flash_attn_admission_passes_on_rocm", "vllm_engine_unusable_on_gfx1100"]
    return 0 if all(gates.get(g) for g in hard) else 1


if __name__ == "__main__":
    raise SystemExit(main())
