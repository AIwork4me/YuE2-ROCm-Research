#!/usr/bin/env python3
"""Fail-closed v1.4 preflight for WSL2 / RX 7900 XTX 24 GB / ROCm 10.1.0 B-only."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import platform
import sys
import time

EXPECTED_VAE = "b6d283628913bb41145ba99e2314eef613905ee95f690eb70e8212d5f4965044"
EXPECTED_BASE = "1d55c42c1a9875c34f5d736e15078449992b044e807ce2a138e6cf289a1e59e9"
EXPECTED_DELTA = "20a95c25c4d0ebdeea164661adcfb8a6677b2a0a208e58634aabedd40fd5086d"
EXPECTED_BASE_CONFIG = "ad3477bbef890bf98ae196c1e4b44779494a6231c4ab66f32708eabadf265329"
EXPECTED_VAE_CONFIG = "a5053282e619d241155769b9b26751a5badd1f5644707ea3ebb0c6ed849a038c"
CAMPAIGN_REL = "execution-v1.4/rx7900xtx-wsl2-int8-only"
CAMPAIGN_ID = "YUE2-INT8-1.4-RX7900XTX-WSL2-B"
GPU_NAME = "AMD Radeon RX 7900 XTX"


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def check(require_idle=False, require_assets=True):
    failures = []
    info = {}

    def need(cond, msg):
        if not cond:
            failures.append(msg)

    try:
        import torch, triton, importlib.metadata as im  # noqa: F401
    except Exception as e:
        return {"ok": False, "failures": [f"import failed: {e!r}"], "info": {}}

    info["python"] = sys.executable
    info["prefix"] = sys.prefix
    info["python_version"] = sys.version.split()[0]
    info["torch"] = torch.__version__
    info["hip"] = torch.version.hip
    info["triton"] = im.version("triton")
    info["torchvision"] = im.version("torchvision")
    info["torchaudio"] = im.version("torchaudio")
    info["transformers"] = im.version("transformers")
    info["numpy"] = im.version("numpy")
    info["wsl_kernel"] = platform.release()
    info["machine"] = platform.machine()

    root = os.environ.get("YUE2_ROCM101_ROOT")
    need(bool(root), "YUE2_ROCM101_ROOT not set")
    if root:
        need(str(pathlib.Path(sys.executable)) == root + "/venv/bin/python3",
             f"python outside ROCm10.1 env: {sys.executable}")
        need(str(pathlib.Path(sys.prefix).resolve()).startswith(str(pathlib.Path(root).resolve()) + "/") or
             str(pathlib.Path(sys.prefix).resolve()).startswith(root + "/"),
             f"prefix outside env: {sys.prefix}")
    need(torch.__version__ == "2.14.0+rocm10.1.0", f"torch={torch.__version__}")
    need(bool(torch.version.hip) and torch.version.hip.startswith("7.16"), f"hip={torch.version.hip}")
    need(torch.version.cuda is None, f"cuda={torch.version.cuda}")
    need(torch.cuda.is_available(), "cuda unavailable")
    need(torch.cuda.device_count() == 1, f"device_count={torch.cuda.device_count()}")
    if torch.cuda.is_available() and torch.cuda.device_count() >= 1:
        p = torch.cuda.get_device_properties(0)
        info["gpu"] = p.name
        info["gcn"] = p.gcnArchName
        info["gpu_total_memory_bytes"] = int(p.total_memory)
        info["gpu_mp_count"] = int(p.multi_processor_count)
        try:
            free, total = torch.cuda.mem_get_info()
            info["gpu_mem_get_info_free_bytes"] = int(free)
            info["gpu_mem_get_info_total_bytes"] = int(total)
        except Exception as e:
            failures.append(f"mem_get_info failed: {e!r}")
        need(p.name == GPU_NAME, f"gpu name={p.name!r} expected {GPU_NAME!r}")
        need("W7900" not in p.name, "forbidden W7900 identity")
        need(p.gcnArchName.startswith("gfx1100"), f"gcn={p.gcnArchName}")
        need(24_000_000_000 <= int(p.total_memory) <= 26_000_000_000,
             f"gpu total_memory={p.total_memory} outside RX 7900 XTX 24GB window")
        need(int(p.total_memory) == 25_728_102_400,
             f"gpu total_memory {p.total_memory} != observed RX7900XTX 25728102400")

    need("microsoft-standard-wsl2" in platform.release().lower(), f"not WSL2 kernel: {platform.release()}")
    need(os.path.exists("/dev/dxg"), "/dev/dxg missing")
    need(not os.path.exists("/dev/kfd"), "/dev/kfd must be absent on WSL2")
    need(platform.machine() == "x86_64", f"machine={platform.machine()}")

    need(not any(x.startswith("/opt/venv") or x == "/usr/local/lib/python3.12/dist-packages" for x in sys.path),
         "old sys.path entry")
    ldp = os.environ.get("LD_LIBRARY_PATH", "")
    need(not ldp or not any(x in ldp for x in ("/opt/rocm", "/opt/venv")),
         f"LD_LIBRARY_PATH contaminated: {ldp}")
    need(os.environ.get("SGLANG_YUE2_ROCM_ATEN_FLASH") in (None, "", "1"), "flash fallback env set")
    need(os.environ.get("YUE2_CAMPAIGN_REL") == CAMPAIGN_REL,
         f"YUE2_CAMPAIGN_REL={os.environ.get('YUE2_CAMPAIGN_REL')!r}")
    need(os.environ.get("YUE2_CAMPAIGN_ID") == CAMPAIGN_ID,
         f"YUE2_CAMPAIGN_ID={os.environ.get('YUE2_CAMPAIGN_ID')!r}")
    for k, v in [("YUE2_ARMS", "B"), ("SGLANG_YUE2_INT8", "1"), ("SGLANG_YUE2_INT8_SCOPE", "all"),
                 ("SGLANG_YUE2_INT8_LM_HEAD", "0"), ("SGLANG_YUE2_INT8_FUSED_QUANT", "1"),
                 ("SGLANG_YUE2_JIT_GEMV", "1"), ("SGLANG_YUE2_FAST_SAMPLER", "1"),
                 ("SGLANG_YUE2_STEP_GRAPH", "1"), ("SGLANG_YUE2_FAST_NAR", "1"), ("SGLANG_YUE2_SESSION", "1"),
                 ("SGLANG_YUE2_NAR_QUERY_CHUNK", "auto"), ("SGLANG_YUE2_VELOCITY_GRAPH", "1"),
                 ("MIOPEN_FIND_MODE", "FAST"), ("SGLANG_USE_ROCM_CUDNN_BENCHMARK", "0"),
                 ("OMP_WAIT_POLICY", "passive"), ("GOMP_SPINCOUNT", "0"), ("KMP_BLOCKTIME", "0"),
                 ("SGLANG_YUE2_CAPACITY_24GB", "1"), ("SGLANG_YUE2_VELOCITY_GRAPH_SHAPES", "1"),
                 ("SGLANG_YUE2_GRAPH_IDLE_SESSIONS", "1"),
                 ("SGLANG_YUE2_CAPACITY_FREE_NAR_FUSED", "0"),
                 ("SGLANG_YUE2_MEMORY_LOG", "1")]:
        need(os.environ.get(k) == v, f"env {k}={os.environ.get(k)!r} != {v!r}")
    need(os.environ.get("SGLANG_YUE2_EAGER_DECODE") in ("auto", "0"),
         f"EAGER_DECODE={os.environ.get('SGLANG_YUE2_EAGER_DECODE')}")
    need(os.environ.get("SGLANG_YUE2_INT8_KEEP_BF16") == "*.v,17.down,9.down,16.down",
         f"keep={os.environ.get('SGLANG_YUE2_INT8_KEEP_BF16')}")

    state = os.environ.get("YUE2_QUAL_STATE")
    mode_file = os.environ.get("YUE2_CAMPAIGN_MODE_FILE") or (str(pathlib.Path(state) / "campaign_mode.json") if state else "")
    need(bool(state), "YUE2_QUAL_STATE not set")
    try:
        mode = json.loads(pathlib.Path(mode_file).read_text())
        need(mode.get("allowed_arms") == ["B"], "mode allowed_arms")
        need(mode.get("campaign") == CAMPAIGN_REL, f"mode campaign={mode.get('campaign')}")
        need(mode.get("campaign_id") == CAMPAIGN_ID, "mode campaign_id mismatch")
        need(mode.get("require_runtime_fingerprint") is True, "mode runtime fingerprint not required")
        need(mode.get("require_hardware_identity") is True, "mode hardware identity gate missing")
        need(mode.get("require_24gb_receipts") is True, "mode 24GB receipts gate missing")
        need(mode.get("platform") == "windows11-wsl2", "mode platform mismatch")
        need(mode.get("forbid_historical_scoring_merge") is True, "mode historical merge gate missing")
    except Exception as e:
        failures.append(f"mode file unreadable {mode_file}: {e}")

    vae = pathlib.Path(os.environ.get("SGLANG_YUE2_VAE_DIR", ""))
    base_dir = pathlib.Path(os.environ.get("SGLANG_YUE2_BASE_MODEL", ""))
    delta_dir = pathlib.Path(os.environ.get("INT8_MODEL_PATH", ""))
    link = pathlib.Path(os.environ.get("INT8_LINK_ROOT", "")) / "yue2-3b"
    if require_assets:
        try:
            c = json.loads((vae / "config.json").read_text())
            need(c.get("release_variant") == "legacy", f"vae variant={c.get('release_variant')}")
            need(sha(vae / "model.safetensors") == EXPECTED_VAE, "legacy VAE sha mismatch")
            need(sha(vae / "config.json") == EXPECTED_VAE_CONFIG, "legacy VAE config sha mismatch")
        except Exception as e:
            failures.append(f"vae check failed: {e}")
        try:
            need(sha(base_dir / "model.safetensors") == EXPECTED_BASE, "base model sha mismatch")
            need(sha(base_dir / "config.json") == EXPECTED_BASE_CONFIG, "base config sha mismatch")
            need(sha(delta_dir / "ar_int8.safetensors") == EXPECTED_DELTA, "int8 delta sha mismatch")
            qc = json.loads((delta_dir / "quant_config.json").read_text())
            need(qc.get("format") == "yue2-int8-h128-v1", f"quant format={qc.get('format')}")
            need(len(qc.get("tensors", [])) == 165, f"quant tensor count={len(qc.get('tensors', []))}")
            need(link.exists() and link.resolve() == delta_dir.resolve(),
                 f"INT8 link {link} -> {link.resolve() if link.exists() else None} != {delta_dir.resolve()}")
        except Exception as e:
            failures.append(f"model check failed: {e}")

    maps = open("/proc/self/maps").read().splitlines()
    old = [ln.split()[-1] for ln in maps if ".so" in ln and ("/opt/rocm" in ln or "/opt/venv" in ln)]
    need(not old, f"ROCm 7.2.4 libs loaded: {old[:5]}")
    need(any("_rocm_sdk_core" in ln for ln in maps), "new ROCm core libs not loaded")
    need(any("librocdxg" in ln for ln in maps), "librocdxg not loaded")
    need(not any("/opt/rocm/lib/librocdxg" in ln for ln in maps), "old ROSm librocdxg loaded")

    try:
        import sglang.srt.models.yue2.cuda_graph as cg
        src = pathlib.Path(cg.__file__).read_text()
        need("flash_sliced" not in src, "flash_sliced fallback present in runtime source")
        need("seqused_k=used_lengths" in src, "native flash seqused_k path missing")
        import importlib.util as _ilu
        _spec = _ilu.find_spec("sglang.srt.models.yue2.capacity_24gb")
        need(_spec is not None, "v1.4 capacity_24gb module missing")
        _cg = pathlib.Path(cg.__file__).read_text()
        _nf = pathlib.Path(cg.__file__).with_name("nar_fast.py").read_text()
        need("SGLANG_YUE2_CAPACITY_24GB" in _cg and "SGLANG_YUE2_CAPACITY_24GB" in _nf,
             "v1.4 24GB gate not present in source")
    except Exception as e:
        failures.append(f"sglang check failed: {e}")

    if require_idle:
        try:
            free, total = torch.cuda.mem_get_info()
            info["idle_free_bytes"] = int(free)
            need(free >= 22_000_000_000, f"GPU not idle: free={free}")
        except Exception:
            pass

    return {"schema": "yue2-preflight-rocm101-v14-wsl2/1", "ok": not failures,
            "failures": failures, "info": info,
            "campaign_rel": os.environ.get("YUE2_CAMPAIGN_REL"),
            "campaign_id": os.environ.get("YUE2_CAMPAIGN_ID"),
            "checked_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=pathlib.Path, default=None)
    ap.add_argument("--require-idle", action="store_true")
    ap.add_argument("--no-assets", action="store_true")
    a = ap.parse_args()
    r = check(require_idle=a.require_idle, require_assets=not a.no_assets)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(r, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"ok": r["ok"], "failures": r["failures"], "info": r.get("info")}, indent=2))
    raise SystemExit(0 if r["ok"] else 2)
