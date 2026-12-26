#!/usr/bin/env python3
"""Stable runtime fingerprint for execution-v1.4 WSL2 / RX7900XTX (no PID/time fields)."""
from __future__ import annotations
import hashlib, json, os, sys
from pathlib import Path

Q = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("YUE2_ROCM101_ROOT") or (Path.home() / "yue2-rocm101"))
PINS = {
    "sglang_repo": "yiakwy-xpu-ml-framework-team/AMD-sglang-benchmark-fork",
    "sglang_commit": "5a105f03787dd0e6cea184fcff3353afa9857534",
    "flash_float_repo": "yiakwy-xpu-ml-framework-team/flash-float-jit-kernels",
    "flash_float_commit": "ce4bdb51fa4361591cbd7c6a3552cfe352c2d5e0",
    "base_model_repo": "m-a-p/YuE2-3B",
    "base_model_revision": "8f24312f187763b9854adeec87e437e2b03bbff1",
    "int8_delta_repo": "yiakwy-xpu-team/YuE2-3B-INT8-H128",
    "int8_delta_revision": "039ec60a5fafdef914b47962234648cc12e81611",
    "vae_legacy_repo": "m-a-p/YuE2-Vae-legacy",
    "vae_legacy_revision": "b54118f0fc462f08999d1ec07e88817f4ee3f770",
    "evaluator_release": "2026.09.09.2",
    "evaluator_bundle_sha256": "bd550b36f1fc43cad3254a9897dd3a078e50c4eb9e8d4f295ac4b5e81d1fc4fd",
}
EXPECTED = {
    "base_sha": "1d55c42c1a9875c34f5d736e15078449992b044e807ce2a138e6cf289a1e59e9",
    "delta_sha": "20a95c25c4d0ebdeea164661adcfb8a6677b2a0a208e58634aabedd40fd5086d",
    "vae_sha": "b6d283628913bb41145ba99e2314eef613905ee95f690eb70e8212d5f4965044",
}

def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()

def digest_obj(obj) -> str:
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest()

def patch_digests() -> dict:
    out = {}
    for name in ("0001-sglang-gfx1100-compat-fused-int8-quant-server-identity.patch",
                 "0002-flash-float-gfx1100.patch",
                 "0003-v14-24gb-memory-controls.patch"):
        p = Q / "patches" / name
        if p.is_file():
            out[name] = sha_file(p)
    return out

def build(identity: dict | None = None, *, campaign_rel: str | None = None,
          campaign_id: str | None = None, include_process_probe: bool = True) -> dict:
    import importlib.metadata as im
    identity = identity or {}
    env = identity.get("execution_environment") or os.environ
    def _ver(name, default=None):
        try:
            return im.version(name)
        except Exception:
            return default
    dev = identity.get("device") or identity.get("gpu") or {}
    gpu_name = dev.get("name")
    gcn = dev.get("gcn_arch") or dev.get("gcnArchName")
    if not gpu_name or not gcn:
        import torch
        props = torch.cuda.get_device_properties(0)
        gpu_name = gpu_name or props.name
        gcn = gcn or props.gcnArchName
    if not gpu_name or "W7900" in gpu_name or not gcn.startswith("gfx1100"):
        raise ValueError(f"invalid GPU identity: name={gpu_name!r} gcn={gcn!r}")
    if identity:
        torch_v = identity.get("torch") or "2.14.0+rocm10.1.0"
        hip_v = identity.get("torch_hip") or "7.16.26385"
        py_v = identity.get("python") or sys.version.split()[0]
    else:
        import torch
        torch_v = torch.__version__
        hip_v = torch.version.hip
        py_v = sys.version.split()[0]
    torchvision_v = _ver("torchvision")
    torchaudio_v = _ver("torchaudio")
    triton_v = _ver("triton")
    transformers_v = _ver("transformers")
    numpy_v = _ver("numpy")
    rocm_sdk_v = _ver("rocm-sdk-core", "10.1.0")
    sm = (env or {}).get("SGLANG_YUE2_STEP_GRAPH", os.environ.get("SGLANG_YUE2_STEP_GRAPH", "1"))
    eager = (env or {}).get("SGLANG_YUE2_EAGER_DECODE", os.environ.get("SGLANG_YUE2_EAGER_DECODE", "auto"))
    worker = (identity.get("worker_runtime") or {}).get("runtime") or {}
    dispatch = (worker.get("quant_dispatch") or (identity.get("runtime_identity") or {}).get("quant_dispatch") or {})
    patch_info = worker.get("patch_info") or {}
    try:
        import importlib.util
        nar_backend = "sgl_kernel_aot" if importlib.util.find_spec("sgl_kernel") else "triton_fallback"
    except Exception:
        nar_backend = "triton_fallback"
    runtime_source = identity.get("runtime_source") or {}
    pd = patch_digests()
    fp = {
        "schema": "yue2-runtime-fingerprint/1",
        "campaign_rel": campaign_rel or os.environ.get("YUE2_CAMPAIGN_REL", "execution-v1.4/rx7900xtx-wsl2-int8-only"),
        "campaign_id": campaign_id or os.environ.get("YUE2_CAMPAIGN_ID", "YUE2-INT8-1.4-RX7900XTX-WSL2-B"),
        "runtime": {
            "rocm": "10.1.0", "rocm_sdk": rocm_sdk_v, "python": py_v,
            "torch": torch_v, "torchvision": torchvision_v, "torchaudio": torchaudio_v,
            "hip": hip_v, "triton": triton_v, "transformers": transformers_v, "numpy": numpy_v,
        },
        "gpu": {"name": gpu_name, "gcn_arch": gcn, "count": 1,
                "total_memory_bytes": dev.get("total_memory_bytes")},
        "pins": PINS,
        "sources": {
            "sglang_runtime_source_digest": runtime_source.get("digest"),
            "patch_digests": pd,
            "patch_bundle_digest": digest_obj(pd),
        },
        "models": {
            "base_model_sha256": EXPECTED["base_sha"],
            "int8_delta_sha256": EXPECTED["delta_sha"],
            "vae_release": "legacy",
            "vae_legacy_sha256": EXPECTED["vae_sha"],
        },
        "acceleration": {
            "attention_backend": "flash",
            "seqused_k_non_null": True,
            "graph_mode": {"execution": "cuda_graph", "capture": True,
                           "eager_decode": False if str(eager) in ("auto", "0") else True,
                           "step_mode": str(sm) == "1"},
            "sampler_backend": "deepselect_step_graph",
            "int8": {
                "format": "int8_h128", "patched_modules": int(patch_info.get("patched_modules", 165)),
                "fused": bool(dispatch.get("fused", True)), "mode": dispatch.get("mode", "fused"),
                "activation_quant_symbol": dispatch.get("symbol", "quantize_act_h128"),
                "gemv_kernel": "gemv_int8_block_kernel",
                "extension_name": dispatch.get("extension_name"),
                "extension_version": dispatch.get("extension_version"),
                "keep_bf16": ["*.v", "16.down", "17.down", "9.down"],
                "lm_head": "bf16",
            },
            "nar_backend": nar_backend,
            "vae": {
                "release_variant": "legacy", "dtype": "float32",
                "core_frames": 1024, "halo_frames": 16,
                "miopen_find_mode": env.get("MIOPEN_FIND_MODE", "FAST"),
                "cudnn_benchmark": env.get("SGLANG_USE_ROCM_CUDNN_BENCHMARK", "0"),
            },
        },
        "evaluator_identity": "wsb_metrics-2026.09.09.2-rocm-patched",
        "capacity": {
            "policy": "v14-24gb-pool-controls-v1",
            "master_gate": env.get("SGLANG_YUE2_CAPACITY_24GB", os.environ.get("SGLANG_YUE2_CAPACITY_24GB")),
            "velocity_graph_shapes": env.get("SGLANG_YUE2_VELOCITY_GRAPH_SHAPES", os.environ.get("SGLANG_YUE2_VELOCITY_GRAPH_SHAPES")),
            "graph_idle_sessions": env.get("SGLANG_YUE2_GRAPH_IDLE_SESSIONS", os.environ.get("SGLANG_YUE2_GRAPH_IDLE_SESSIONS")),
            "free_nar_fused": env.get("SGLANG_YUE2_CAPACITY_FREE_NAR_FUSED", os.environ.get("SGLANG_YUE2_CAPACITY_FREE_NAR_FUSED")),
            "memory_log": env.get("SGLANG_YUE2_MEMORY_LOG", os.environ.get("SGLANG_YUE2_MEMORY_LOG")),
        },
    }
    fp["fingerprint_sha256"] = digest_obj(fp)
    return fp

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--identity-json", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    ident = json.loads(a.identity_json.read_text()) if a.identity_json else None
    fp = build(ident)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(fp, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"fingerprint_sha256": fp["fingerprint_sha256"], "runtime": fp["runtime"],
                      "nar_backend": fp["acceleration"]["nar_backend"]}, indent=2))
