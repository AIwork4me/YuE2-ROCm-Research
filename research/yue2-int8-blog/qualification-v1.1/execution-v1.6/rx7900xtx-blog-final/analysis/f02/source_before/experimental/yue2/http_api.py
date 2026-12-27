# SPDX-License-Identifier: Apache-2.0
"""Direct-curl HTTP route for the YuE2 multimodal pipeline.

This module is intentionally kept out of the core multimodal API until the
audio-generation request schema is upstreamed.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Literal, Optional

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from sglang.multimodal_gen.runtime.entrypoints.openai.utils import (
    build_sampling_params,
    process_generation_batch,
)
from sglang.multimodal_gen.runtime.scheduler_client import async_scheduler_client
from sglang.multimodal_gen.runtime.server_args import get_global_server_args
from sglang.multimodal_gen.runtime.entrypoints.utils import prepare_request
from sglang.multimodal_gen.configs.sample.sampling_params import generate_request_id
from sglang.srt.observability.trace import extract_trace_headers


router = APIRouter(prefix="/v1/audio", tags=["audio"])

_IDENTITY_CACHE: dict | None = None
_SERVER_STARTED_UTC = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _file_entry(path: Path) -> dict:
    if not path.is_file():
        return {"path": str(path), "exists": False}
    return {
        "path": str(path),
        "realpath": str(path.resolve()),
        "bytes": path.stat().st_size,
        "sha256": _sha256_file(path),
    }


def _model_entry(directory: Path, patterns: tuple[str, ...]) -> dict:
    entries = {}
    for pattern in patterns:
        for path in sorted(directory.glob(pattern)):
            if path.is_file():
                entries[path.name] = _file_entry(path)
    return entries


def _runtime_source_digest() -> dict:
    import sglang

    pkg_root = Path(sglang.__file__).resolve().parent
    yue2_dir = pkg_root / "srt" / "models" / "yue2"
    files = {}
    h = hashlib.sha256()
    for path in sorted(list(yue2_dir.glob("*.py")) +
                       list((yue2_dir / "csrc").glob("*"))):
        if path.is_file():
            digest = _sha256_file(path)
            rel = str(path.relative_to(pkg_root))
            files[rel] = digest
            h.update(rel.encode())
            h.update(digest.encode())
    for rel in (
        "multimodal_gen/runtime/pipelines/yue2_pipeline.py",
        "multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/yue2/ar.py",
        "multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/yue2/nar.py",
        "multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/yue2/vae.py",
        "multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/yue2/artifacts.py",
        "multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/yue2/request.py",
    ):
        path = pkg_root / rel
        if path.is_file():
            digest = _sha256_file(path)
            files[rel] = digest
            h.update(rel.encode())
            h.update(digest.encode())
    repo_root = pkg_root.parent.parent
    commit = None
    try:
        head = (repo_root / ".git" / "HEAD").read_text().strip()
        if head.startswith("ref: "):
            ref = repo_root / ".git" / head.split(" ", 1)[1]
            commit = ref.read_text().strip()
        else:
            commit = head
    except OSError:
        commit = os.environ.get("SGLANG_GIT_COMMIT")
    return {"package_root": str(pkg_root), "git_commit": commit,
            "digest": h.hexdigest(), "files": files}


def _vae_entry(vae_dir: Path) -> dict:
    config_path = vae_dir / "config.json"
    config = json.loads(config_path.read_text()) if config_path.is_file() else {}
    return {
        "dir": str(vae_dir),
        "realpath": str(vae_dir.resolve()),
        "release_variant": config.get("release_variant"),
        "decode_core_frames": config.get("decode_core_frames"),
        "decode_halo_frames": config.get("decode_halo_frames"),
        "config_sha256": _sha256_file(config_path) if config_path.is_file() else None,
        "weights": _model_entry(vae_dir, ("*.safetensors", "weights_manifest.json")),
    }


def build_server_identity(server_args) -> dict:
    global _IDENTITY_CACHE
    if _IDENTITY_CACHE is not None:
        return _IDENTITY_CACHE
    import torch

    model_path = Path(server_args.model_path)
    model_real = model_path.resolve()
    quant_config = None
    delta_path = model_real / "ar_int8.safetensors"
    if delta_path.is_file():
        quant_path = model_real / "quant_config.json"
        if quant_path.is_file():
            quant_config = json.loads(quant_path.read_text())
        base = os.environ.get("SGLANG_YUE2_BASE_MODEL") or (
            quant_config or {}).get("base_model") or (quant_config or {}).get("source_model")
        base_dir = Path(base).resolve() if base else None
    else:
        base_dir = model_real
    vae_dir = Path(os.environ.get(
        "SGLANG_YUE2_VAE_DIR", model_real.parent / "YuE2-Vae")).resolve()
    int8_info = {}
    worker_runtime = None
    try:
        from sglang.srt.models.yue2 import int8_h128
        int8_info = {
            "enabled": int8_h128.enabled(),
            "patch_info": int8_h128.PATCH_INFO,
            "dispatch": int8_h128.quant_dispatch() if int8_h128._MODULE is not None else None,
            "extension_symbols": {
                name: hasattr(int8_h128._MODULE, name)
                for name in ("linear", "quantize_act_h128")
                if int8_h128._MODULE is not None
            },
        }
    except Exception as exc:  # noqa: BLE001
        int8_info = {"error": f"{type(exc).__name__}: {exc}"}
    worker_file = os.environ.get("SGLANG_YUE2_WORKER_IDENTITY_FILE", "")
    if worker_file and Path(worker_file).is_file():
        try:
            worker_runtime = json.loads(Path(worker_file).read_text())
            int8_info["worker"] = worker_runtime.get("runtime")
        except Exception as exc:  # noqa: BLE001
            worker_runtime = {"error": f"{type(exc).__name__}: {exc}"}
    env_keys = sorted(
        {k for k in os.environ if k.startswith("SGLANG_YUE2_")}
        | {"MIOPEN_FIND_MODE", "SGLANG_USE_ROCM_CUDNN_BENCHMARK",
           "OMP_WAIT_POLICY", "GOMP_SPINCOUNT", "KMP_BLOCKTIME",
           "ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES"}
    )
    props = torch.cuda.get_device_properties(0) if torch.cuda.is_available() else None
    identity = {
        "schema": "yue2-audio-server-identity/1",
        "captured_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "server_started_utc": _SERVER_STARTED_UTC,
        "pid": os.getpid(),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "torch_hip": torch.version.hip,
        "device": {
            "name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "gcn_arch": getattr(props, "gcnArchName", None) if props else None,
            "total_memory_bytes": int(props.total_memory) if props else None,
            "multi_processor_count": int(props.multi_processor_count) if props else None,
        },
        "server_args": {
            "model_path": str(model_path),
            "model_path_is_symlink": model_path.is_symlink(),
            "model_realpath": str(model_real),
            "num_gpus": getattr(server_args, "num_gpus", None),
            "tp_size": getattr(server_args, "tp_size", None),
            "version": getattr(server_args, "version", None),
        },
        "execution_environment": {k: os.environ.get(k) for k in env_keys},
        "base_model": {
            "dir": str(base_dir) if base_dir else None,
            "realpath": str(base_dir.resolve()) if base_dir else None,
            "files": _model_entry(base_dir, ("*.safetensors", "*.tiktoken",
                                             "config.json", "yue2_generation_config.json",
                                             "weights_manifest.json")) if base_dir and base_dir.is_dir() else {},
        },
        "int8_delta": {
            "dir": str(model_real),
            "quant_config": quant_config,
            "files": _model_entry(model_real, ("*.safetensors", "quant_config.json")) if quant_config else {},
            "runtime": int8_info,
        },
        "vae": _vae_entry(vae_dir),
        "worker_runtime": worker_runtime,
        "runtime_source": _runtime_source_digest(),
        "torch_runtime": {
            "num_threads": torch.get_num_threads(),
            "num_interop_threads": torch.get_num_interop_threads(),
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
        },
        "sampling_defaults": {
            "ode_steps": 32, "ode_method": "midpoint", "context": 24576,
            "abc": {"temperature": 0.7, "top_p": 0.9, "top_k": 30,
                    "repetition_penalty": 1.005, "penalty_window": 100, "min_tokens": 32},
            "semantic": {"temperature": 1.0, "top_p": 0.95, "top_k": 100,
                         "repetition_penalty": 1.2, "penalty_window": 50, "min_tokens": 200},
        },
        "vae_core_frames": 1024, "vae_halo_frames": 16,
        "wav_format": {"container": "WAV", "subtype": "FLOAT", "sample_rate": 48000, "channels": 2},
    }
    _IDENTITY_CACHE = identity
    return identity


@router.get("/identity")
async def audio_server_identity():
    return build_server_identity(get_global_server_args())


class Yue2AudioGenerationsRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    style: str = Field(..., description="style/tags")
    lyrics: str = Field("", description="lyrics text")
    cot: Literal["off", "melody", "full"] = "full"
    abc: Optional[str] = Field(None, description="optional ABC score")
    seed: int = Field(831001, ge=0)
    ode_steps: int = Field(32, ge=1, le=128)
    semantic_max_tokens: int = Field(9000, ge=1)
    abc_max_tokens: int = Field(4096, ge=1)
    vae_core_frames: int = Field(1024, ge=1)
    vae_halo_frames: int = Field(16, ge=0)
    output_path: Optional[str] = Field(None, description="output directory")
    output_file_name: Optional[str] = Field(None, description="output file name")
    cfg_scale: Optional[float] = Field(None, description="classifier-free guidance scale")
    artifacts_dir: Optional[str] = Field(
        None, description="export plan/semantic/latent/request/config artifacts here")
    trace_profile: bool = Field(False, description="capture a torch profiler trace for this request")


@router.post("/generations")
@router.post("/music/generations")
async def generate_audio(
    request: Yue2AudioGenerationsRequest,
    raw_request: Request,
):
    server_args = get_global_server_args()
    request_id = generate_request_id()
    prompt_payload = {
        "style": request.style,
        "lyrics": request.lyrics,
        "cot": request.cot,
        "seed": request.seed,
        "abc": request.abc,
        "cfg_scale": request.cfg_scale,
        "id": request.output_file_name or request_id,
    }
    if request.artifacts_dir:
        prompt_payload["artifacts_dir"] = request.artifacts_dir
    sampling = build_sampling_params(
        request_id,
        prompt=json.dumps(prompt_payload, ensure_ascii=False),
        style=request.style,
        lyrics=request.lyrics,
        cot=request.cot,
        request_abc=request.abc,
        seed=request.seed,
        cfg_scale=request.cfg_scale,
        num_inference_steps=request.ode_steps,
        ode_steps=request.ode_steps,
        abc_max_tokens=request.abc_max_tokens,
        semantic_max_tokens=request.semantic_max_tokens,
        vae_core_frames=request.vae_core_frames,
        vae_halo_frames=request.vae_halo_frames,
        output_sample_rate=48000,
        output_path=request.output_path or server_args.output_path,
        output_file_name=request.output_file_name or f"{request_id}.wav",
    )
    trace_headers = extract_trace_headers(raw_request.headers)
    batch = prepare_request(
        server_args=server_args,
        sampling_params=sampling,
        external_trace_header=trace_headers,
    )
    trace_dir = os.environ.get("SGLANG_YUE2_HTTP_TRACE_DIR", "")
    trace_info = None
    if request.trace_profile and trace_dir:
        from torch.profiler import ProfilerActivity, profile as torch_profile

        Path(trace_dir).mkdir(parents=True, exist_ok=True)
        with torch_profile(
            activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
            record_shapes=False,
            profile_memory=False,
        ) as prof:
            save_file_path_list, result = await process_generation_batch(
                async_scheduler_client, batch
            )
        trace_path = Path(trace_dir) / f"{request_id}.json"
        prof.export_chrome_trace(str(trace_path))
        trace_info = {
            "file_name": trace_path.name,
            "sha256": _sha256_file(trace_path),
            "bytes": trace_path.stat().st_size,
            "profiler": "torch.profiler CPU+CUDA (HIP events)",
        }
    else:
        save_file_path_list, result = await process_generation_batch(
            async_scheduler_client, batch
        )
    if not save_file_path_list:
        raise HTTPException(status_code=500, detail="YuE2 returned no audio output")
    audio_path = save_file_path_list[0]
    extra = getattr(result, "extra", None) or {}
    req_obj = extra.get("yue2_request")
    effective_request = None
    if req_obj is not None:
        effective_request = {
            "cot": req_obj.cot,
            "seed": req_obj.seed,
            "cfg_scale": float(req_obj.guidance),
            "external_abc": req_obj.abc is not None,
            "request_id": req_obj.id,
        }
    return {
        "id": request_id,
        "object": "audio.generation",
        "audio": audio_path,
        "sample_rate": 48000,
        "inference_time_s": (
            result.metrics.total_duration_s
            if result.metrics is not None
            else None
        ),
        "peak_memory_mb": result.peak_memory_mb,
        "yue2_timing": extra.get("yue2_timing"),
        "yue2_stage_seconds": {
            key: extra.get(key)
            for key in ("yue2_nar_seconds", "yue2_vae_seconds",
                        "yue2_vae_decode_seconds", "yue2_vae_write_seconds",
                        "yue2_audio_seconds")
        },
        "yue2_nar_fast": extra.get("yue2_nar_fast"),
        "yue2_wav_subtype": extra.get("yue2_wav_subtype"),
        "yue2_vae_decode_seconds": extra.get("yue2_vae_decode_seconds"),
        "yue2_vae_write_seconds": extra.get("yue2_vae_write_seconds"),
        "yue2_request_id": extra.get("yue2_request_id"),
        "yue2_runtime_identity": extra.get("yue2_runtime_identity"),
        "yue2_effective_request": effective_request,
        "yue2_trace": trace_info,
    }
