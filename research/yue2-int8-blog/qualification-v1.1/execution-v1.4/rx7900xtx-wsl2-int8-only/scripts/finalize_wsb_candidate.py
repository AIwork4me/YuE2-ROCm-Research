#!/usr/bin/env python3
"""Finalize one WildSongBench candidate directory with real server identity.

Writes true PCM24 FLAC from the server's FLOAT WAV (official clamp order),
keeps the true quantization field (INT8 is never relabeled BF16), records
separate float/PCM24/container hashes and stop reasons, and verifies artifacts.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

EXPECTED = {
    "base_sha": "1d55c42c1a9875c34f5d736e15078449992b044e807ce2a138e6cf289a1e59e9",
    "base_config_sha": "ad3477bbef890bf98ae196c1e4b44779494a6231c4ab66f32708eabadf265329",
    "delta_sha": "20a95c25c4d0ebdeea164661adcfb8a6677b2a0a208e58634aabedd40fd5086d",
    "vae_sha": "b6d283628913bb41145ba99e2314eef613905ee95f690eb70e8212d5f4965044",
    "vae_config_sha": "a5053282e619d241155769b9b26751a5badd1f5644707ea3ebb0c6ed849a038c",
}
GENERATION = {
    "abc": {"temperature": 0.7, "top_p": 0.9, "top_k": 30,
            "repetition_penalty": 1.005, "penalty_window": 100,
            "min_tokens": 32, "max_tokens": 4096},
    "semantic": {"temperature": 1.0, "top_p": 0.95, "top_k": 100,
                 "repetition_penalty": 1.2, "penalty_window": 50,
                 "min_tokens": 200, "max_tokens": 9000},
    "ode_steps": 32, "ode_method": "midpoint", "context": 24576,
    "version": "yue2-native-v1",
}
WAV_SUBTYPE = "FLOAT"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def identity(value) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def canonical_config_fingerprint(config: dict, weights: dict) -> str:
    """Stable B config fingerprint excluding volatile server PID/time/env."""
    c = {k: v for k, v in config.items()
         if k not in {"server_identity_digest", "execution_environment",
                      "runtime_fingerprint", "campaign_id"}}
    return identity({"config": c, "weights": weights})


def stable_identity(value, *, _parent: str = ""):
    """Remove volatile pid/timestamp fields before identity comparison.

    The frozen B config fingerprint must be identical across server restarts
    and candidate slots; PIDs, capture/start times and worker PIDs never enter
    the comparison identity.
    """
    if isinstance(value, dict):
        out = {}
        for k, v in value.items():
            if k in {"pid", "captured_utc", "server_started_utc", "heartbeat_utc",
                     "started_utc", "finished_utc", "timestamp_utc"}:
                continue
            out[k] = stable_identity(v, _parent=k)
        return out
    if isinstance(value, list):
        return [stable_identity(v, _parent=_parent) for v in value]
    return value


def write_json(path: Path, value) -> None:
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    with tmp.open("rb") as f:
        os.fsync(f.fileno())
    tmp.replace(path)


def collect_hashes(directory: Path, exclude=("result.json",)) -> dict:
    return {str(p.relative_to(directory)): {"sha256": sha256_file(p), "bytes": p.stat().st_size}
            for p in sorted(directory.rglob("*"))
            if p.is_file() and p.name not in exclude}


def stop_info(phase: dict, budget: int) -> dict:
    truncated = bool((phase or {}).get("truncated"))
    output_tokens = int(phase.get("output_tokens", 0))
    content_tokens = int(phase.get("content_tokens", 0))
    stop = "cap" if truncated or content_tokens >= budget else "eos"
    eos = (not truncated) and (output_tokens >= content_tokens)
    return {
        "stop_reason": stop, "eos": eos, "truncated": truncated,
        "output_tokens": output_tokens, "content_tokens": content_tokens,
        "budget": budget, "terminal_token_present": output_tokens > content_tokens,
    }


PATH_ALIASES = (
    ("YuE2-3B-int8-h128", "model:base+int8-delta"),
    ("YuE2-3B", "model:base"),
    ("YuE2-Vae-legacy", "model:vae-legacy"),
    ("YuE2-Vae", "model:vae-default"),
)


def sanitize_env(env: dict) -> dict:
    out = {}
    for key, value in sorted(env.items()):
        if key in {"SGLANG_YUE2_WORKER_IDENTITY_FILE", "TORCH_EXTENSIONS_DIR"}:
            out[key] = "alias:runtime-state" if value else None
            continue
        if isinstance(value, str):
            for old, new in PATH_ALIASES:
                value = value.replace(old, new)
            if value.startswith("/"):
                value = "alias:local-path"
        out[key] = value
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate-dir", type=Path, required=True)
    ap.add_argument("--arm", choices=["A", "B"], required=True)
    ap.add_argument("--prompt-index", type=int, required=True)
    ap.add_argument("--candidate-index", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--slot-id", required=True)
    ap.add_argument("--response-json", type=Path, required=True)
    ap.add_argument("--identity-json", type=Path, required=True)
    ap.add_argument("--vae-release", default="legacy")
    ap.add_argument("--keep-wav", action="store_true")
    ap.add_argument("--campaign-id", default=os.environ.get("YUE2_CAMPAIGN_ID"))
    ap.add_argument("--runtime-fingerprint", default=os.environ.get("YUE2_RUNTIME_FINGERPRINT"))
    args = ap.parse_args()
    cand = args.candidate_dir
    response = json.loads(args.response_json.read_text())
    identity_obj = json.loads(args.identity_json.read_text())
    timing = response.get("yue2_timing") or {}
    stage = response.get("yue2_stage_seconds") or {}
    if response.get("yue2_wav_subtype") != WAV_SUBTYPE:
        raise ValueError(f"server WAV subtype is not FLOAT: {response.get('yue2_wav_subtype')}")
    eff = response.get("yue2_effective_request") or {}
    if eff.get("cot") != "full" or eff.get("cfg_scale") != 1.0 or eff.get("external_abc") is not False:
        raise ValueError(f"effective request mismatch: {eff}")
    if eff.get("seed") != args.seed:
        raise ValueError("effective seed mismatch")
    wav = cand / "audio.wav"
    if not wav.is_file():
        raise FileNotFoundError(wav)
    info = sf.info(str(wav))
    if info.format != "WAV" or info.subtype != WAV_SUBTYPE or info.samplerate != 48000 or info.channels != 2:
        raise ValueError(f"unexpected server WAV: {info}")
    float_audio, sr = sf.read(str(wav), always_2d=True, dtype="float64")
    if sr != 48000 or float_audio.shape[1] != 2 or not np.isfinite(float_audio).all():
        raise ValueError("invalid FLOAT WAV samples")
    wav_sha = sha256_file(wav)
    wav_bytes = wav.stat().st_size
    float_samples_sha = hashlib.sha256(
        np.ascontiguousarray(float_audio, dtype="<f4").tobytes()).hexdigest()
    clamped = np.clip(float_audio, -1.0, 1.0)
    flac_path = cand / "audio.flac"
    tmp_flac = cand / "audio.flac.tmp"
    sf.write(str(tmp_flac), clamped, sr, subtype="PCM_24", format="FLAC")
    with tmp_flac.open("rb") as _f:
        os.fsync(_f.fileno())
    tmp_flac.replace(flac_path)
    finfo = sf.info(str(flac_path))
    if finfo.format != "FLAC" or finfo.subtype != "PCM_24" or finfo.samplerate != 48000 or finfo.channels != 2:
        raise ValueError(f"bad PCM24 FLAC: {finfo}")
    if finfo.frames != len(float_audio):
        raise ValueError("FLAC frame count mismatch")
    pcm_int, pcm_sr = sf.read(str(flac_path), dtype="int32", always_2d=True)
    # PCM24 samples are stored in the high 24 bits of int32 by libsndfile.
    if np.any(pcm_int & 0xFF):
        raise ValueError("FLAC is not packed 24-bit PCM")
    pcm24_samples_sha = hashlib.sha256(np.ascontiguousarray(pcm_int, dtype="<i4").tobytes()).hexdigest()
    flac_sha = sha256_file(flac_path)

    # Move exported artifacts to the official candidate root layout.
    art_dir = cand / "artifacts"
    moved = set()
    for name in ("latent.npy", "semantic.npy", "prefix.npy", "abc_tokens.npy",
                 "plan.json", "plan_manifest.json", "request.json", "score.abc"):
        src = art_dir / name
        dst = cand / name
        if src.is_file():
            if dst.exists():
                dst.unlink()
            src.replace(dst)
            moved.add(name)
    if art_dir.is_dir() and not any(art_dir.iterdir()):
        art_dir.rmdir()
    request = json.loads((cand / "request.json").read_text())
    if request.get("cot") != "full" or request.get("cfg_scale") != 1.0 or request.get("abc") is not None:
        raise ValueError("exported request violates WSB protocol")
    if request.get("seed") != args.seed:
        raise ValueError("exported seed mismatch")
    if not (cand / "score.abc").is_file():
        plan_obj = json.loads((cand / "plan.json").read_text())
        abc_ids = plan_obj.get("abc_ids") or []
        if abc_ids:
            repo_root = os.environ.get("SGLANG_REPO", "runtime/sglang")
            sys.path.insert(0, str(Path(repo_root) / "python"))
            from sglang.srt.models.yue2.tokenization_yue2 import YuE2TextTokenizer
            tokenizer_dir = Path(os.environ.get("YUE2_TOKENIZER_DIR",
                                                str(Path(os.environ.get("MODEL_ROOT", "models")) / "YuE2-3B")))
            tok = YuE2TextTokenizer(tokenizer_dir / "qwen.tiktoken")
            (cand / "score.abc").write_bytes(tok.decode([int(x) for x in abc_ids]).encode("utf-8"))

    base_files = identity_obj.get("base_model", {}).get("files", {})
    vae_files = identity_obj.get("vae", {}).get("weights", {})
    delta_files = identity_obj.get("int8_delta", {}).get("files", {})
    if base_files.get("model.safetensors", {}).get("sha256") != EXPECTED["base_sha"]:
        raise ValueError("base model sha mismatch")
    if vae_files.get("model.safetensors", {}).get("sha256") != EXPECTED["vae_sha"]:
        raise ValueError("legacy VAE sha mismatch")
    if identity_obj.get("vae", {}).get("release_variant") != args.vae_release:
        raise ValueError("VAE release variant mismatch")
    runtime_digest = identity_obj.get("runtime_source", {}).get("digest")
    worker = (identity_obj.get("worker_runtime") or {}).get("runtime") or {}
    env = identity_obj.get("execution_environment", {})
    if args.arm == "A":
        if env.get("SGLANG_YUE2_INT8") not in ("0", None):
            raise ValueError("arm A is not BF16")
        quantization = "none"
        quant_detail = {"format": "bf16", "int8_delta_loaded": False}
    else:
        if delta_files.get("ar_int8.safetensors", {}).get("sha256") != EXPECTED["delta_sha"]:
            raise ValueError("INT8 delta sha mismatch")
        if env.get("SGLANG_YUE2_INT8") != "1" or env.get("SGLANG_YUE2_INT8_FUSED_QUANT") != "1":
            raise ValueError("arm B is not INT8 fused")
        dispatch = worker.get("quant_dispatch") or {}
        if dispatch.get("fused") is not True:
            raise ValueError("arm B fused dispatch is not active")
        if (worker.get("patch_info") or {}).get("patched_modules") != 165:
            raise ValueError("arm B module count mismatch")
        quantization = "int8_h128"
        quant_detail = {
            "format": "int8_h128", "int8_delta_loaded": True,
            "delta_sha256": EXPECTED["delta_sha"],
            "patched_modules": 165, "weight_scale_tensors": 165,
            "activation_quantization": "fused_hip_h128",
            "dispatch": {k: dispatch.get(k) for k in
                         ("mode", "fused", "symbol", "extension_name", "extension_version")},
            "keep_bf16": ["*.v", "17.down", "9.down", "16.down"],
            "lm_head": "bf16", "prefill": "bf16", "nar": "bf16", "vae": "fp32",
        }

    weights = {
        "mot": {
            "files": {"model.safetensors": {
                "sha256": EXPECTED["base_sha"],
                "bytes": base_files["model.safetensors"]["bytes"]}},
            "config_sha256": EXPECTED["base_config_sha"],
        },
        "vae": {
            "files": {"model.safetensors": {
                "sha256": EXPECTED["vae_sha"],
                "bytes": vae_files["model.safetensors"]["bytes"]}},
            "config_sha256": EXPECTED["vae_config_sha"],
        },
    }
    if args.arm == "B":
        weights["int8_delta"] = {
            "files": {"ar_int8.safetensors": {
                "sha256": EXPECTED["delta_sha"],
                "bytes": delta_files["ar_int8.safetensors"]["bytes"]}},
        }
    server_identity_digest = identity([stable_identity(identity_obj)])
    config = {
        "generation": GENERATION, "overrides": {},
        "cot": "full", "cfg_scale": 1.0,
        "cfg_negative": "same_instruction_and_exact_abc",
        "backend": "torch-eager",
        "quantization": quantization,
        "model_dtype": "bfloat16", "vae_dtype": "float32",
        "vae_decode": "halo_crop", "vae_core_frames": 1024, "vae_halo_frames": 16,
        "device": "rocm:0", "memory_budget_gib": None, "offload_ar": False,
        "runtime_sha256": runtime_digest,
        "decoder_release": args.vae_release,
        "quantization_detail": quant_detail,
        "vae_implementation": {
            "release_variant": args.vae_release,
            "vae_sha256": EXPECTED["vae_sha"],
            "miopen_find_mode": env.get("MIOPEN_FIND_MODE"),
            "cudnn_benchmark": env.get("SGLANG_USE_ROCM_CUDNN_BENCHMARK"),
            "dtype": "float32",
        },
        "server_identity_digest": server_identity_digest,
        "execution_environment": sanitize_env(env),
        "protocol_version": "yue2-qualification-v1.1-wsb",
        "campaign_id": args.campaign_id,
        "runtime_fingerprint": args.runtime_fingerprint,
        "adapter_required": args.arm == "B",
        "adapter_scope": ("INT8 config is preserved; official evaluator schema only "
                          "recognizes quantization=none and will consume an explicit "
                          "derived evaluation adapter for INT8 without altering these originals"
                          if args.arm == "B" else None),
    }
    write_json(cand / "config.json", config)
    canonical_fp = canonical_config_fingerprint(config, weights)
    request_identity = identity({"request": request, "config": config, "weights": weights})

    abc_stop = stop_info(timing.get("abc") or {}, 4096)
    sem_stop = stop_info(timing.get("semantic") or {}, 9000)
    truncated = {"abc": abc_stop["truncated"], "semantic": sem_stop["truncated"]}
    sem = np.load(cand / "semantic.npy", allow_pickle=False)
    lat = np.load(cand / "latent.npy", allow_pickle=False)
    pre = np.load(cand / "prefix.npy", allow_pickle=False)
    abc = np.load(cand / "abc_tokens.npy", allow_pickle=False)
    if sem.ndim != 1 or sem.dtype != np.int32:
        raise ValueError("bad semantic.npy")
    if lat.shape != (len(sem), 64) or not np.isfinite(lat).all():
        raise ValueError(f"bad latent.npy {lat.shape} for {len(sem)}")
    if pre.ndim != 1 or abc.ndim != 1:
        raise ValueError("bad token arrays")
    if len(abc) != abc_stop["content_tokens"] and len(abc) != abc_stop["output_tokens"]:
        raise ValueError(f"ABC token count {len(abc)} vs timing "
                         f"{abc_stop['output_tokens']}/{abc_stop['content_tokens']}")
    if len(sem) != sem_stop["content_tokens"] and len(sem) != sem_stop["output_tokens"]:
        raise ValueError(f"semantic token count {len(sem)} vs timing "
                         f"{sem_stop['output_tokens']}/{sem_stop['content_tokens']}")

    mono_clamped = clamped.mean(axis=1)
    audio_rms = float(np.sqrt(np.mean(mono_clamped * mono_clamped)))
    audio_peak = float(np.max(np.abs(clamped)))
    audio_silence = float(np.mean(np.abs(mono_clamped) < 1e-4))
    audio_clip = float(np.mean(np.abs(clamped) >= 0.999))
    result = {
        "status": "complete",
        "identity": request_identity,
        "truncated": truncated,
        "sample_rate": sr,
        "audio_seconds": len(float_audio) / sr,
        "weights": weights,
        "timing": timing,
        "artifacts": collect_hashes(cand, exclude=("result.json", "audio.wav")),
        "stop": {"abc": abc_stop, "semantic": sem_stop},
        "audio": {
            "source_wav_subtype": WAV_SUBTYPE,
            "source_wav_sha256": wav_sha,
            "source_wav_bytes": wav_bytes,
            "float32_samples_sha256": float_samples_sha,
            "flac_sha256": flac_sha,
            "flac_bytes": flac_path.stat().st_size,
            "pcm24_int32_samples_sha256": pcm24_samples_sha,
            "pcm24_subtype": finfo.subtype,
            "sample_rate": sr, "channels": 2, "frames": len(float_audio),
            "peak_clamped": audio_peak,
            "rms_clamped": round(audio_rms, 8),
            "silence_fraction_clamped": round(audio_silence, 10),
            "clip_fraction_clamped": round(audio_clip, 10),
            "clip_fraction_pre_clamp": float(np.mean(np.abs(float_audio) >= 1.0)),
            "clamp_changed_samples": int(np.sum(clamped != float_audio)),
        },
        "vae": {
            "decode_seconds": response.get("yue2_vae_decode_seconds"),
            "write_wav_seconds": response.get("yue2_vae_write_seconds"),
            "stage_seconds": stage.get("yue2_vae_seconds"),
            "release_variant": args.vae_release,
        },
        "server_identity_digest": server_identity_digest,
        "canonical_config_fingerprint": canonical_fp,
        "campaign_id": args.campaign_id,
        "runtime_fingerprint": args.runtime_fingerprint,
        "quantization": quantization,
        "adapter_required": args.arm == "B",
    }
    if args.arm == "B":
        # Deterministic hash of the published delta quant_config captured in identity.
        qc = identity_obj.get("int8_delta", {}).get("quant_config")
        result["weights"]["int8_delta"]["quant_config_canonical_sha256"] = identity(qc)
        result["weights"]["int8_delta"].pop("quant_config_sha256", None)
    write_json(cand / "result.json", result)
    if not args.keep_wav:
        wav.unlink()
    # Verify with official artifact_storage module from the frozen evaluator.
    sys.path.insert(0, os.environ.get("WSB_EVAL_ROOT", "evaluator/wsb_eval_rocm"))
    from artifact_storage import verify_result
    verify_result(cand)
    try:
        dfd = os.open(str(cand), os.O_RDONLY)
        os.fsync(dfd)
        os.close(dfd)
    except OSError:
        pass
    print(json.dumps({"status": "complete", "identity": request_identity,
                      "audio_seconds": result["audio_seconds"],
                      "truncated": truncated, "quantization": quantization,
                      "flac_sha256": flac_sha}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
