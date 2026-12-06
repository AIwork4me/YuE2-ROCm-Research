#!/usr/bin/env python3
"""RC7.4-PERF.3-SAFE SAFE-05/06: one natural song on a named arm.

Pipeline (mirrors the sglang YuE2 reference stages):
  AR (ABC + semantic, GraphAR session) -> full-context NAR ODE(32) -> VAE 48 kHz.

Arms: S0 rows4/unfused, S1 rows1, S2 fused only, S3 rows1+fused.
Writes a receipt with token ids, hashes, stage timings and PCM hashes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

MODEL = os.environ.get("YUE2_MODEL_DIR", "/data/yue2/models/YuE2-3B")
VAE = os.environ.get("YUE2_VAE_DIR", "/data/yue2/models/YuE2-Vae-legacy")
SAMPLE_RATE = 48000

REQUESTS = {
    "en_short": dict(
        style="acoustic folk, fingerpicked guitar, warm male vocal, 92 bpm",
        lyrics="[verse]\nMorning light across the wire\nEvery little town is waking\n[chorus]\nHold the road and hold the fire\nThere is music in the making",
        seed=831001),
    "zh_short": dict(
        style="city pop, bright electric piano, female vocal, 108 bpm",
        lyrics="[verse]\n雨落在旧街的灯下\n我们唱着没有名字的歌\n[chorus]\n把夜色留在身后\n等清晨慢慢靠近",
        seed=832001),
    "en_long": dict(
        style="progressive rock, dynamic drums, layered guitars, 118 bpm",
        lyrics="[verse]\nThe city hums beneath the floor\nA thousand doors are closing slow\nWe carry sparks from shore to shore\nAnd let the long horizon glow\n[prechorus]\nIf every road becomes a river\nIf every silence finds a voice\n[chorus]\nWe are the fire that keeps on burning\nWe are the turning of the tide\nWe are the lesson left unlearned\nAnd still we sing into the night\n[bridge]\nCall the names of all the dreamers\nLight the lamps along the line\n[chorus]\nWe are the fire that keeps on burning\nWe are the turning of the tide",
        seed=833001),
    "zh_long": dict(
        style="国风流行, 古筝与弦乐, 女声, 96 bpm",
        lyrics="[verse]\n长街灯火落在旧檐\n一纸书信写到夜深\n风把往事吹成涟漪\n我们在歌声里相逢\n[prechorus]\n若山河有回声\n若岁月肯停留\n[chorus]\n就让这一曲越过千山\n把思念唱给远方\n就让这一夜停在心上\n等天明再说离殇\n[bridge]\n听雨落 听风起\n听人间 千万里\n[chorus]\n就让这一曲越过千山\n把思念唱给远方",
        seed=834001),
}


def arm_env(arm: str) -> tuple[str, str]:
    return {"S0": ("0", "0"), "S1": ("1", "0"),
            "S2": ("0", "1"), "S3": ("1", "1")}[arm]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["S0", "S1", "S2", "S3"])
    ap.add_argument("--request", required=True, choices=sorted(REQUESTS))
    ap.add_argument("--out", required=True)
    ap.add_argument("--abc-max", type=int, default=2048)
    ap.add_argument("--semantic-max", type=int, default=6000)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    rows1, fused = arm_env(args.arm)
    os.environ["SGLANG_YUE2_JIT_GEMV"] = "1"
    os.environ["SGLANG_YUE2_JIT_GEMV_ROWS1"] = rows1
    os.environ["SGLANG_YUE2_FUSED_GEMV"] = fused
    os.environ["SGLANG_YUE2_STEP_GRAPH"] = "0"
    os.environ["SGLANG_YUE2_FAST_SAMPLER"] = "0"
    os.environ["SGLANG_YUE2_FAST_NAR"] = "0"
    os.environ["SGLANG_YUE2_FA3"] = "0"
    os.environ["SGLANG_YUE2_SESSION"] = "1"
    os.environ["SGLANG_YUE2_GRAPH_POOL"] = "0"
    os.environ["SGLANG_YUE2_FUSED_DECODE"] = "0"
    os.environ.setdefault("TORCH_EXTENSIONS_DIR", "/data/yue2/jit-cache")
    os.environ.setdefault("CPATH", "/opt/rocm/include")
    os.environ.setdefault("MIOPEN_FIND_MODE", "2")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    from sglang.srt.model_loader.yue2_loader import Yue2Runtime
    from sglang.srt.models.yue2 import gemv_amdgpu
    from sglang.srt.models.yue2.cuda_graph import proj_dispatch_stats
    from sglang.srt.models.yue2.generation import generate_codec_tokens
    from sglang.srt.models.yue2.nar import synthesize
    from sglang.srt.models.yue2.protocol import SongRequest, CODEC_OFFSET, CONTEXT

    t_load = time.perf_counter()
    rt = Yue2Runtime.from_paths(MODEL, VAE, torch.device("cuda:0"))
    model = rt.model.eval()
    torch.set_grad_enabled(False)
    load_s = time.perf_counter() - t_load

    spec = dict(REQUESTS[args.request])
    if args.smoke:
        abc_max = semantic_max = 64
    else:
        abc_max, semantic_max = args.abc_max, args.semantic_max
    req = SongRequest(id=f"rc74safe_{args.request}", cot="full", **spec)

    gemv_amdgpu.reset_dispatch_stats()
    t0 = time.perf_counter()
    result = generate_codec_tokens(rt, req, abc_max_tokens=abc_max,
                                   semantic_max_tokens=semantic_max,
                                   use_cuda_graph=True)
    ar_s = time.perf_counter() - t0
    timing = result.timing
    # _decode_loop reports EOS implicitly: it stops before max_tokens iff the
    # natural end token was sampled (it is included in output_tokens, not in
    # the returned history). The timing dict has no "eos" key.
    abc_eos = len(result.abc_ids) < abc_max
    sem_eos = len(result.codec_ids) < semantic_max
    abc_trunc = not abc_eos
    sem_trunc = not sem_eos

    t_nar = time.perf_counter()
    latents = synthesize(
        model, prefix=result.prefix, codec=result.codec_ids, seed=req.seed,
        steps=32, context=CONTEXT, attention="sdpa", offload_ar=False)
    nar_s = time.perf_counter() - t_nar

    t_vae = time.perf_counter()
    audio = rt.vae.decode_tiled(
        latents.to(device=next(rt.vae.parameters()).device, dtype=torch.float32)
        .unsqueeze(0).transpose(1, 2),
        core_frames=1024, halo_frames=16, output_device="cpu")
    vae_s = time.perf_counter() - t_vae
    total_s = time.perf_counter() - t0

    audio_np = audio.squeeze(0).cpu().numpy().transpose(1, 0)  # [samples, channels]
    wav_path = out / "song.wav"
    sf.write(wav_path, audio_np, SAMPLE_RATE, subtype="PCM_16")
    pcm16 = np.clip(audio_np, -1.0, 1.0)
    pcm16 = (pcm16 * 32767.0).astype("<i2")
    pcm_sha = sha256_bytes(pcm16.tobytes())
    f32_sha = sha256_bytes(audio_np.astype("<f4").tobytes())
    file_sha = sha256_bytes(wav_path.read_bytes())
    duration = audio_np.shape[0] / SAMPLE_RATE

    abc_ids = list(result.abc_ids)
    codec_ids = list(result.codec_ids)
    semantic_abs = [int(t) for t in codec_ids]
    receipt = {
        "schema": "rc74safe-natural-song/1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "arm": args.arm,
        "arm_config": {"rows1": rows1 == "1", "fused": fused == "1",
                       "step_graph": False, "fast_sampler": False, "fast_nar": False},
        "request_id": args.request,
        "request": {"style": spec["style"], "seed": spec["seed"], "cot": "full",
                    "lyrics_sha256": sha256_bytes(spec["lyrics"].encode())},
        "device": torch.cuda.get_device_name(0),
        "gcn_arch": torch.cuda.get_device_properties(0).gcnArchName,
        "torch": torch.__version__, "hip": torch.version.hip,
        "model_sha256": sha256_bytes(Path(MODEL, "model.safetensors").read_bytes()),
        "vae_sha256": sha256_bytes(Path(VAE, "model.safetensors").read_bytes()),
        "hparams": {"abc_max_tokens": abc_max, "semantic_max_tokens": semantic_max,
                    "ode_steps": 32, "vae_core_frames": 1024, "vae_halo_frames": 16,
                    "context": CONTEXT, "sample_rate": SAMPLE_RATE},
        "tokens": {
            "prefix_len": len(result.prefix),
            "abc_ids": abc_ids,
            "abc_count": len(abc_ids),
            "semantic_ids": semantic_abs,
            "semantic_abs_ids": [t + CODEC_OFFSET for t in semantic_abs],
            "semantic_count": len(semantic_abs),
            "abc_sha256": sha256_bytes(np.array(abc_ids, dtype="<i4").tobytes()),
            "semantic_sha256": sha256_bytes(np.array(semantic_abs, dtype="<i4").tobytes()),
            "abc_eos": abc_eos,
            "semantic_eos": sem_eos,
            "abc_output_tokens": int(timing["abc"].get("output_tokens", len(abc_ids))),
            "semantic_output_tokens": int(timing["semantic"].get("output_tokens", len(semantic_abs))),
            "abc_truncated": abc_trunc,
            "semantic_truncated": sem_trunc,
        },
        "timing": {
            "model_load_s": round(load_s, 3),
            "abc_s": timing["abc"].get("seconds"),
            "semantic_s": timing["semantic"].get("seconds"),
            "ar_s": round(ar_s, 3),
            "nar_s": round(nar_s, 3),
            "vae_s": round(vae_s, 3),
            "total_generation_s": round(total_s, 3),
            "abc_ms_per_token": round(timing["abc"]["seconds"] / max(1, len(abc_ids)) * 1000, 3),
            "semantic_ms_per_token": round(timing["semantic"]["seconds"] / max(1, len(semantic_abs)) * 1000, 3),
            "ar_ms_per_token": round(ar_s / max(1, len(abc_ids) + len(semantic_abs)) * 1000, 3),
            "ar_nar_rtf": round((ar_s + nar_s) / max(duration, 1e-9), 6),
            "full_e2e_rtf": round(total_s / max(duration, 1e-9), 6),
            "nar_ode32_executed": True,
        },
        "audio": {
            "sample_rate": SAMPLE_RATE,
            "channels": int(audio_np.shape[1]),
            "duration_s": round(duration, 3),
            "samples": int(audio_np.shape[0]),
            "wav_sha256": file_sha,
            "pcm16_sha256": pcm_sha,
            "pcmf32_sha256": f32_sha,
            "finite": bool(np.isfinite(audio_np).all()),
            "peak": float(np.abs(audio_np).max()),
            "rms": float(np.sqrt((audio_np.astype("float64") ** 2).mean())),
        },
        "dispatch": {"gemv": gemv_amdgpu.dispatch_stats(),
                     "fused_projections": proj_dispatch_stats()},
    }
    (out / "receipt.json").write_text(json.dumps(receipt, indent=1) + "\n")
    print(json.dumps({k: receipt[k] for k in ("arm", "request_id", "tokens", "timing", "audio")},
                     indent=1), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
