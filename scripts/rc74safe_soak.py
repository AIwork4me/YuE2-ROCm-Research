#!/usr/bin/env python3
"""RC7.4-PERF.3-SAFE SAFE-07 — consecutive-request soak (single process).

Loads the runtime once and runs N short natural songs back-to-back to exercise
consecutive requests, VAE/NAR reuse, and memory stability. Records per-request
wall time, VRAM, finite audio and natural EOS.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

MODEL = os.environ.get("YUE2_MODEL_DIR", "/data/yue2/models/YuE2-3B")
VAE = os.environ.get("YUE2_VAE_DIR", "/data/yue2/models/YuE2-Vae-legacy")
OUT = Path(os.environ.get("RC74SAFE_OUT", "/data/yue2/experiments/out"))

REQUESTS = {
    "en_short": dict(style="acoustic folk, fingerpicked guitar, warm male vocal, 92 bpm",
                     lyrics="[verse]\nMorning light across the wire\nEvery little town is waking\n[chorus]\nHold the road and hold the fire\nThere is music in the making",
                     seed=831001),
    "zh_short": dict(style="city pop, bright electric piano, female vocal, 108 bpm",
                     lyrics="[verse]\n雨落在旧街的灯下\n我们唱着没有名字的歌\n[chorus]\n把夜色留在身后\n等清晨慢慢靠近",
                     seed=832001),
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--requests", default="en_short,zh_short,en_short")
    ap.add_argument("--out", default=str(OUT / "B4_SAFE_SOAK.json"))
    ap.add_argument("--abc-max", type=int, default=2048)
    ap.add_argument("--semantic-max", type=int, default=4000)
    args = ap.parse_args()

    os.environ.update({
        "SGLANG_YUE2_JIT_GEMV": "1", "SGLANG_YUE2_JIT_GEMV_ROWS1": "1",
        "SGLANG_YUE2_FUSED_GEMV": "1", "SGLANG_YUE2_STEP_GRAPH": "0",
        "SGLANG_YUE2_FAST_SAMPLER": "0", "SGLANG_YUE2_FAST_NAR": "0",
        "SGLANG_YUE2_FA3": "0", "SGLANG_YUE2_SESSION": "1",
        "SGLANG_YUE2_GRAPH_POOL": "0", "SGLANG_YUE2_FUSED_DECODE": "0",
        "TORCH_EXTENSIONS_DIR": "/data/yue2/jit-cache", "CPATH": "/opt/rocm/include",
        "MIOPEN_FIND_MODE": "2"})
    from sglang.srt.model_loader.yue2_loader import Yue2Runtime
    from sglang.srt.models.yue2.generation import generate_codec_tokens
    from sglang.srt.models.yue2.nar import synthesize
    from sglang.srt.models.yue2.protocol import SongRequest, CONTEXT
    from sglang.srt.models.yue2 import gemv_amdgpu

    rt = Yue2Runtime.from_paths(MODEL, VAE, torch.device("cuda:0"))
    model = rt.model.eval()
    torch.set_grad_enabled(False)
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    rows = []
    for index, rid in enumerate(args.requests.split(",")):
        spec = dict(REQUESTS[rid])
        spec["seed"] = spec["seed"] + index
        req = SongRequest(id=f"soak_{index}_{rid}", cot="full", **spec)
        t0 = time.perf_counter()
        result = generate_codec_tokens(rt, req, abc_max_tokens=args.abc_max,
                                       semantic_max_tokens=args.semantic_max,
                                       use_cuda_graph=True)
        latents = synthesize(model, prefix=result.prefix, codec=result.codec_ids,
                             seed=req.seed, steps=32, context=CONTEXT, attention="sdpa")
        audio = rt.vae.decode_tiled(
            latents.to(device=next(rt.vae.parameters()).device, dtype=torch.float32)
            .unsqueeze(0).transpose(1, 2), core_frames=1024, halo_frames=16,
            output_device="cpu")
        wall = time.perf_counter() - t0
        arr = audio.squeeze(0).cpu().numpy()
        duration = arr.shape[-1] / 48000
        rows.append({
            "index": index, "request": rid, "seed": req.seed,
            "wall_s": round(wall, 2), "audio_s": round(duration, 2),
            "abc_count": len(result.abc_ids), "semantic_count": len(result.codec_ids),
            "abc_eos": len(result.abc_ids) < args.abc_max,
            "semantic_eos": len(result.codec_ids) < args.semantic_max,
            "finite": bool(np.isfinite(arr).all()),
            "vram_allocated_mb": round(torch.cuda.memory_allocated() / 2**20, 1),
            "vram_reserved_mb": round(torch.cuda.memory_reserved() / 2**20, 1),
            "gemv_dispatch": gemv_amdgpu.dispatch_stats(),
        })
        print(json.dumps(rows[-1]), flush=True)
    peak = torch.cuda.max_memory_allocated()
    payload = {
        "schema": "rc74safe-soak/1",
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__, "hip": torch.version.hip,
        "profile": {"rows1": True, "fused": True, "step_graph": False},
        "requests": rows,
        "total_requests": len(rows),
        "complete_songs": sum(1 for r in rows if r["finite"]),
        "failed": sum(1 for r in rows if not r["finite"]),
        "all_natural_eos": all(r["abc_eos"] and r["semantic_eos"] for r in rows),
        "vram_baseline_mb": round(baseline / 2**20, 1),
        "vram_peak_allocated_mb": round(peak / 2**20, 1),
        "vram_growth_mb": round((rows[-1]["vram_allocated_mb"] - rows[0]["vram_allocated_mb"]), 1),
        "note": "consecutive in-process requests; server cancellation/timeout NOT_RUN",
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload, indent=1) + "\n")
    print(json.dumps({k: payload[k] for k in
                      ("total_requests", "complete_songs", "all_natural_eos",
                       "vram_peak_allocated_mb", "vram_growth_mb")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
