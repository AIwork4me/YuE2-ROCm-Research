#!/usr/bin/env python3
"""Benchmark YuE2 VAE decoding under MIOpen find/benchmark configurations."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch
from safetensors.torch import load_file

from sglang.srt.models.yue2.modeling_vae import YuE2VAE, YuE2VAEConfig


def tensor_sha(t: torch.Tensor) -> str:
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vae-dir", default=os.environ.get("SGLANG_YUE2_VAE_DIR", "models/YuE2-Vae"))
    ap.add_argument("--frames", type=int, default=1024)
    ap.add_argument("--benchmark", type=int, default=0)
    ap.add_argument("--iters", type=int, default=2)
    ap.add_argument("--save-output", default="")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    torch.backends.cudnn.benchmark = bool(args.benchmark)
    cfg = YuE2VAEConfig.from_pretrained(args.vae_dir, local_files_only=True)
    vae = YuE2VAE(cfg)
    vae.load_state_dict(load_file(str(Path(args.vae_dir) / "model.safetensors")), strict=True)
    vae.to(device="cuda", dtype=torch.float32).eval()
    torch.manual_seed(0)
    latent = torch.randn(1, 64, args.frames, device="cuda", dtype=torch.float32)
    times = []
    out = None
    for i in range(max(args.iters, 1)):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = vae.decode_tiled(latent, core_frames=1024, halo_frames=16, output_device="cpu")
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        times.append(round(dt, 4))
    if args.save_output:
        torch.save(out, args.save_output)
    rec = {
        "schema": 1,
        "frames": args.frames,
        "audio_seconds": round(out.shape[-1] / 48000.0, 6),
        "cudnn_benchmark": bool(args.benchmark),
        "miopen_find_mode": __import__("os").environ.get("MIOPEN_FIND_MODE", "default"),
        "miopen_user_db": __import__("os").environ.get("MIOPEN_USER_DB_PATH", "default"),
        "iters_seconds": times,
        "first_call_seconds": times[0],
        "steady_seconds": times[-1],
        "output_sha256": tensor_sha(out),
        "output_rms": round(float(out.pow(2).mean().sqrt()), 8),
        "device": torch.cuda.get_device_name(0),
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(rec, indent=2), encoding="utf-8")
    print(json.dumps(rec, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
