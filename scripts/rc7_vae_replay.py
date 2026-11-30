"""RC7 M5 — VAE decode replay lab on the frozen real latent.

Uses the baseline song's real latent (3257x64) from the A0 run. Decodes the
FIRST 1040-frame tile (1024 core + 16 halo, the exact production tile
geometry) repeatedly, measuring wall time per decode, torch allocator
reserved memory, and (optionally) MIOpen solver statistics via env.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--latent", default="/data/yue2/rc7/baseline_song/candidate_0/latent.npy")
    ap.add_argument("--frames", type=int, default=1040, help="tile frames incl halo")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    from sglang.srt.model_loader.yue2_loader import Yue2Runtime
    vae_dir = os.environ.get("YUE2_RC7_VAE_DIR", "/data/yue2/models/YuE2-Vae-legacy")
    device = torch.device("cuda")
    # load only the VAE (skip AR model load for speed)
    from sglang.srt.models.yue2.modeling_vae import YuE2VAE, YuE2VAEConfig
    from safetensors.torch import load_file
    cfg = YuE2VAEConfig.from_pretrained(vae_dir, local_files_only=True)
    vae = YuE2VAE(cfg)
    state = load_file(os.path.join(vae_dir, "model.safetensors"))
    vae.load_state_dict(state, strict=True)
    vae.to(device=device, dtype=torch.float32).eval()
    print(f"[vae] loaded; core={cfg.decode_core_frames} halo={cfg.decode_halo_frames} "
          f"ratio={cfg.downsampling_ratio}")

    latent = torch.from_numpy(np.load(args.latent)).to(device).float()  # [T, 64]
    tile = latent[: args.frames].t().unsqueeze(0)  # [1, 64, T]
    print(f"[replay] tile shape {tuple(tile.shape)} "
          f"({args.frames / cfg.downsampling_ratio:.1f}s audio)")

    rows = []
    with torch.inference_mode():
        for i in range(args.repeats):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = vae.decode(tile)
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            reserved = torch.cuda.memory_reserved() / 2**30
            rows.append(dict(i=i, seconds=round(dt, 3), out_samples=out.shape[-1],
                             reserved_gib=round(reserved, 2)))
            print(f"[decode {i}] {dt:.3f} s, out {tuple(out.shape)}, "
                  f"reserved {reserved:.2f} GiB")
            del out

    if args.out:
        json.dump(rows, open(args.out, "w"), indent=1)
        print(f"[saved] {args.out}")
    warm = min(r["seconds"] for r in rows[1:]) if len(rows) > 1 else rows[0]["seconds"]
    print(f"[summary] cold {rows[0]['seconds']} s, warm min {warm} s, "
          f"rtf_tile={warm / (args.frames / cfg.downsampling_ratio):.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
