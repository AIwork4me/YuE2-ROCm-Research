#!/usr/bin/env python3
"""Single-process VAE decode timing/parity worker (one candidate config)."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import threading
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tensor_sha(t: torch.Tensor) -> str:
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


class Vram:
    def __init__(self):
        paths = sorted(Path("/sys/class/drm").glob("card*/device/mem_info_vram_used"))
        self.path = paths[0] if paths else None
        self.peak = 0
        self._stop = threading.Event()
        self._th = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.is_set():
            if self.path:
                try:
                    self.peak = max(self.peak, int(self.path.read_text()))
                except (OSError, ValueError):
                    pass
            self._stop.wait(0.02)

    def start(self):
        self.peak = 0
        self._stop.clear()
        self._th.start()

    def stop(self) -> int:
        self._stop.set()
        self._th.join(timeout=2)
        return self.peak


def load_latent(entry: dict, device: str) -> torch.Tensor:
    if entry.get("construction"):
        base = np.load(entry["source_path"], allow_pickle=False)
        if base.shape[1] == 64:
            base = base.T
        frames = int(entry["frames"])
        if base.shape[0] >= frames:
            arr = base[:frames]
        else:
            reps = (frames + base.shape[0] - 1) // base.shape[0]
            arr = np.concatenate([base] * reps, axis=0)[:frames]
    else:
        raw = np.load(entry["path"], allow_pickle=False)
        if raw.ndim == 3:
            raw = raw[0]
        if raw.shape[0] == 64 and raw.shape[1] != 64:
            raw = raw.T
        arr = raw
    if arr.shape[1] != 64:
        raise ValueError(f"latent shape {arr.shape}")
    return torch.from_numpy(np.ascontiguousarray(arr.T, dtype=np.float32)).unsqueeze(0).to(device)


def decode_tiles_stacked(vae, latent: torch.Tensor, core: int, halo: int,
                         device: str) -> torch.Tensor:
    """Decode tiles on GPU; batch equal-shape tile crops to reduce launch gaps."""
    frames = latent.shape[-1]
    ratio = vae.config.downsampling_ratio
    total = vae.natural_output_length(frames)
    out = torch.empty((latent.shape[0], vae.config.audio_channels, total),
                      dtype=torch.float32, device=device)
    tiles = []
    for start in range(0, frames, core):
        end = min(frames, start + core)
        left = max(0, start - halo)
        right = min(frames, end + halo)
        tiles.append((start, end, left, right))
    groups: dict[int, list[tuple[int, int, int, int]]] = {}
    for tile in tiles:
        groups.setdefault(tile[3] - tile[2], []).append(tile)
    for _, group in groups.items():
        stacked = torch.cat([latent[..., left:right] for _, _, left, right in group], dim=0)
        with torch.inference_mode():
            decoded = vae.decode(stacked)
        for row, (start, end, left, right) in enumerate(group):
            out_start, out_end = start * ratio, min(end * ratio, total)
            crop_start = (start - left) * ratio
            crop = decoded[row:row + 1, :, crop_start:crop_start + out_end - out_start]
            out[..., out_start:out_end].copy_(crop)
        del decoded
    return out


def decode_tiled_gpu(vae, latent: torch.Tensor, core: int, halo: int,
                     device: str, batch_tiles: bool) -> torch.Tensor:
    if batch_tiles:
        return decode_tiles_stacked(vae, latent, core, halo, device)
    frames = latent.shape[-1]
    ratio = vae.config.downsampling_ratio
    total = vae.natural_output_length(frames)
    out = torch.empty((latent.shape[0], vae.config.audio_channels, total),
                      dtype=torch.float32, device=device)
    with torch.inference_mode():
        for start in range(0, frames, core):
            end = min(frames, start + core)
            left = max(0, start - halo)
            right = min(frames, end + halo)
            tile = vae.decode(latent[..., left:right])
            out_start, out_end = start * ratio, min(end * ratio, total)
            crop_start = (start - left) * ratio
            out[..., out_start:out_end].copy_(
                tile[..., crop_start:crop_start + out_end - out_start])
            del tile
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vae-dir", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--core", type=int, default=1024)
    ap.add_argument("--halo", type=int, default=16)
    ap.add_argument("--batch-tiles", action="store_true")
    ap.add_argument("--save-outputs", action="store_true")
    ap.add_argument("--write-audio", action="store_true")
    ap.add_argument("--mibenchmark", type=int, default=0)
    args = ap.parse_args()
    torch.backends.cudnn.benchmark = bool(args.mibenchmark)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    from sglang.srt.models.yue2.modeling_vae import YuE2VAE, YuE2VAEConfig

    t0 = time.perf_counter()
    config = YuE2VAEConfig.from_pretrained(str(args.vae_dir), local_files_only=True)
    vae = YuE2VAE(config)
    from safetensors.torch import load_file
    vae.load_state_dict(load_file(str(args.vae_dir / "model.safetensors")), strict=True)
    vae.to("cuda", dtype=torch.float32).eval()
    torch.cuda.synchronize()
    load_s = time.perf_counter() - t0
    entries = [json.loads(x) for x in args.manifest.read_text().splitlines() if x.strip()]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for entry in entries:
        latent = load_latent(entry, "cuda")
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        sampler = Vram()
        sampler.start()
        s = time.perf_counter()
        gpu_out = decode_tiled_gpu(vae, latent, args.core, args.halo, "cuda",
                                   args.batch_tiles)
        torch.cuda.synchronize()
        first_gpu = time.perf_counter() - s
        # steady reps: GPU decode + D2H + official CPU-output tiled path
        gpu_times, d2h_times, cpu_times, write_times = [], [], [], []
        out_cpu = None
        for rep in range(args.reps):
            torch.cuda.synchronize()
            s = time.perf_counter()
            gpu_out = decode_tiled_gpu(vae, latent, args.core, args.halo, "cuda",
                                       args.batch_tiles)
            torch.cuda.synchronize()
            gpu_t = time.perf_counter() - s
            s2 = time.perf_counter()
            out_cpu = gpu_out.cpu()
            torch.cuda.synchronize()
            d2h_t = time.perf_counter() - s2
            s3 = time.perf_counter()
            with torch.inference_mode():
                out_cpu2 = vae.decode_tiled(latent, core_frames=args.core,
                                            halo_frames=args.halo, output_device="cpu")
            torch.cuda.synchronize()
            cpu_t = time.perf_counter() - s3
            if not args.batch_tiles:
                assert torch.equal(out_cpu, out_cpu2), "GPU-path and decode_tiled outputs differ"
            write_t = 0.0
            if args.write_audio:
                audio = out_cpu[0].clamp(-1, 1).transpose(0, 1).contiguous().numpy()
                s4 = time.perf_counter()
                sf.write(args.out_dir / f"{entry['id']}.flac", audio, 48000,
                         subtype="PCM_24")
                write_t = time.perf_counter() - s4
            gpu_times.append(round(gpu_t, 5))
            d2h_times.append(round(d2h_t, 5))
            cpu_times.append(round(cpu_t, 5))
            write_times.append(round(write_t, 5))
        vram_peak = sampler.stop()
        torch_peak_alloc = torch.cuda.max_memory_allocated()
        torch_peak_reserved = torch.cuda.max_memory_reserved()
        if args.save_outputs:
            np.save(args.out_dir / f"{entry['id']}.npy", out_cpu[0].numpy().astype(np.float32))
        audio_clamped = out_cpu[0].clamp(-1, 1)
        rec = {
            "id": entry["id"], "frames": int(latent.shape[-1]),
            "audio_seconds": round(out_cpu.shape[-1] / 48000.0, 6),
            "first_call_seconds": round(first_gpu, 5),
            "steady_gpu_seconds": gpu_times,
            "steady_d2h_seconds": d2h_times,
            "steady_decode_cpu_path_seconds": cpu_times,
            "steady_write_flac_seconds": write_times,
            "gpu_median_s": round(float(np.median(gpu_times)), 5),
            "d2h_median_s": round(float(np.median(d2h_times)), 5),
            "decode_cpu_median_s": round(float(np.median(cpu_times)), 5),
            "write_median_s": round(float(np.median(write_times)), 5),
            "peak_vram_sysfs_bytes": int(vram_peak),
            "torch_peak_allocated_bytes": int(torch_peak_alloc),
            "torch_peak_reserved_bytes": int(torch_peak_reserved),
            "fp32_sha256": tensor_sha(out_cpu),
            "peak": round(float(audio_clamped.abs().max()), 8),
            "rms": round(float(audio_clamped.pow(2).mean().sqrt()), 8),
            "silence_fraction": round(float((audio_clamped.abs() < 1e-4).float().mean()), 10),
            "clip_fraction": round(float((audio_clamped.abs() >= 1.0).float().mean()), 10),
            "finite": bool(torch.isfinite(out_cpu).all()),
            "vae_disk_sha256": entry.get("vae_disk_sha256"),
        }
        results.append(rec)
        print(json.dumps(rec), flush=True)
        del gpu_out, out_cpu, out_cpu2
        torch.cuda.empty_cache()
    meta = {
        "schema": "yue2-qual-vae-worker/1",
        "vae_dir": str(args.vae_dir),
        "vae_sha256": sha256_file(args.vae_dir / "model.safetensors"),
        "config_sha256": sha256_file(args.vae_dir / "config.json"),
        "release_variant": config.release_variant,
        "python": __import__("platform").python_version(),
        "torch": torch.__version__, "torch_hip": torch.version.hip,
        "device": torch.cuda.get_device_name(0),
        "execution_environment": {
            k: os.environ.get(k) for k in
            ("MIOPEN_FIND_MODE", "MIOPEN_USER_DB_PATH", "MIOPEN_CUSTOM_CACHE_DIR",
             "SGLANG_USE_ROCM_CUDNN_BENCHMARK", "SGLANG_YUE2_VAE_DIR",
             "SGLANG_YUE2_VAE_TILE_BATCH")},
        "mibenchmark": bool(args.mibenchmark),
        "torch_backends_cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "core_frames": args.core, "halo_frames": args.halo,
        "batch_tiles": bool(args.batch_tiles),
        "reps": args.reps, "load_seconds": round(load_s, 4),
        "pid": os.getpid(),
        "miopen_cache_files": sorted(str(p) for p in Path.home().joinpath(".cache/miopen").rglob("*")
                                     if p.is_file())[:200],
        "results": results,
    }
    (args.out_dir / "worker_result.json").write_text(json.dumps(meta, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
