#!/usr/bin/env python3
"""F03 v1.5: single-process legacy-VAE decode worker (one scheme, one start).

Derived from the v1.4 scripts/vae_bench_worker.py (read-only reference): same model
load path (sglang YuE2VAE YuE2VAEConfig + safetensors strict load, FP32, eval), same
decode_tiled_gpu core=1024 halo=16 tiled algorithm, same PCM24 FLAC write.
Adds: per-rep FLAC/PCM24 read-back hashes, per-rep audio stats, per-latent memory,
cold first-call vs steady-state timing separation, and a full latent manifest.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import threading
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

SAMPLE_RATE = 48000


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tensor_sha(t: torch.Tensor) -> str:
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


class Vram:
    """Sample the WSL sysfs VRAM counter (mem_info_vram_used) in a thread."""

    def __init__(self):
        self.path = None
        try:
            p = torch.cuda.get_device_properties(0)
            want = f"{getattr(p, 'pci_domain_id', 0):04x}:{p.pci_bus_id:02x}:"
            for card in sorted(Path("/sys/class/drm").glob("card*/device")):
                if os.path.basename(os.path.realpath(card)).lower().startswith(want):
                    f = card / "mem_info_vram_used"
                    if f.is_file():
                        self.path = f
                        break
        except Exception:
            self.path = None
        self.peak = 0
        self._stop = threading.Event()
        self._th = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.is_set():
            if self.path is not None:
                try:
                    self.peak = max(self.peak, int(self.path.read_text()))
                except (OSError, ValueError):
                    pass
            self._stop.wait(0.02)

    def start(self):
        self.peak = 0
        self._stop.clear()
        self._th = threading.Thread(target=self._run, daemon=True)
        self._th.start()

    def stop(self) -> int:
        self._stop.set()
        self._th.join(timeout=2)
        return self.peak


class MemInfoSampler:
    """Sample torch.cuda.mem_get_info() to get device-level peak used VRAM.

    The v1.4 sysfs mem_info_vram_used path is not present in this WSL2 boot
    (only the vgem DRM card exists), so peak VRAM is measured via HIP
    hipMemGetInfo through torch.cuda.mem_get_info plus the torch allocator peaks.
    """

    def __init__(self, interval=0.02):
        self.interval = interval
        self.peak = 0
        self.total = 0
        self.min_free = None
        self._stop = threading.Event()
        self._th = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.is_set():
            try:
                free, total = torch.cuda.mem_get_info()
                self.total = int(total)
                self.peak = max(self.peak, int(total - free))
                self.min_free = int(free) if self.min_free is None else min(self.min_free, int(free))
            except Exception:
                pass
            self._stop.wait(self.interval)

    def start(self):
        self.peak = 0
        self.min_free = None
        self._stop.clear()
        self._th = threading.Thread(target=self._run, daemon=True)
        self._th.start()

    def stop(self):
        self._stop.set()
        self._th.join(timeout=2)
        return self.peak, self.total, self.min_free


def _to_t64(raw):
    if raw.ndim == 3:
        raw = raw[0]
    if raw.shape[0] == 64 and raw.shape[1] != 64:
        raw = raw.T
    if raw.ndim != 2 or raw.shape[1] != 64:
        raise ValueError(f"latent shape {raw.shape}")
    return raw


def load_latent(entry: dict, device: str) -> torch.Tensor:
    if entry.get("construction"):
        base = _to_t64(np.load(entry["source_path"], allow_pickle=False))
        frames = int(entry["frames"])
        if base.shape[0] >= frames:
            arr = base[:frames]
        else:
            reps = (frames + base.shape[0] - 1) // base.shape[0]
            arr = np.concatenate([base] * reps, axis=0)[:frames]
    else:
        arr = _to_t64(np.load(entry["path"], allow_pickle=False))
    return torch.from_numpy(np.ascontiguousarray(arr.T, dtype=np.float32)).unsqueeze(0).to(device)


def decode_tiles_stacked(vae, latent, core, halo, device):
    """V2 exploratory scheduler: batch equal-length tiles (v1.4 code)."""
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
                     device: str, batch_tiles: bool = False) -> torch.Tensor:
    """v1.4 production tiled decode on GPU: core=1024, halo=16, exact cores."""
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


def audio_stats(out_cpu: torch.Tensor) -> dict:
    """Statistics over the FP32 output [1,2,S] (same conventions as v1.4 worker)."""
    raw = out_cpu[0]
    clamped = raw.clamp(-1, 1)
    return {
        "finite": bool(torch.isfinite(out_cpu).all()),
        "peak": round(float(clamped.abs().max()), 8),
        "rms": round(float(clamped.pow(2).mean().sqrt()), 8),
        "silence_fraction": round(float((clamped.abs() < 1e-4).float().mean()), 10),
        "clip_fraction_clamped": round(float((clamped.abs() >= 1.0).float().mean()), 10),
        "clip_fraction_preclamp": round(float((raw.abs() >= 1.0).float().mean()), 10),
        "clamp_changed_samples": int((raw != clamped).sum()),
    }


def read_flac_pcm24(path: Path):
    """Read a PCM24 FLAC as int32 (24-bit in the high bits), verify packing."""
    info = sf.info(str(path))
    pcm, sr = sf.read(str(path), dtype="int32", always_2d=True)
    if np.any(pcm & 0xFF):
        raise ValueError("FLAC is not packed 24-bit PCM")
    return info, pcm, sr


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
    ap.add_argument("--no-write-audio", action="store_true")
    ap.add_argument("--variant", default="V1")
    ap.add_argument("--start", type=int, default=1)
    args = ap.parse_args()
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    if os.environ.get("SGLANG_USE_ROCM_CUDNN_BENCHMARK") not in ("0", None):
        raise SystemExit("SGLANG_USE_ROCM_CUDNN_BENCHMARK must be 0")
    from sglang.srt.models.yue2.modeling_vae import YuE2VAE, YuE2VAEConfig

    args.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    config = YuE2VAEConfig.from_pretrained(str(args.vae_dir), local_files_only=True)
    vae = YuE2VAE(config)
    from safetensors.torch import load_file
    vae.load_state_dict(load_file(str(args.vae_dir / "model.safetensors")), strict=True)
    vae.to("cuda", dtype=torch.float32).eval()
    torch.cuda.synchronize()
    load_s = time.perf_counter() - t0
    assert config.release_variant == "legacy", config.release_variant
    assert int(config.sample_rate) == SAMPLE_RATE and int(config.audio_channels) == 2
    assert int(config.decode_core_frames) == args.core and int(config.decode_halo_frames) == args.halo
    assert int(config.downsampling_ratio) == 1920 and int(config.latent_dim) == 64
    assert all(p.dtype == torch.float32 for p in vae.parameters())
    required_halo = vae.required_halo(args.core)
    assert required_halo <= args.halo, (required_halo, args.halo)

    entries = [json.loads(x) for x in args.manifest.read_text().splitlines() if x.strip()]
    # sanity: verify each frozen latent file hash if the manifest carries it (path inputs)
    for e in entries:
        if e.get("path") and e.get("sha256"):
            got = sha256_file(Path(e["path"]))
            if got != e["sha256"]:
                raise SystemExit(f"latent sha mismatch {e['id']}: {got} != {e['sha256']}")

    results = []
    for entry in entries:
        latent = load_latent(entry, "cuda")
        torch.cuda.synchronize()
        frames = int(latent.shape[-1])
        expected_frames = int(vae.natural_output_length(frames))
        torch.cuda.reset_peak_memory_stats()
        sampler = Vram()
        sampler.start()
        mem_sampler = MemInfoSampler()
        mem_sampler.start()
        # --- cold first call for this latent (includes compile/find of unseen shapes) ---
        s = time.perf_counter()
        gpu_out = decode_tiled_gpu(vae, latent, args.core, args.halo, "cuda", args.batch_tiles)
        torch.cuda.synchronize()
        cold_gpu = time.perf_counter() - s
        s = time.perf_counter()
        out_cpu = gpu_out.cpu()
        torch.cuda.synchronize()
        cold_d2h = time.perf_counter() - s
        cold_sha = tensor_sha(out_cpu)
        cold_stats = audio_stats(out_cpu)
        del gpu_out
        if int(out_cpu.shape[-1]) != expected_frames:
            raise SystemExit(f"output length {out_cpu.shape[-1]} != expected {expected_frames}")
        if not cold_stats["finite"]:
            raise SystemExit(f"non-finite cold output for {entry['id']}")

        reps = []
        for rep in range(args.reps):
            torch.cuda.synchronize()
            s = time.perf_counter()
            gpu_out = decode_tiled_gpu(vae, latent, args.core, args.halo, "cuda", args.batch_tiles)
            torch.cuda.synchronize()
            gpu_s = time.perf_counter() - s
            s = time.perf_counter()
            out_cpu = gpu_out.cpu()
            torch.cuda.synchronize()
            d2h_s = time.perf_counter() - s
            del gpu_out
            rec = {"rep": rep, "gpu_s": round(gpu_s, 6), "d2h_s": round(d2h_s, 6)}
            rec["fp32_sha256"] = tensor_sha(out_cpu)
            rec.update(audio_stats(out_cpu))
            if not rec["finite"]:
                raise SystemExit(f"non-finite steady output for {entry['id']} rep {rep}")
            if not args.no_write_audio:
                audio = out_cpu[0].clamp(-1, 1).transpose(0, 1).contiguous().numpy()
                flac_p = args.out_dir / f"{entry['id']}.flac"
                s = time.perf_counter()
                sf.write(str(flac_p), audio, SAMPLE_RATE, subtype="PCM_24")
                rec["write_s"] = round(time.perf_counter() - s, 6)
                s = time.perf_counter()
                info, pcm, sr = read_flac_pcm24(flac_p)
                rec["verify_s"] = round(time.perf_counter() - s, 6)
                rec["flac_sha256"] = sha256_file(flac_p)
                rec["flac_bytes"] = flac_p.stat().st_size
                rec["pcm24_sha256"] = hashlib.sha256(
                    np.ascontiguousarray(pcm, dtype="<i4").tobytes()).hexdigest()
                rec["pcm24_max_abs_int32"] = int(np.abs(pcm.astype(np.int64)).max())
                rec["pcm24_low_byte_zero"] = bool(not np.any(pcm & 0xFF))
                rec["flac_sr"] = int(info.samplerate)
                rec["flac_channels"] = int(info.channels)
                rec["flac_subtype"] = str(info.subtype)
                rec["flac_frames"] = int(info.frames)
                rec["flac_format"] = str(info.format)
                if (info.samplerate != SAMPLE_RATE or info.channels != 2
                        or info.subtype != "PCM_24" or info.format != "FLAC"
                        or info.frames != expected_frames):
                    raise SystemExit(f"bad FLAC info for {entry['id']}: {info}")
            reps.append(rec)
        vram_peak = sampler.stop()
        meminfo_peak, meminfo_total, meminfo_min_free = mem_sampler.stop()
        torch_peak_alloc = int(torch.cuda.max_memory_allocated())
        torch_peak_reserved = int(torch.cuda.max_memory_reserved())

        if args.save_outputs:
            np.save(args.out_dir / f"{entry['id']}.npy",
                    out_cpu[0].numpy().astype(np.float32))

        gpu_times = [r["gpu_s"] for r in reps]
        d2h_times = [r["d2h_s"] for r in reps]
        write_times = [r.get("write_s", 0.0) for r in reps]
        rec = {
            "id": entry["id"], "kind": entry.get("kind"), "language": entry.get("language"),
            "bucket": entry.get("bucket"), "frames": frames,
            "audio_seconds": round(expected_frames / SAMPLE_RATE, 6),
            "expected_output_frames": expected_frames,
            "output_frames": int(out_cpu.shape[-1]),
            "output_shape": list(out_cpu.shape),
            "shape_ok": bool(int(out_cpu.shape[-1]) == expected_frames),
            "finite": bool(all(r["finite"] for r in reps) and cold_stats["finite"]),
            "first_call_seconds": round(cold_gpu, 6),
            "first_d2h_seconds": round(cold_d2h, 6),
            "cold_fp32_sha256": cold_sha,
            "cold_stats": cold_stats,
            "cold_equal_to_steady": bool(cold_sha == reps[-1]["fp32_sha256"]),
            "steady_gpu_seconds": gpu_times,
            "steady_d2h_seconds": d2h_times,
            "steady_write_flac_seconds": write_times,
            "gpu_median_s": round(float(np.median(gpu_times)), 6),
            "gpu_min_s": round(float(np.min(gpu_times)), 6),
            "gpu_max_s": round(float(np.max(gpu_times)), 6),
            "d2h_median_s": round(float(np.median(d2h_times)), 6),
            "decode_cpu_median_s": round(float(np.median(np.add(gpu_times, d2h_times))), 6),
            "write_median_s": round(float(np.median(write_times)), 6),
            "peak_vram_sysfs_bytes": int(vram_peak),
            "peak_vram_meminfo_bytes": int(meminfo_peak),
            "vram_total_bytes": int(meminfo_total),
            "vram_min_free_bytes": int(meminfo_min_free or 0),
            "torch_peak_allocated_bytes": torch_peak_alloc,
            "torch_peak_reserved_bytes": torch_peak_reserved,
            "fp32_sha256": reps[-1]["fp32_sha256"],
            "pcm24_sha256": reps[-1].get("pcm24_sha256"),
            "flac_sha256": reps[-1].get("flac_sha256"),
            "flac_bytes": reps[-1].get("flac_bytes"),
            "peak": reps[-1]["peak"], "rms": reps[-1]["rms"],
            "silence_fraction": reps[-1]["silence_fraction"],
            "clip_fraction_clamped": reps[-1]["clip_fraction_clamped"],
            "clip_fraction_preclamp": reps[-1]["clip_fraction_preclamp"],
            "clamp_changed_samples": reps[-1]["clamp_changed_samples"],
            "reps": reps,
        }
        results.append(rec)
        print(json.dumps({k: rec[k] for k in ("id", "frames", "first_call_seconds",
                                              "gpu_median_s", "d2h_median_s", "write_median_s",
                                              "peak_vram_sysfs_bytes", "torch_peak_reserved_bytes",
                                              "fp32_sha256")}), flush=True)
        del out_cpu, latent
        torch.cuda.empty_cache()

    env_keys = ("MIOPEN_FIND_MODE", "MIOPEN_USER_DB_PATH", "MIOPEN_CUSTOM_CACHE_DIR",
                "SGLANG_USE_ROCM_CUDNN_BENCHMARK", "SGLANG_YUE2_VAE_DIR",
                "SGLANG_YUE2_VAE_TILE_BATCH", "MIOPEN_FIND_ENFORCE")
    meta = {
        "schema": "yue2-v15-vae-worker/1",
        "variant": args.variant, "start": args.start,
        "vae_dir": str(args.vae_dir),
        "vae_sha256": sha256_file(args.vae_dir / "model.safetensors"),
        "config_sha256": sha256_file(args.vae_dir / "config.json"),
        "release_variant": config.release_variant,
        "python": platform.python_version(),
        "torch": torch.__version__, "torch_hip": torch.version.hip,
        "device": torch.cuda.get_device_name(0),
        "execution_environment": {k: os.environ.get(k) for k in env_keys},
        "effective_miopen_find_mode": os.environ.get("MIOPEN_FIND_MODE", "__UNSET__"),
        "miopen_find_mode_is_unset": ("MIOPEN_FIND_MODE" not in os.environ),
        "torch_backends_cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "core_frames": args.core, "halo_frames": args.halo,
        "required_halo_frames": int(required_halo),
        "batch_tiles": bool(args.batch_tiles),
        "reps": args.reps, "load_seconds": round(load_s, 4),
        "pid": os.getpid(),
        "cuda_free_total_after_load": [int(x) for x in torch.cuda.mem_get_info()],
        "results": results,
    }
    (args.out_dir / "worker_result.json").write_text(json.dumps(meta, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())