#!/usr/bin/env python3
"""Orchestrate VAE candidate qualification in separate processes and compare."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

Q = Path(__file__).resolve().parents[1]


def cmp_audio(ref: np.ndarray, cand: np.ndarray) -> dict:
    if ref.shape != cand.shape:
        return {"shape_match": False, "ref_shape": list(ref.shape),
                "cand_shape": list(cand.shape)}
    diff = cand.astype(np.float64) - ref.astype(np.float64)
    ref64 = ref.astype(np.float64)
    nrmse = float(np.sqrt(np.mean(diff ** 2)) /
                  max(np.sqrt(np.mean(ref64 ** 2)), 1e-300))
    denom = float(np.sqrt(np.mean(ref64 ** 2)))
    snr = float(20 * np.log10(max(denom, 1e-300) / max(float(np.sqrt(np.mean(diff ** 2))), 1e-300)))
    out = {
        "shape_match": True,
        "max_abs_error": float(np.max(np.abs(diff))),
        "mean_abs_error": float(np.mean(np.abs(diff))),
        "nrmse": nrmse,
        "snr_db": snr,
        "bit_equal": bool(np.array_equal(ref, cand)),
        "ref_peak": float(np.max(np.abs(ref))),
        "cand_peak": float(np.max(np.abs(cand))),
        "ref_rms": float(np.sqrt(np.mean(ref64 ** 2))),
        "cand_rms": float(np.sqrt(np.mean(cand.astype(np.float64) ** 2))),
        "ref_silence": float(np.mean(np.abs(ref) < 1e-4)),
        "cand_silence": float(np.mean(np.abs(cand) < 1e-4)),
        "ref_clip": float(np.mean(np.abs(ref) >= 0.999)),
        "cand_clip": float(np.mean(np.abs(cand) >= 0.999)),
        "pcm24_bit_equal": False,
    }
    # Multi-resolution STFT distance on mono mix (size-limited for long audio)
    try:
        from scipy.signal import stft
        mono_r = ref.astype(np.float64).mean(axis=0)
        mono_c = cand.astype(np.float64).mean(axis=0)
        stft_res = {}
        for nfft in (256, 1024, 4096):
            hop = nfft // 4
            _, _, zr = stft(mono_r, fs=48000, nperseg=nfft, noverlap=nfft - hop)
            _, _, zc = stft(mono_c, fs=48000, nperseg=nfft, noverlap=nfft - hop)
            log_r = np.log1p(np.abs(zr))
            log_c = np.log1p(np.abs(zc))
            stft_res[f"nfft_{nfft}"] = {
                "log_mag_nrmse": float(np.sqrt(np.mean((log_r - log_c) ** 2)) /
                                       max(np.sqrt(np.mean(log_r ** 2)), 1e-300)),
                "log_mag_max_abs": float(np.max(np.abs(log_r - log_c))),
            }
        out["multires_stft"] = stft_res
    except Exception as exc:
        out["multires_stft_error"] = f"{type(exc).__name__}: {exc}"
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True, help="local VAE qualification output root")
    ap.add_argument("--latent-manifest", type=Path, required=True)
    ap.add_argument("--default-vae", type=Path, required=True)
    ap.add_argument("--legacy-vae", type=Path, required=True)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--starts", type=int, default=2)
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--candidates", default="V0,V1,V2")
    args = ap.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    configs = {
        "V0": {"env": {"MIOPEN_FIND_MODE": "__UNSET__"}, "batch_tiles": False},
        "V1": {"env": {"MIOPEN_FIND_MODE": "FAST"}, "batch_tiles": False},
        "V2": {"env": {"MIOPEN_FIND_MODE": "FAST"}, "batch_tiles": True},
    }
    worker = Q / "scripts" / "vae_bench_worker.py"
    summary = {"schema": "yue2-qual-vae-qualification/1", "runs": []}
    wanted = {x.strip() for x in args.candidates.split(",") if x.strip()}
    for vae_label, vae_dir in (("legacy", args.legacy_vae), ("default", args.default_vae)):
        for cand, cfg in configs.items():
            if cand not in wanted:
                continue
            for start in range(1, args.starts + 1):
                out_dir = args.root / vae_label / cand / f"start{start}"
                out_dir.mkdir(parents=True, exist_ok=True)
                env = os.environ.copy()
                for k, v in cfg["env"].items():
                    if v == "__UNSET__":
                        env.pop(k, None)
                    else:
                        env[k] = v
                env["SGLANG_USE_ROCM_CUDNN_BENCHMARK"] = "0"
                env["SGLANG_YUE2_VAE_DIR"] = str(vae_dir)
                cmd = [args.python, str(worker), "--vae-dir", str(vae_dir),
                       "--manifest", str(args.latent_manifest), "--out-dir", str(out_dir),
                       "--reps", str(args.reps), "--save-outputs", "--write-audio"]
                if cfg["batch_tiles"]:
                    cmd.append("--batch-tiles")
                print("RUN", vae_label, cand, f"start{start}", flush=True)
                subprocess.run(cmd, env=env, check=True,
                               stdout=(out_dir / "worker.log").open("w"))
                res = json.loads((out_dir / "worker_result.json").read_text())
                summary["runs"].append({
                    "vae": vae_label, "candidate": cand, "start": start,
                    "worker_result": str(out_dir / "worker_result.json"),
                    "vae_sha256": res["vae_sha256"],
                    "environment": res["execution_environment"],
                    "results": res["results"],
                })
    # parity comparisons against V0 start1
    entries = [json.loads(x) for x in args.latent_manifest.read_text().splitlines() if x.strip()]
    parity = []
    for vae_label in ("legacy", "default"):
        v0_dir = args.root / vae_label / "V0" / "start1"
        for cand in ("V0", "V1", "V2"):
            for start in (1, 2):
                if start > args.starts:
                    continue
                d = args.root / vae_label / cand / f"start{start}"
                for ent in entries:
                    lid = ent["id"]
                    ref_p = v0_dir / f"{lid}.npy"
                    cand_p = d / f"{lid}.npy"
                    if not ref_p.is_file() or not cand_p.is_file():
                        continue
                    ref = np.load(ref_p)
                    cnd = np.load(cand_p)
                    m = cmp_audio(ref, cnd)
                    # PCM24 hashes from written FLACs
                    rall = list(v0_dir.glob(f"{lid}.flac"))
                    call = list(d.glob(f"{lid}.flac"))
                    if rall and call:
                        rinfo = sf.read(str(rall[0]), dtype="int32", always_2d=True)[0]
                        cinfo = sf.read(str(call[0]), dtype="int32", always_2d=True)[0]
                        m["pcm24_bit_equal"] = bool(np.array_equal(rinfo, cinfo))
                        m["ref_flac_sha256"] = hashlib.sha256(rall[0].read_bytes()).hexdigest()
                        m["cand_flac_sha256"] = hashlib.sha256(call[0].read_bytes()).hexdigest()
                    parity.append({"vae": vae_label, "candidate": cand, "start": start,
                                   "latent_id": lid, "metrics": m})
    summary["parity"] = parity
    (args.root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("VAE QUALIFICATION COMPLETE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
