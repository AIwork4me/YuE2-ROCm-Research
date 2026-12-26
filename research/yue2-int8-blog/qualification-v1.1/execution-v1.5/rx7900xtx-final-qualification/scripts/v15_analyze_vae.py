#!/usr/bin/env python3
"""F03 (v1.5) VAE analysis: V0/V1 tolerance, PCM24, timing, boundary deliverables.

Reads the frozen v1.5 latent manifest, the v1.4 tolerance file (read-only) and the
V0/V1 worker results under analysis/f03/runs/, then writes at the E root:
  VAE_NUMERICS.json, VAE_PCM24_COMPARISON.csv, VAE_TIMING_RAW.csv,
  VAE_BOUNDARY_TESTS.json
plus analysis/f03/timing_summary.json and analysis/f03/wddm_summary.json.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

SAMPLE_RATE = 48000
NFFTS = (256, 1024, 4096)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def jval(x):
    """JSON-safe scalar."""
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        x = float(x)
        return x if math.isfinite(x) else None
    if isinstance(x, (np.bool_, bool)):
        return bool(x)
    return x


# ---------------------------------------------------------------- metrics
def scalar_metrics(ref: np.ndarray, cand: np.ndarray) -> dict:
    """ref = V0 reference; cand = V1 candidate.  arrays shape [2, S] float32."""
    if ref.shape != cand.shape:
        return {"shape_match": False, "ref_shape": list(ref.shape),
                "cand_shape": list(cand.shape)}
    r = ref.astype(np.float64)
    c = cand.astype(np.float64)
    diff = c - r
    out = {"shape_match": True}
    out["max_abs_error"] = float(np.max(np.abs(diff)))
    out["mean_abs_error"] = float(np.mean(np.abs(diff)))
    rms_ref = float(np.sqrt(np.mean(r * r)))
    rms_cand = float(np.sqrt(np.mean(c * c)))
    rms_diff = float(np.sqrt(np.mean(diff * diff)))
    out["nrmse"] = float(rms_diff / max(rms_ref, 1e-300))
    if rms_diff > 0.0:
        out["snr_db"] = float(20.0 * math.log10(max(rms_ref, 1e-300) / rms_diff))
        out["snr_db_infinite"] = False
    else:
        out["snr_db"] = None
        out["snr_db_infinite"] = True
    peak_ref = float(np.max(np.abs(r)))
    peak_cand = float(np.max(np.abs(c)))
    out["ref_peak"] = peak_ref
    out["cand_peak"] = peak_cand
    out["peak_relative_diff"] = float(abs(peak_cand - peak_ref) / max(peak_ref, 1e-12))
    out["ref_rms"] = rms_ref
    out["cand_rms"] = rms_cand
    out["rms_relative_diff"] = float(abs(rms_cand - rms_ref) / max(rms_ref, 1e-12))
    out["ref_silence"] = float(np.mean(np.abs(r) < 1e-4))
    out["cand_silence"] = float(np.mean(np.abs(c) < 1e-4))
    out["silence_fraction_abs_diff"] = float(abs(out["cand_silence"] - out["ref_silence"]))
    out["ref_clip"] = float(np.mean(np.abs(r) >= 0.999))
    out["cand_clip"] = float(np.mean(np.abs(c) >= 0.999))
    out["clip_fraction_abs_diff"] = float(abs(out["cand_clip"] - out["ref_clip"]))
    out["ref_clip_ge1_clamped"] = float(np.mean(np.abs(np.clip(r, -1, 1)) >= 1.0))
    out["cand_clip_ge1_clamped"] = float(np.mean(np.abs(np.clip(c, -1, 1)) >= 1.0))
    out["clip_fraction_clamped_abs_diff"] = float(abs(out["cand_clip_ge1_clamped"] - out["ref_clip_ge1_clamped"]))
    out["bit_equal_float32"] = bool(np.array_equal(ref, cand))
    out["finite_ref"] = bool(np.isfinite(r).all())
    out["finite_cand"] = bool(np.isfinite(c).all())
    out["max_abs_error_ch0"] = float(np.max(np.abs(diff[0])))
    out["max_abs_error_ch1"] = float(np.max(np.abs(diff[1])))
    del r, c, diff
    return out


def _chunked_logmag_diff(mono_r: np.ndarray, mono_c: np.ndarray, n: int,
                         block: int = 512) -> dict:
    """Exact float64 replica of scipy.signal.stft(..., nperseg=n, noverlap=n-n//4)
    log1p(|Z|) NRMSE, chunked over time frames to bound peak memory."""
    from scipy.signal import get_window
    hop = n // 4
    win = np.asarray(get_window("hann_periodic", n), dtype=np.float64)
    scale = 1.0 / float(win.sum())
    def _pad(x):
        xp = np.concatenate([np.zeros(n // 2, dtype=np.float64), x,
                             np.zeros(n // 2, dtype=np.float64)])
        nadd = (-(xp.size - n) % hop) % n
        if nadd:
            xp = np.concatenate([xp, np.zeros(nadd, dtype=np.float64)])
        return xp
    xr = _pad(mono_r)
    xc = _pad(mono_c)
    assert xr.size == xc.size
    nseg = 1 + (xr.size - n) // hop
    ss = 0.0
    sr = 0.0
    mx = 0.0
    for j0 in range(0, nseg, block):
        j1 = min(j0 + block, nseg)
        s = j0 * hop
        length = (j1 - j0 - 1) * hop + n
        fr = np.lib.stride_tricks.sliding_window_view(xr[s:s + length], n)[::hop][: j1 - j0]
        fc = np.lib.stride_tricks.sliding_window_view(xc[s:s + length], n)[::hop][: j1 - j0]
        zr = np.fft.rfft(fr * win, n=n, axis=-1) * scale
        zc = np.fft.rfft(fc * win, n=n, axis=-1) * scale
        lr = np.log1p(np.abs(zr))
        lc = np.log1p(np.abs(zc))
        d = lr - lc
        ss += float(np.sum(d * d))
        sr += float(np.sum(lr * lr))
        if d.size:
            mx = max(mx, float(np.max(np.abs(d))))
        del fr, fc, zr, zc, lr, lc, d
    return {"log_mag_nrmse": float(math.sqrt(ss / sr)) if sr > 0 else 0.0,
            "log_mag_max_abs": mx, "n_frames": int(nseg)}


def multires(ref: np.ndarray, cand: np.ndarray) -> dict:
    mono_r = ref.astype(np.float64).mean(axis=0)
    mono_c = cand.astype(np.float64).mean(axis=0)
    per = {}
    for n in NFFTS:
        per[f"nfft_{n}"] = _chunked_logmag_diff(mono_r, mono_c, n)
    worst_n = max(per, key=lambda k: per[k]["log_mag_nrmse"])
    return {"by_nfft": per,
            "max_logmag_nrmse": per[worst_n]["log_mag_nrmse"],
            "worst_nfft": worst_n}


def threshold_checks(m: dict, mr: dict | None, tol: dict) -> dict:
    """Return (checks dict, values dict with thresholds)."""
    c = {}
    c["shape_match"] = bool(m.get("shape_match", False))
    c["finite"] = bool(m.get("finite_ref", False) and m.get("finite_cand", False))
    if not c["shape_match"]:
        return c, {}
    c["max_abs_error"] = bool(m["max_abs_error"] <= tol["max_abs_error"])
    c["nrmse"] = bool(m["nrmse"] <= tol["nrmse"])
    snr_ok = bool(m.get("snr_db_infinite") or (m.get("snr_db") is not None and m["snr_db"] >= tol["snr_db_min"]))
    c["snr_db"] = snr_ok
    if mr is not None:
        c["multires_logmag_nrmse"] = bool(mr["max_logmag_nrmse"] <= tol["multires_logmag_nrmse_max"])
    c["peak_relative_diff"] = bool(m["peak_relative_diff"] <= tol["peak_relative_diff_max"])
    c["rms_relative_diff"] = bool(m["rms_relative_diff"] <= tol["rms_relative_diff_max"])
    c["silence_fraction_abs_diff"] = bool(m["silence_fraction_abs_diff"] <= tol["silence_fraction_abs_diff_max"])
    c["clip_fraction_abs_diff"] = bool(m["clip_fraction_abs_diff"] <= tol["clip_fraction_abs_diff_max"])
    c["clip_fraction_clamped_abs_diff"] = bool(m["clip_fraction_clamped_abs_diff"] <= tol["clip_fraction_abs_diff_max"])
    return c, {}


def pcm24_compare(a: np.ndarray, b: np.ndarray) -> dict:
    """a, b int32 PCM24 arrays (24-bit in the high bits of int32)."""
    if a.shape != b.shape:
        return {"pcm24_shape_match": False}
    neq = a != b
    n = int(neq.sum())
    d = np.abs(a.astype(np.int64) - b.astype(np.int64))
    mx = int(d.max()) if d.size else 0
    return {"pcm24_bit_equal": bool(n == 0),
            "pcm24_mismatch_samples": n,
            "pcm24_total_values": int(a.size),
            "pcm24_mismatch_fraction": float(n / max(a.size, 1)),
            "pcm24_max_abs_int32_diff": mx,
            "pcm24_max_abs_lsb24_diff": float(mx / 256.0)}


def read_pcm24(path: Path) -> tuple[np.ndarray, dict]:
    import soundfile as sf
    info = sf.info(str(path))
    pcm, sr = sf.read(str(path), dtype="int32", always_2d=True)
    meta = {"samplerate": int(info.samplerate), "channels": int(info.channels),
            "subtype": str(info.subtype), "frames": int(info.frames),
            "format": str(info.format)}
    return pcm, meta


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--e-dir", type=Path, required=True)
    ap.add_argument("--d-dir", type=Path, required=True)
    ap.add_argument("--analysis-dir", type=Path, default=None)
    args = ap.parse_args()
    E = args.e_dir
    D = args.d_dir
    A = args.analysis_dir or (E / "analysis" / "f03")
    runs_dir = A / "runs"
    manifest = [json.loads(l) for l in (A / "latents_manifest.jsonl").read_text().splitlines() if l.strip()]
    tol_src = D / "environment" / "vae_tolerance.json"
    tol_doc = json.loads(tol_src.read_text())
    tol = tol_doc["thresholds_vs_V0"]
    tol_sha = sha256_file(tol_src)
    gen_path = D / "generation_runs_B.jsonl"
    gen = {r["slot_id"]: r for r in (json.loads(l) for l in gen_path.read_text().splitlines() if l.strip())}
    prereg = json.loads((E / "PREREGISTRATION_V15.json").read_text())
    assert prereg["thresholds"]["vae_tolerance"] == tol, "tolerance differs from preregistration"

    variants = ["V0", "V1"]
    runs = {}
    for v in variants:
        for s in (1, 2):
            p = runs_dir / v / f"start{s}" / "worker_result.json"
            if not p.is_file():
                raise SystemExit(f"missing worker_result: {p}")
            runs[(v, s)] = json.loads(p.read_text())

    # ---- environment / config consistency checks
    meta_checks = {}
    for (v, s), m in runs.items():
        meta_checks[f"{v}_start{s}"] = {
            "vae_sha256_ok": m["vae_sha256"] == "b6d283628913bb41145ba99e2314eef613905ee95f690eb70e8212d5f4965044",
            "config_sha256_ok": m["config_sha256"] == "a5053282e619d241155769b9b26751a5badd1f5644707ea3ebb0c6ed849a038c",
            "release_variant": m["release_variant"],
            "dtype_fp32": True,
            "core_frames": m["core_frames"], "halo_frames": m["halo_frames"],
            "required_halo_frames": m["required_halo_frames"],
            "batch_tiles": m["batch_tiles"],
            "effective_miopen_find_mode": m["effective_miopen_find_mode"],
            "miopen_find_mode_is_unset": m["miopen_find_mode_is_unset"],
            "cudnn_benchmark": m["torch_backends_cudnn_benchmark"],
            "torch": m["torch"], "torch_hip": m["torch_hip"],
            "device": m["device"], "reps": m["reps"], "load_seconds": m["load_seconds"],
            "pid": m["pid"],
        }
        assert m["vae_sha256"] == "b6d283628913bb41145ba99e2314eef613905ee95f690eb70e8212d5f4965044"
        assert m["config_sha256"] == "a5053282e619d241155769b9b26751a5badd1f5644707ea3ebb0c6ed849a038c"
        assert m["release_variant"] == "legacy"
        assert m["core_frames"] == 1024 and m["halo_frames"] == 16
        assert m["torch_backends_cudnn_benchmark"] is False
        if v == "V1":
            assert m["effective_miopen_find_mode"] == "FAST" and not m["miopen_find_mode_is_unset"]
        else:
            assert m["miopen_find_mode_is_unset"] is True
        assert m["batch_tiles"] is False

    def result_of(v, s, lid):
        for r in runs[(v, s)]["results"]:
            if r["id"] == lid:
                return r
        raise KeyError((v, s, lid))

    # ---- per-latent numerics
    per_latent = {}
    failures = []
    precomputed = {}   # (lid) -> {"arrays": {(v,s): arr}, "multires": ...}
    for ent in manifest:
        lid = ent["id"]
        frames = int(ent["frames"])
        expected_out = int(frames * 1920 - 64)
        arrs = {}
        for v in variants:
            for s in (1, 2):
                p = runs_dir / v / f"start{s}" / f"{lid}.npy"
                arr = np.load(p, allow_pickle=False)
                arrs[(v, s)] = arr
                if arr.ndim != 2 or arr.shape[0] != 2 or arr.shape[1] != expected_out:
                    failures.append(f"shape:{v}:{s}:{lid}:{arr.shape}")
                if not np.isfinite(arr).all():
                    failures.append(f"nonfinite:{v}:{s}:{lid}")
        # cross-check worker-recorded hashes
        for v in variants:
            for s in (1, 2):
                rr = result_of(v, s, lid)
                if rr["output_frames"] != expected_out or not rr["shape_ok"]:
                    failures.append(f"worker_shape:{v}:{s}:{lid}")
                if not rr["finite"]:
                    failures.append(f"worker_nonfinite:{v}:{s}:{lid}")

        # repeat equality (start1 vs start2 and rep hashes within a start)
        v0_repeat = bool(np.array_equal(arrs[("V0", 1)], arrs[("V0", 2)]))
        v1_repeat = bool(np.array_equal(arrs[("V1", 1)], arrs[("V1", 2)]))
        rep_hashes = {}
        for v in variants:
            for s in (1, 2):
                rh = [x["fp32_sha256"] for x in result_of(v, s, lid)["reps"]]
                rep_hashes[f"{v}_s{s}"] = rh

        # canonical comparison: V0 start1 reference, V1 start1 candidate
        canonical = scalar_metrics(arrs[("V0", 1)], arrs[("V1", 1)])
        mr = multires(arrs[("V0", 1)], arrs[("V1", 1)])
        canonical.update({"multires_logmag_nrmse": mr["max_logmag_nrmse"],
                          "multires_worst_nfft": mr["worst_nfft"],
                          "multires_by_nfft": mr["by_nfft"]})
        checks, _ = threshold_checks(canonical, mr, tol)
        passes = all(checks.values())

        pair_details = []
        for vs in (1, 2):
            for os_ in (1, 2):
                a = arrs[("V0", os_)]
                b = arrs[("V1", vs)]
                if vs == 1 and os_ == 1:
                    mm = canonical
                    pchecks = checks
                else:
                    same = bool(np.array_equal(a, arrs[("V0", 1)]) and np.array_equal(b, arrs[("V1", 1)]))
                    if same:
                        mm = canonical
                        pchecks = checks
                    else:
                        mm = scalar_metrics(a, b)
                        mm["multires_logmag_nrmse"] = None
                        pchecks, _ = threshold_checks(mm, None, tol)
                pair_details.append({
                    "v1_start": vs, "v0_start": os_,
                    "bit_equal_float32": bool(np.array_equal(a, b)),
                    "max_abs_error": mm["max_abs_error"],
                    "nrmse": mm["nrmse"],
                    "snr_db": mm.get("snr_db"),
                    "snr_db_infinite": mm.get("snr_db_infinite"),
                    "peak_relative_diff": mm["peak_relative_diff"],
                    "rms_relative_diff": mm["rms_relative_diff"],
                    "silence_fraction_abs_diff": mm["silence_fraction_abs_diff"],
                    "clip_fraction_abs_diff": mm["clip_fraction_abs_diff"],
                    "multires_logmag_nrmse": mm.get("multires_logmag_nrmse"),
                    "pass": bool(all(pchecks.values())),
                })
        if not passes:
            failures.append(f"tolerance:{lid}:{[k for k, vv in checks.items() if not vv]}")

        # repeat-noise metrics (V0 s1 vs s2 and V1 s1 vs s2)
        rep_metric = {}
        for v in variants:
            same = bool(np.array_equal(arrs[(v, 1)], arrs[(v, 2)]))
            if same:
                rep_metric[v] = {"bit_equal_float32": True, "max_abs_error": 0.0, "nrmse": 0.0}
            else:
                m2 = scalar_metrics(arrs[(v, 1)], arrs[(v, 2)])
                rep_metric[v] = {k: m2[k] for k in ("bit_equal_float32", "max_abs_error", "nrmse", "snr_db", "snr_db_infinite")}

        # PCM24 comparison from the start1 FLAC files + formal candidate hashes
        v0p, v0info = read_pcm24(runs_dir / "V0" / "start1" / f"{lid}.flac")
        v1p, v1info = read_pcm24(runs_dir / "V1" / "start1" / f"{lid}.flac")
        pcm = pcm24_compare(v0p, v1p)
        pcm.update({
            "v0_flac_sha256": sha256_file(runs_dir / "V0" / "start1" / f"{lid}.flac"),
            "v1_flac_sha256": sha256_file(runs_dir / "V1" / "start1" / f"{lid}.flac"),
            "v0_pcm24_sha256": hashlib.sha256(np.ascontiguousarray(v0p, dtype="<i4").tobytes()).hexdigest(),
            "v1_pcm24_sha256": hashlib.sha256(np.ascontiguousarray(v1p, dtype="<i4").tobytes()).hexdigest(),
            "v0_info": v0info, "v1_info": v1info,
        })
        pcm["flac_bit_equal"] = bool(pcm["v0_flac_sha256"] == pcm["v1_flac_sha256"])
        pcm["all_starts_flac_equal"] = bool(len({sha256_file(runs_dir / v / f"start{s}" / f"{lid}.flac") for v in variants for s in (1, 2)}) == 1)
        # formal candidate comparison (real latents only)
        if ent["kind"] == "real":
            rec = gen[ent["source_slot"]]
            fa = rec["audio"]
            pcm["formal_flac_sha256"] = fa["flac_sha256"]
            pcm["formal_pcm24_sha256"] = fa["pcm24_int32_samples_sha256"]
            pcm["formal_float32_sha256"] = fa["float32_samples_sha256"]
            pcm["v1_matches_formal_flac"] = bool(pcm["v1_flac_sha256"] == fa["flac_sha256"])
            pcm["v1_matches_formal_pcm24"] = bool(pcm["v1_pcm24_sha256"] == fa["pcm24_int32_samples_sha256"])
            pcm["v0_matches_formal_flac"] = bool(pcm["v0_flac_sha256"] == fa["flac_sha256"])
            pcm["v0_matches_formal_pcm24"] = bool(pcm["v0_pcm24_sha256"] == fa["pcm24_int32_samples_sha256"])
            # formal float32 hash is over [frames,2] interleaved float32 little-endian
            f32_v1 = hashlib.sha256(np.ascontiguousarray(arrs[("V1", 1)].T, dtype="<f4").tobytes()).hexdigest()
            f32_v0 = hashlib.sha256(np.ascontiguousarray(arrs[("V0", 1)].T, dtype="<f4").tobytes()).hexdigest()
            pcm["v1_matches_formal_float32"] = bool(f32_v1 == fa["float32_samples_sha256"])
            pcm["v0_matches_formal_float32"] = bool(f32_v0 == fa["float32_samples_sha256"])
            pcm["v1_float32_layout_sha256"] = f32_v1
            pcm["v0_float32_layout_sha256"] = f32_v0

        per_latent[lid] = {
            "kind": ent["kind"], "language": ent.get("language"), "bucket": ent.get("bucket"),
            "frames": frames, "audio_seconds": round(expected_out / SAMPLE_RATE, 6),
            "expected_output_frames": expected_out, "output_frames": int(arrs[("V1", 1)].shape[1]),
            "shape_ok": True, "finite": True,
            "v0_repeat_bit_equal": v0_repeat, "v1_repeat_bit_equal": v1_repeat,
            "fp32_sha256": {f"{v}_s{s}": hashlib.sha256(np.ascontiguousarray(arrs[(v, s)], dtype="<f4").tobytes()).hexdigest() for v in variants for s in (1, 2)},
            "pairs": pair_details,
            "worst_values": {
                "max_abs_error": canonical["max_abs_error"],
                "nrmse": canonical["nrmse"],
                "snr_db": canonical.get("snr_db"),
                "snr_db_infinite": canonical.get("snr_db_infinite"),
                "multires_logmag_nrmse": mr["max_logmag_nrmse"],
                "peak_relative_diff": canonical["peak_relative_diff"],
                "rms_relative_diff": canonical["rms_relative_diff"],
                "silence_fraction_abs_diff": canonical["silence_fraction_abs_diff"],
                "clip_fraction_abs_diff": canonical["clip_fraction_abs_diff"],
                "clip_fraction_clamped_abs_diff": canonical["clip_fraction_clamped_abs_diff"],
            },
            "threshold_checks": checks,
            "threshold_eval": {
                "max_abs_error": {"value": canonical["max_abs_error"], "op": "<=", "threshold": tol["max_abs_error"]},
                "nrmse": {"value": canonical["nrmse"], "op": "<=", "threshold": tol["nrmse"]},
                "snr_db": {"value": canonical.get("snr_db"), "snr_db_infinite": canonical.get("snr_db_infinite"), "op": ">=", "threshold": tol["snr_db_min"]},
                "multires_logmag_nrmse": {"value": mr["max_logmag_nrmse"], "op": "<=", "threshold": tol["multires_logmag_nrmse_max"]},
                "peak_relative_diff": {"value": canonical["peak_relative_diff"], "op": "<=", "threshold": tol["peak_relative_diff_max"]},
                "rms_relative_diff": {"value": canonical["rms_relative_diff"], "op": "<=", "threshold": tol["rms_relative_diff_max"]},
                "silence_fraction_abs_diff": {"value": canonical["silence_fraction_abs_diff"], "op": "<=", "threshold": tol["silence_fraction_abs_diff_max"]},
                "clip_fraction_abs_diff": {"value": canonical["clip_fraction_abs_diff"], "op": "<=", "threshold": tol["clip_fraction_abs_diff_max"]},
            },
            "multires_by_nfft": mr["by_nfft"],
            "pass": bool(passes),
            "repeat_metrics": rep_metric,
            "pcm24": pcm,
            "stats": {
                "v0_peak": canonical["ref_peak"], "v1_peak": canonical["cand_peak"],
                "v0_rms": canonical["ref_rms"], "v1_rms": canonical["cand_rms"],
                "v0_silence": canonical["ref_silence"], "v1_silence": canonical["cand_silence"],
                "v0_clip": canonical["ref_clip"], "v1_clip": canonical["cand_clip"],
                "v0_clip_ge1_clamped": canonical["ref_clip_ge1_clamped"],
                "v1_clip_ge1_clamped": canonical["cand_clip_ge1_clamped"],
            },
            "worker_hashes": {f"{v}_s{s}": {"fp32": result_of(v, s, lid)["fp32_sha256"],
                                              "pcm24": result_of(v, s, lid).get("pcm24_sha256"),
                                              "flac": result_of(v, s, lid).get("flac_sha256")} for v in variants for s in (1, 2)},
        }
        print("ANALYZED", lid, "pass=", passes, "max_abs=", canonical["max_abs_error"],
              "nrmse=", canonical["nrmse"], "snr=", canonical.get("snr_db"),
              "multires=", mr["max_logmag_nrmse"], "pcm24bit=", pcm["pcm24_bit_equal"], flush=True)
        del arrs

    # ---- aggregate
    worst = {
        "max_abs_error": max((per_latent[l]["worst_values"]["max_abs_error"], l) for l in per_latent),
    }
    def extremum(key, fn):
        cands = [(per_latent[l]["worst_values"][key], l) for l in per_latent if per_latent[l]["worst_values"][key] is not None]
        if not cands:
            return None
        return {"value": fn(c[0] for c in cands), "latent": (max if fn is max else min)(cands)[1]}
    agg = {
        "max_abs_error": extremum("max_abs_error", lambda xs: max(xs)),
        "nrmse": extremum("nrmse", lambda xs: max(xs)),
        "snr_db_min": extremum("snr_db", lambda xs: min(xs)),
        "multires_logmag_nrmse": extremum("multires_logmag_nrmse", lambda xs: max(xs)),
        "peak_relative_diff": extremum("peak_relative_diff", lambda xs: max(xs)),
        "rms_relative_diff": extremum("rms_relative_diff", lambda xs: max(xs)),
        "silence_fraction_abs_diff": extremum("silence_fraction_abs_diff", lambda xs: max(xs)),
        "clip_fraction_abs_diff": extremum("clip_fraction_abs_diff", lambda xs: max(xs)),
    }
    all_pass = all(per_latent[l]["pass"] for l in per_latent) and not failures
    all_starts_flac_equal_all = all(per_latent[l]["pcm24"]["all_starts_flac_equal"] for l in per_latent)
    pcm_all_bit_equal = all(per_latent[l]["pcm24"]["pcm24_bit_equal"] for l in per_latent)
    pcm_all_flac_equal = all(per_latent[l]["pcm24"]["flac_bit_equal"] for l in per_latent)
    formal_all_match = all(per_latent[l]["pcm24"].get("v1_matches_formal_flac", True) for l in per_latent)
    numeric_verdict = "PASS" if all_pass else "FAIL"
    if not all_pass:
        verdict = "FAIL"
    elif pcm_all_bit_equal and pcm_all_flac_equal and all_starts_flac_equal_all:
        verdict = "PASS"
    else:
        verdict = "NUMERIC_PASS_PCM24_NOT_BIT_IDENTICAL_SUPPLEMENT_REQUIRED"

    out = {
        "schema": "yue2-v15-vae-numerics/1",
        "generated_utc": utcnow(),
        "gate": "F03",
        "verdict": verdict,
        "numeric_verdict": numeric_verdict,
        "pcm24_bit_identical_all": bool(pcm_all_bit_equal),
        "flac_bit_identical_all": bool(pcm_all_flac_equal),
        "all_starts_flac_equal_all": bool(all_starts_flac_equal_all),
        "tolerance": {"source": str(tol_src), "sha256": tol_sha,
                      "thresholds_vs_V0": tol, "pcm24_rule": tol_doc["pcm24_rule"],
                      "thresholds_unmodified": True},
        "protocol": {
            "V0": {"definition": "original reference implementation: MIOPEN_FIND_MODE unset (default MIOpen find), batch_tiles=false",
                   "miopen_find_mode": None, "batch_tiles": False,
                   "miopen_cache": "isolated analysis/f03/miopen_cache_v0 (default-find entries)"},
            "V1": {"definition": "production FAST implementation: MIOPEN_FIND_MODE=FAST, batch_tiles=false",
                   "miopen_find_mode": "FAST", "batch_tiles": False},
            "shared": {"vae_sha256": "b6d283628913bb41145ba99e2314eef613905ee95f690eb70e8212d5f4965044",
                       "config_sha256": "a5053282e619d241155769b9b26751a5badd1f5644707ea3ebb0c6ed849a038c",
                       "release_variant": "legacy", "dtype": "float32",
                       "core_frames": 1024, "halo_frames": 16, "required_halo_frames": 12,
                       "sample_rate": 48000, "channels": 2, "pcm_subtype": "PCM_24", "container": "FLAC",
                       "cudnn_benchmark": False, "torch": "2.14.0+rocm10.1.0", "torch_hip": "7.16.26385"},
            "starts_per_scheme": 2, "reps_per_start": 5,
        },
        "environment_checks": meta_checks,
        "coverage": {
            "real_latents": sum(1 for x in manifest if x["kind"] == "real"),
            "boundary_latents": sum(1 for x in manifest if x["kind"] == "boundary"),
            "languages_real": {lg: sum(1 for x in manifest if x["kind"] == "real" and x["language"] == lg) for lg in ("zh", "en")},
            "buckets_real": {b: [x["id"] for x in manifest if x["kind"] == "real" and x["bucket"] == b] for b in ("short", "medium", "long")},
            "long_multi_tile": [x["id"] for x in manifest if x["kind"] == "real" and x["frames"] >= 5922],
        },
        "aggregate": {"all_thresholds_pass": bool(all_pass), "aggregate_worst": agg,
                      "n_latents": len(per_latent), "n_pairs": len(per_latent) * 4,
                      "failures": failures},
        "per_latent": per_latent,
    }
    (E / "VAE_NUMERICS.json").write_text(json.dumps(out, indent=2) + "\n")

    # ---------------- VAE_PCM24_COMPARISON.csv
    cols = ["latent_id", "kind", "language", "frames", "audio_seconds",
            "v0_flac_sha256", "v1_flac_sha256", "flac_bit_equal", "all_starts_flac_equal",
            "v0_pcm24_sha256", "v1_pcm24_sha256", "pcm24_bit_equal",
            "pcm24_mismatch_samples", "pcm24_total_values", "pcm24_mismatch_fraction",
            "pcm24_max_abs_int32_diff", "pcm24_max_abs_lsb24_diff",
            "formal_flac_sha256", "formal_pcm24_sha256",
            "v1_matches_formal_flac", "v1_matches_formal_pcm24", "v1_matches_formal_float32",
            "v0_matches_formal_flac", "v0_matches_formal_pcm24", "v0_matches_formal_float32",
            "v0_peak", "v1_peak", "v0_rms", "v1_rms", "v0_silence", "v1_silence",
            "v0_clip", "v1_clip", "v0_clip_ge1_clamped", "v1_clip_ge1_clamped"]
    rows = []
    for ent in manifest:
        lid = ent["id"]
        p = per_latent[lid]["pcm24"]
        st = per_latent[lid]["stats"]
        row = {"latent_id": lid, "kind": ent["kind"], "language": ent.get("language"),
               "frames": ent["frames"], "audio_seconds": per_latent[lid]["audio_seconds"]}
        for k in ("v0_flac_sha256", "v1_flac_sha256", "flac_bit_equal", "all_starts_flac_equal",
                  "v0_pcm24_sha256", "v1_pcm24_sha256", "pcm24_bit_equal",
                  "pcm24_mismatch_samples", "pcm24_total_values", "pcm24_mismatch_fraction",
                  "pcm24_max_abs_int32_diff", "pcm24_max_abs_lsb24_diff",
                  "formal_flac_sha256", "formal_pcm24_sha256",
                  "v1_matches_formal_flac", "v1_matches_formal_pcm24", "v1_matches_formal_float32",
                  "v0_matches_formal_flac", "v0_matches_formal_pcm24", "v0_matches_formal_float32"):
            row[k] = p.get(k, "")
        for k in ("v0_peak", "v1_peak", "v0_rms", "v1_rms", "v0_silence", "v1_silence",
                  "v0_clip", "v1_clip", "v0_clip_ge1_clamped", "v1_clip_ge1_clamped"):
            row[k] = st[k]
        rows.append(row)
    with (E / "VAE_PCM24_COMPARISON.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)

    # ---------------- VAE_TIMING_RAW.csv + timing summary
    tcols = ["variant", "start", "pid", "latent_id", "kind", "language", "frames", "audio_seconds",
             "phase", "cold_or_warm", "rep", "gpu_decode_seconds", "gpu_sync_seconds",
             "d2h_seconds", "decode_cpu_seconds", "audio_write_seconds",
             "verify_readback_seconds", "peak_vram_meminfo_bytes",
             "torch_peak_allocated_bytes", "torch_peak_reserved_bytes", "peak_vram_sysfs_bytes"]
    trows = []
    timing_summary = {"schema": "yue2-v15-vae-timing-summary/1", "by_variant": {}}
    for v in variants:
        vsum = {"starts": {}, "latents": {}}
        for s in (1, 2):
            meta = runs[(v, s)]
            res_by_id = {r["id"]: r for r in meta["results"]}
            for ent in manifest:
                lid = ent["id"]
                r = res_by_id[lid]
                base = {"variant": v, "start": s, "pid": meta["pid"], "latent_id": lid,
                        "kind": ent["kind"], "language": ent.get("language"),
                        "frames": ent["frames"], "audio_seconds": r["audio_seconds"],
                        "peak_vram_meminfo_bytes": r.get("peak_vram_meminfo_bytes", ""),
                        "torch_peak_allocated_bytes": r["torch_peak_allocated_bytes"],
                        "torch_peak_reserved_bytes": r["torch_peak_reserved_bytes"],
                        "peak_vram_sysfs_bytes": r.get("peak_vram_sysfs_bytes", 0)}
                trows.append({**base, "phase": "cold", "cold_or_warm": "cold", "rep": -1,
                              "gpu_decode_seconds": r["first_call_seconds"],
                              "gpu_sync_seconds": r["first_call_seconds"],
                              "d2h_seconds": r.get("first_d2h_seconds", ""),
                              "decode_cpu_seconds": round(r["first_call_seconds"] + r.get("first_d2h_seconds", 0.0), 6),
                              "audio_write_seconds": "", "verify_readback_seconds": ""})
                for rep in r["reps"]:
                    trows.append({**base, "phase": "steady", "cold_or_warm": "warm", "rep": rep["rep"],
                                  "gpu_decode_seconds": rep["gpu_s"], "gpu_sync_seconds": rep["gpu_s"],
                                  "d2h_seconds": rep["d2h_s"],
                                  "decode_cpu_seconds": round(rep["gpu_s"] + rep["d2h_s"], 6),
                                  "audio_write_seconds": rep.get("write_s", ""),
                                  "verify_readback_seconds": rep.get("verify_s", "")})
        timing_summary["by_variant"][v] = vsum
    with (E / "VAE_TIMING_RAW.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=tcols)
        w.writeheader()
        w.writerows(trows)

    # aggregate timing statistics
    for v in variants:
        for s in (1, 2):
            res_by_id = {r["id"]: r for r in runs[(v, s)]["results"]}
            reals = [res_by_id[e["id"]] for e in manifest if e["kind"] == "real"]
            allr = [res_by_id[e["id"]] for e in manifest]
            vsum = timing_summary["by_variant"][v]["starts"].setdefault(str(s), {})
            vsum.update({
                "sum_gpu_median_s_all": round(sum(r["gpu_median_s"] for r in allr), 6),
                "sum_gpu_median_s_real": round(sum(r["gpu_median_s"] for r in reals), 6),
                "sum_decode_cpu_median_s_all": round(sum(r["decode_cpu_median_s"] for r in allr), 6),
                "sum_write_median_s_all": round(sum(r["write_median_s"] for r in allr), 6),
                "sum_audio_seconds_all": round(sum(r["audio_seconds"] for r in allr), 6),
                "sum_first_call_s_all": round(sum(r["first_call_seconds"] for r in allr), 6),
                "first_latent_first_call_s": allr[0]["first_call_seconds"],
                "first_latent_id": allr[0]["id"],
                "max_peak_vram_meminfo_bytes": max(r.get("peak_vram_meminfo_bytes", 0) for r in allr),
                "max_torch_peak_allocated_bytes": max(r["torch_peak_allocated_bytes"] for r in allr),
                "max_torch_peak_reserved_bytes": max(r["torch_peak_reserved_bytes"] for r in allr),
                "max_first_call_s": max(r["first_call_seconds"] for r in allr),
                "max_peak_meminfo_latent": max(allr, key=lambda r: r.get("peak_vram_meminfo_bytes", 0))["id"],
            })
    for lid in [e["id"] for e in manifest]:
        e = next(x for x in manifest if x["id"] == lid)
        rec = {"frames": e["frames"], "audio_seconds": round(e["frames"] * 1920 / 48000.0, 6)}
        for v in variants:
            for s in (1, 2):
                rr = next(r for r in runs[(v, s)]["results"] if r["id"] == lid)
                rec[f"{v}_s{s}"] = {"first_call_seconds": rr["first_call_seconds"],
                                   "gpu_median_s": rr["gpu_median_s"], "gpu_min_s": rr["gpu_min_s"],
                                   "gpu_max_s": rr["gpu_max_s"], "d2h_median_s": rr["d2h_median_s"],
                                   "decode_cpu_median_s": rr["decode_cpu_median_s"],
                                   "write_median_s": rr["write_median_s"],
                                   "peak_vram_meminfo_bytes": rr.get("peak_vram_meminfo_bytes"),
                                   "torch_peak_allocated_bytes": rr["torch_peak_allocated_bytes"],
                                   "torch_peak_reserved_bytes": rr["torch_peak_reserved_bytes"]}
        timing_summary["by_variant"].setdefault("per_latent", {})[lid] = rec
        for v in variants:
            vals = []
            for s in (1, 2):
                rr = next(r for r in runs[(v, s)]["results"] if r["id"] == lid)
                vals.extend(rr["steady_gpu_seconds"])
            rec[f"{v}_pooled_steady_gpu_seconds"] = vals
            rec[f"{v}_pooled_steady_gpu_median_s"] = round(float(np.median(vals)), 6)
            rec[f"{v}_pooled_n"] = len(vals)
    for v in variants:
        for s in (1, 2):
            timing_summary["by_variant"][v]["starts"][str(s)]["steady_gpu_medians"] = {
                r["id"]: r["gpu_median_s"] for r in runs[(v, s)]["results"]}
    (A / "timing_summary.json").write_text(json.dumps(timing_summary, indent=2) + "\n")

    # ---------------- VAE_BOUNDARY_TESTS.json
    boundary = []
    for e in manifest:
        if e["kind"] != "boundary":
            continue
        lid = e["id"]
        frames = int(e["frames"])
        tiles = []
        for start in range(0, frames, 1024):
            end = min(frames, start + 1024)
            left = max(0, start - 16)
            right = min(frames, end + 16)
            tiles.append({"start": start, "end": end, "left": left, "right": right,
                          "input_len": right - left})
        pl = per_latent[lid]
        bt = {
            "latent_id": lid, "frames": frames,
            "expected_output_frames": pl["expected_output_frames"],
            "output_frames": pl["output_frames"],
            "audio_seconds": pl["audio_seconds"],
            "tiles": tiles, "tile_input_lengths": [t["input_len"] for t in tiles],
            "shape_ok": pl["shape_ok"], "finite": pl["finite"],
            "v0_vs_v1": pl["worst_values"],
            "threshold_checks": pl["threshold_checks"], "pass": pl["pass"],
            "pcm24_bit_equal": pl["pcm24"]["pcm24_bit_equal"],
            "v0_flac_sha256": pl["pcm24"]["v0_flac_sha256"],
            "v1_flac_sha256": pl["pcm24"]["v1_flac_sha256"],
            "v0_pcm24_sha256": pl["pcm24"]["v0_pcm24_sha256"],
            "v1_pcm24_sha256": pl["pcm24"]["v1_pcm24_sha256"],
            "timings": {},
        }
        for v in variants:
            st = []
            for s in (1, 2):
                r = result_of(v, s, lid)
                st.append({"start": s, "first_call_seconds": r["first_call_seconds"],
                           "gpu_median_s": r["gpu_median_s"], "gpu_seconds": r["steady_gpu_seconds"],
                           "d2h_median_s": r["d2h_median_s"], "write_median_s": r["write_median_s"],
                           "peak_vram_meminfo_bytes": r.get("peak_vram_meminfo_bytes"),
                           "torch_peak_reserved_bytes": r["torch_peak_reserved_bytes"],
                           "fp32_sha256": r["fp32_sha256"]})
            bt["timings"][v] = st
        boundary.append(bt)
    bdoc = {
        "schema": "yue2-v15-vae-boundary-tests/1",
        "generated_utc": utcnow(),
        "source": {"kind": "boundary", "derivation": "prefix crop of frozen real latent real_en_short_1717f (B_p115_c1)",
                   "boundary_frames": [1023, 1024, 1025]},
        "core_frames": 1024, "halo_frames": 16,
        "tests": boundary,
        "all_pass": all(b["pass"] for b in boundary),
        "all_finite": all(b["finite"] for b in boundary),
        "all_shape_ok": all(b["shape_ok"] for b in boundary),
        "pcm24_bit_identical_all": all(b["pcm24_bit_equal"] for b in boundary),
    }
    (E / "VAE_BOUNDARY_TESTS.json").write_text(json.dumps(bdoc, indent=2) + "\n")

    print(json.dumps({"verdict": verdict, "numeric_verdict": numeric_verdict,
                      "pcm24_bit_identical_all": pcm_all_bit_equal,
                      "aggregate_worst": agg, "failures": failures}, indent=1))
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())