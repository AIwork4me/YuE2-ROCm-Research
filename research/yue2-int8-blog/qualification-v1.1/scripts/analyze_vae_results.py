#!/usr/bin/env python3
"""Apply pre-registered VAE tolerance and choose fastest qualified candidate."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

Q = Path(__file__).resolve().parents[1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--latent-manifest", type=Path, required=True)
    args = ap.parse_args()
    summary = json.loads(args.summary.read_text())
    tol = json.loads((Q / "environment" / "vae_tolerance.json").read_text())["thresholds_vs_V0"]
    manifest = [json.loads(x) for x in args.latent_manifest.read_text().splitlines() if x.strip()]
    real_ids = {x["id"] for x in manifest if x["kind"] == "real"}
    runs = summary["runs"]
    # index run results
    results = {}
    for run in runs:
        key = (run["vae"], run["candidate"], run["start"])
        results[key] = {r["id"]: r for r in run["results"]}
    parity = {}
    for p in summary.get("parity", []):
        parity[(p["vae"], p["candidate"], p["start"], p["latent_id"])] = p["metrics"]
    def passes(metrics: dict) -> tuple[bool, list[str]]:
        reasons = []
        if not metrics.get("shape_match", False):
            reasons.append("shape_mismatch"); return False, reasons
        if metrics["max_abs_error"] > tol["max_abs_error"]: reasons.append("max_abs_error")
        if metrics["nrmse"] > tol["nrmse"]: reasons.append("nrmse")
        if metrics["snr_db"] < tol["snr_db_min"]: reasons.append("snr_db")
        if not metrics.get("finite", True): reasons.append("nonfinite")
        mr = metrics.get("multires_stft") or {}
        for k, v in mr.items():
            if v.get("log_mag_nrmse", 0) > tol["multires_logmag_nrmse_max"]:
                reasons.append(f"stft_{k}")
        if abs(metrics["cand_peak"] - metrics["ref_peak"]) / max(metrics["ref_peak"], 1e-12) > tol["peak_relative_diff_max"]:
            reasons.append("peak_rel_diff")
        if abs(metrics["cand_rms"] - metrics["ref_rms"]) / max(metrics["ref_rms"], 1e-12) > tol["rms_relative_diff_max"]:
            reasons.append("rms_rel_diff")
        if abs(metrics["cand_silence"] - metrics["ref_silence"]) > tol["silence_fraction_abs_diff_max"]:
            reasons.append("silence_diff")
        if abs(metrics["cand_clip"] - metrics["ref_clip"]) > tol["clip_fraction_abs_diff_max"]:
            reasons.append("clip_diff")
        return not reasons, reasons
    out = {"schema": "yue2-qual-vae-selection/1",
           "tolerance": tol, "by_vae": {}}
    for vae in ("legacy", "default"):
        vae_summary = {"candidates": {}, "V0_repeatability": {}}
        # V0 start1 vs start2
        for lid in real_ids:
            m = parity.get((vae, "V0", 2, lid))
            if m:
                vae_summary["V0_repeatability"][lid] = {
                    "bit_equal": m.get("bit_equal"),
                    "pcm24_bit_equal": m.get("pcm24_bit_equal"),
                    "max_abs_error": m.get("max_abs_error"),
                    "nrmse": m.get("nrmse")}
        for cand in ("V0", "V1", "V2"):
            starts = [s for s in (1, 2) if (vae, cand, s) in results]
            if not starts:
                continue
            # tolerance on independent start (and compare start1 vs V0)
            all_pass = True
            fail_reasons = []
            for s in starts:
                for lid in real_ids:
                    m = parity.get((vae, cand, s, lid))
                    if m is None:
                        # V0 start1 is reference itself
                        continue
                    ok, reasons = passes(m)
                    if not ok:
                        all_pass = False
                        fail_reasons.append({"start": s, "latent": lid, "reasons": reasons})
            weighted = {}
            for s in starts:
                res = results[(vae, cand, s)]
                real = [res[lid] for lid in real_ids if lid in res]
                total = sum(r["decode_cpu_median_s"] for r in real)
                total_gpu = sum(r["gpu_median_s"] for r in real)
                total_gpu_d2h = sum(r["gpu_median_s"] + r["d2h_median_s"] for r in real)
                # weight by reported audio seconds among real latents
                weighted_by_audio = sum(r["decode_cpu_median_s"] * r["audio_seconds"] for r in real) / \
                    max(sum(r["audio_seconds"] for r in real), 1e-9)
                weighted[str(s)] = {
                    "sum_decode_cpu_s_real_latents": round(total, 5),
                    "audio_duration_weighted_mean_decode_cpu_s": round(weighted_by_audio, 5),
                    "sum_gpu_decode_s": round(total_gpu, 5),
                    "sum_gpu_plus_d2h_s": round(total_gpu_d2h, 5),
                    "sum_audio_seconds": round(sum(r["audio_seconds"] for r in real), 4),
                    "peak_vram_bytes_max": max(r["peak_vram_sysfs_bytes"] for r in res.values()),
                    "torch_peak_reserved_max": max(r["torch_peak_reserved_bytes"] for r in res.values()),
                    "cold_first_call_max_s": max(r["first_call_seconds"] for r in res.values()),
                    "cold_first_call_sum_s": round(sum(r["first_call_seconds"] for r in res.values()), 4),
                    "write_median_sum_s": round(sum(r["write_median_s"] for r in real), 5),
                    "per_latent": {lid: {"decode_cpu_median_s": res[lid]["decode_cpu_median_s"],
                                         "gpu_median_s": res[lid]["gpu_median_s"],
                                         "d2h_median_s": res[lid]["d2h_median_s"],
                                         "first_call_seconds": res[lid]["first_call_seconds"]}
                                   for lid in res},
                }
            vae_summary["candidates"][cand] = {
                "starts": starts, "tolerance_pass": all_pass,
                "tolerance_failures": fail_reasons[:10],
                "env": [r["environment"] for r in runs if r["vae"] == vae and r["candidate"] == cand],
                "timing": weighted,
            }
        qualified = [c for c in ("V0", "V1", "V2")
                     if vae_summary["candidates"].get(c, {}).get("tolerance_pass")]
        if qualified:
            chosen = min(qualified, key=lambda c: vae_summary["candidates"][c]["timing"]["1"]["sum_decode_cpu_s_real_latents"])
        else:
            chosen = None
        vae_summary["qualified"] = qualified
        vae_summary["selected"] = chosen
        out["by_vae"][vae] = vae_summary
    out["selected_implementation"] = {"default_vae": out["by_vae"]["default"]["selected"],
                                      "legacy_vae": out["by_vae"]["legacy"]["selected"]}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({"selected": out["selected_implementation"],
                      "qualified": {k: v["qualified"] for k, v in out["by_vae"].items()}}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
