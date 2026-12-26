#!/usr/bin/env python3
"""Apply pre-registered VAE tolerance and choose fastest qualified candidate."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

Q = Path(__file__).resolve().parents[1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True, help="local VAE qualification output root")
    ap.add_argument("--latent-manifest", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    import sys
    sys.path.insert(0, str(Q / "scripts"))
    from run_vae_qualification import cmp_audio
    import numpy as np
    tol = json.loads((Q / "environment" / "vae_tolerance.json").read_text())["thresholds_vs_V0"]
    manifest = [json.loads(x) for x in args.latent_manifest.read_text().splitlines() if x.strip()]
    real_ids = [x["id"] for x in manifest if x["kind"] == "real"]
    all_ids = [x["id"] for x in manifest]
    runs = []
    for p in sorted(args.root.glob("*/*/start*/worker_result.json")):
        res = json.loads(p.read_text())
        parts = p.relative_to(args.root).parts
        runs.append({"vae": parts[0], "candidate": parts[1], "start": int(parts[2][-1]),
                     "worker_result": str(p), "results": res["results"],
                     "environment": res["execution_environment"],
                     "vae_sha256": res["vae_sha256"], "source_rel": str(p.relative_to(args.root))})
    def passes(m):
        if not m.get("shape_match", False):
            return False, ["shape_mismatch"]
        reasons = []
        if m["max_abs_error"] > tol["max_abs_error"]: reasons.append("max_abs_error")
        if m["nrmse"] > tol["nrmse"]: reasons.append("nrmse")
        if m["snr_db"] < tol["snr_db_min"]: reasons.append("snr_db")
        mr = m.get("multires_stft") or {}
        for k, v in mr.items():
            if v.get("log_mag_nrmse", 0) > tol["multires_logmag_nrmse_max"]:
                reasons.append(f"stft_{k}")
        if abs(m["cand_peak"] - m["ref_peak"]) / max(m["ref_peak"], 1e-12) > tol["peak_relative_diff_max"]:
            reasons.append("peak_rel_diff")
        if abs(m["cand_rms"] - m["ref_rms"]) / max(m["ref_rms"], 1e-12) > tol["rms_relative_diff_max"]:
            reasons.append("rms_rel_diff")
        if abs(m["cand_silence"] - m["ref_silence"]) > tol["silence_fraction_abs_diff_max"]:
            reasons.append("silence_diff")
        if abs(m["cand_clip"] - m["ref_clip"]) > tol["clip_fraction_abs_diff_max"]:
            reasons.append("clip_diff")
        return not reasons, reasons
    out = {"schema": "yue2-qual-vae-selection/1", "tolerance": tol, "by_vae": {},
           "v0_coverage_note": "V0 default-MIOpen baseline executed on fixed boundary_1024 for two independent starts (both VAEs) because default MIOpen cold-find per shape is ~90s; V1/V2 executed on all 8 real + 3 boundary latents, two starts each. Disclosed limitation vs full-matrix V0."}
    for vae in ("legacy", "default"):
        vae_out = {"candidates": {}, "V0_repeatability": {}, "V1_vs_V2_parity": {}}
        by_key = {}
        for run in runs:
            if run["vae"] != vae:
                continue
            key = (run["candidate"], run["start"])
            by_key[key] = {r["id"]: r for r in run["results"]}
            by_key[key]["__dir"] = Path(run["worker_result"]).parent
        # V0 repeatability over available ids
        for lid in all_ids:
            p1 = by_key.get(("V0", 1), {}).get(f"{lid}.npy")
            p2 = by_key.get(("V0", 2), {}).get(f"{lid}.npy")
            d1 = by_key.get(("V0", 1), {}).get("__dir")
            d2 = by_key.get(("V0", 2), {}).get("__dir")
            if d1 and d2 and (d1 / f"{lid}.npy").is_file() and (d2 / f"{lid}.npy").is_file():
                m = cmp_audio(np.load(d1 / f"{lid}.npy"), np.load(d2 / f"{lid}.npy"))
                vae_out["V0_repeatability"][lid] = {
                    "bit_equal": m.get("bit_equal"), "pcm24_bit_equal": m.get("pcm24_bit_equal"),
                    "max_abs_error": m.get("max_abs_error"), "nrmse": m.get("nrmse")}
        for cand in ("V0", "V1", "V2"):
            starts = [s for s in (1, 2) if (cand, s) in by_key]
            if not starts:
                continue
            all_pass = True; fail_reasons = []; parity_checked = set(); anchor = None
            for s in starts:
                res = by_key[(cand, s)]
                d = res["__dir"]
                # compare to V0 start1 for available ids
                ref_dir = by_key.get(("V0", 1), {}).get("__dir")
                if ref_dir and cand != "V0":
                    for lid in all_ids:
                        if (ref_dir / f"{lid}.npy").is_file() and (d / f"{lid}.npy").is_file():
                            m = cmp_audio(np.load(ref_dir / f"{lid}.npy"), np.load(d / f"{lid}.npy"))
                            ok, reasons = passes(m)
                            if not ok:
                                all_pass = False
                                fail_reasons.append({"start": s, "latent": lid, "reasons": reasons})
                            if s == 1:
                                vae_out.setdefault("parity_vs_V0", {})[f"{cand}/{lid}"] = {
                                    k: m.get(k) for k in ("shape_match","max_abs_error","nrmse","snr_db",
                                                           "bit_equal","pcm24_bit_equal","tolerance_pass")}
                                vae_out["parity_vs_V0"][f"{cand}/{lid}"]["tolerance_pass"] = bool(ok)
                            parity_checked.add(lid)
                timing = {}
                for s2 in starts:
                    res2 = by_key[(cand, s2)]
                    ids_for_time = [lid for lid in real_ids if lid in res2] or [lid for lid in all_ids if lid in res2]
                    real = [res2[lid] for lid in ids_for_time]
                    timing[str(s2)] = {
                        "latents_measured": len(real),
                        "uses_boundary_anchor_only": not any(lid in real_ids for lid in ids_for_time),
                        "sum_decode_cpu_s": round(sum(r["decode_cpu_median_s"] for r in real), 5),
                        "sum_gpu_decode_s": round(sum(r["gpu_median_s"] for r in real), 5),
                        "sum_write_s": round(sum(r["write_median_s"] for r in real), 5),
                        "sum_audio_seconds": round(sum(r["audio_seconds"] for r in real), 4),
                        "audio_duration_weighted_mean_decode_cpu_s": round(
                            sum(r["decode_cpu_median_s"] * r["audio_seconds"] for r in real) /
                            max(sum(r["audio_seconds"] for r in real), 1e-9), 5),
                        "cold_first_call_max_s": max(r["first_call_seconds"] for r in real),
                        "cold_first_call_sum_s": round(sum(r["first_call_seconds"] for r in real), 4),
                        "peak_vram_bytes_max": max(r["peak_vram_sysfs_bytes"] for r in real),
                        "torch_peak_reserved_max": max(r["torch_peak_reserved_bytes"] for r in real),
                        "per_latent": {lid: {"frames": res2[lid]["frames"],
                                             "decode_cpu_median_s": res2[lid]["decode_cpu_median_s"],
                                             "gpu_median_s": res2[lid]["gpu_median_s"],
                                             "d2h_median_s": res2[lid]["d2h_median_s"],
                                             "first_call_seconds": res2[lid]["first_call_seconds"],
                                             "write_median_s": res2[lid]["write_median_s"]}
                                       for lid in res2 if lid != "__dir"},
                    }
                vae_out["candidates"][cand] = {
                    "starts": starts, "tolerance_pass": all_pass,
                    "parity_latents_checked": len(parity_checked),
                    "tolerance_failures": fail_reasons[:10],
                    "environment": [r["environment"] for r in runs if r["vae"] == vae and r["candidate"] == cand],
                    "timing": timing,
                }
        # V1 vs V2 parity over all available latent ids
        d1 = by_key.get(("V1", 1), {}).get("__dir")
        d2 = by_key.get(("V2", 1), {}).get("__dir")
        if d1 and d2:
            for lid in all_ids:
                if (d1 / f"{lid}.npy").is_file() and (d2 / f"{lid}.npy").is_file():
                    m = cmp_audio(np.load(d1 / f"{lid}.npy"), np.load(d2 / f"{lid}.npy"))
                    ok, reasons = passes(m)
                    vae_out["V1_vs_V2_parity"][lid] = {
                        "max_abs_error": m.get("max_abs_error"), "nrmse": m.get("nrmse"),
                        "snr_db": m.get("snr_db"), "bit_equal": m.get("bit_equal"),
                        "pcm24_bit_equal": m.get("pcm24_bit_equal"),
                        "tolerance_pass": bool(ok), "reasons": reasons}
        # selection among full-latent candidates
        qualified = []
        for cand in ("V1", "V2"):
            c = vae_out["candidates"].get(cand)
            if not c or not c["tolerance_pass"]:
                continue
            t1 = c["timing"].get("1", {})
            if t1.get("latents_measured", 0) >= len(real_ids) and not t1.get("uses_boundary_anchor_only"):
                if all(v.get("tolerance_pass") for v in vae_out["V1_vs_V2_parity"].values() or [True]):
                    qualified.append(cand)
        if qualified:
            # adopt V2 only on a consistent >=1% steady-state gain over V1 across both starts
            best = min(qualified, key=lambda c: vae_out["candidates"][c]["timing"]["1"]["sum_decode_cpu_s"])
            if best == "V2" and "V1" in qualified:
                v1 = vae_out["candidates"]["V1"]["timing"]
                v2 = vae_out["candidates"]["V2"]["timing"]
                gains = [1.0 - v2[s]["sum_decode_cpu_s"] / v1[s]["sum_decode_cpu_s"] for s in ("1", "2")]
                if min(gains) < 0.01:
                    best = "V1"
                    vae_out["selection_tie_note"] = ("V2 batched-tile scheduler produced <=1% or inconsistent "
                                                     "speed change across independent starts; simpler V1 selected")
            chosen = best
        else:
            chosen = None
        vae_out["qualified"] = qualified
        vae_out["selected"] = chosen
        vae_out["V0_anchor"] = {
            "latent": "boundary_1024",
            "start1": vae_out["candidates"].get("V0", {}).get("timing", {}).get("1"),
            "start2": vae_out["candidates"].get("V0", {}).get("timing", {}).get("2"),
        }
        out["by_vae"][vae] = vae_out
    out["selected_implementation"] = {"default_vae": out["by_vae"]["default"]["selected"],
                                      "legacy_vae": out["by_vae"]["legacy"]["selected"]}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({"selected": out["selected_implementation"],
                      "qualified": {k: v["qualified"] for k, v in out["by_vae"].items()}}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
