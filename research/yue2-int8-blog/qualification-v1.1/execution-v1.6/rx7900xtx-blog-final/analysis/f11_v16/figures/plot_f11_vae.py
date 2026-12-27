#!/usr/bin/env python3
"""F11 v1.6 round 3 — VAE figures 9, 10, 11 (from F04 v1.6 evidence).

Run after plot_f11_foundational.py and plot_f11_mechanistic.py:
  source /home/rocm/yue2-int8-blog-1.4/runtime-rocm101/activate_rocm101.sh
  cd F
  python3 analysis/f11_v16/figures/plot_f11_foundational.py
  python3 analysis/f11_v16/figures/plot_f11_mechanistic.py
  python3 analysis/f11_v16/figures/plot_f11_vae.py

Outputs: fig09/10/11 PNG (300 dpi) + SVG, chart_data CSVs, README_VAE_DATA.md,
and the merged FIGURES_MANIFEST.json (12 figures).  All numbers are read from
frozen F04 JSON/CSV evidence; no GPU work, no new measurement, no threshold change.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import statistics
import time
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from matplotlib.ticker import NullFormatter

HERE = Path(__file__).resolve().parent
F11 = HERE.parent
F = HERE.parents[2]
CD = F11 / "chart_data"
D4 = F / "analysis" / "f04_vae_v16"
DPI = 300


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_json(path):
    return json.loads(Path(path).read_text())


def read_csv(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def write_csv(path, fields, rows):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})


def utc_now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def rel(p):
    return Path(p).resolve().relative_to(F).as_posix()


def save_figure(fig, stem):
    png = HERE / (stem + ".png")
    svg = HERE / (stem + ".svg")
    fig.savefig(png, dpi=DPI, bbox_inches="tight", facecolor="white")
    fig.savefig(svg, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return png, svg


def png_dims(png):
    from PIL import Image
    with Image.open(png) as im:
        return im.size


def fnum(x):
    return float(x)


def sf(x, sig=3):
    """Compact number for figure annotations."""
    if x is None:
        return "n/a"
    if x == 0:
        return "0"
    ax = abs(x)
    if ax < 1e-3 or ax >= 1e4:
        return ("%." + str(sig) + "g") % x
    return ("%." + str(sig) + "g") % x


plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "svg.fonttype": "none",
})

# ------------------------------------------------------------------ FIG 9 data
# (metric_key, display label, operator, threshold key in thresholds_vs_V0)
NUM_METRICS = [
    ("max_abs_error", "max |error| (waveform)", "≤", "max_abs_error"),
    ("nrmse", "NRMSE", "≤", "nrmse"),
    ("snr_db", "SNR (dB)  [higher is better]", "≥", "snr_db_min"),
    ("multires_logmag_nrmse", "multires log-magnitude NRMSE", "≤", "multires_logmag_nrmse_max"),
    ("peak_relative_diff", "peak relative difference", "≤", "peak_relative_diff_max"),
    ("rms_relative_diff", "RMS relative difference", "≤", "rms_relative_diff_max"),
    ("silence_fraction_abs_diff", "silence fraction |Δ|", "≤", "silence_fraction_abs_diff_max"),
    ("clip_fraction_abs_diff", "clip fraction |Δ|", "≤", "clip_fraction_abs_diff_max"),
]


def metric_value(v, key):
    if key == "multires_logmag_nrmse":
        return float(v["multires"]["max_logmag_nrmse"])
    return float(v["metrics"][key])


def norm_ratio(value, th, op):
    if op == "≤":
        return value / th
    return th / value if value != 0 else float("inf")


def build_fig9_tables(numerics, boundary, f04_summary):
    th = numerics["tolerance"]["thresholds_vs_V0"]
    per_input = []
    for lid, v in numerics["per_latent"].items():
        row = {"latent_id": lid, "kind": v["kind"], "prompt_index": v["prompt_index"],
               "candidate_index": v["candidate_index"], "group": v.get("group", ""),
               "language": v.get("language", ""), "genre": v.get("genre", ""),
               "frames": v.get("frames", ""), "audio_seconds": v.get("audio_seconds", "")}
        ratios = {}
        for key, disp, op, thkey in NUM_METRICS:
            val = metric_value(v, key)
            ratio = norm_ratio(val, th[thkey], op)
            row[key] = val
            row["norm_" + key] = ratio
            ratios[key] = ratio
        worst_key = max(ratios, key=ratios.get)
        row["worst_normalized_ratio"] = ratios[worst_key]
        row["worst_metric"] = worst_key
        row["pass"] = bool(v["pass"])
        row["threshold_checks_failed"] = sum(1 for z in v["threshold_checks"].values() if not z)
        per_input.append(row)

    # worst margin per metric across all 51 inputs
    margins = []
    for key, disp, op, thkey in NUM_METRICS:
        vals = [metric_value(v, key) for v in numerics["per_latent"].values()]
        if op == "≥":
            worst = min(vals)
        else:
            worst = max(vals)
        # find id(s) achieving the worst
        worst_ids = [k for k, v in numerics["per_latent"].items()
                     if abs(metric_value(v, key) - worst) <= max(abs(worst), 1.0) * 1e-15]
        # preserve a single representative as in aggregate
        worst_id = worst_ids[0]
        if "aggregate_real" in numerics and key in numerics["aggregate_real"]:
            agg = numerics["aggregate_real"][key]
            if abs(float(agg["worst"]) - worst) <= max(abs(worst), 1.0) * 1e-15:
                worst_id = agg["latent"]
        ratio = norm_ratio(worst, th[thkey], op)
        margins.append({"metric": key, "label": disp, "operator": op,
                        "threshold": th[thkey], "worst_value": worst,
                        "worst_latent": worst_id, "normalized_worst": ratio,
                        "normalization": ("worst / limit" if op == "≤" else "limit / worst"),
                        "n_pass": sum(1 for r in per_input if r["pass"]),
                        "n_inputs": len(per_input),
                        "pass_all": bool(ratio <= 1.0)})
    margins.sort(key=lambda x: -x["normalized_worst"])

    # boundary table
    bnotes = {t["latent_id"]: t for t in boundary["tests"]}
    brows = []
    for lid, t in bnotes.items():
        v = numerics["per_latent"][lid]
        row = {"latent_id": lid, "frames": t["frames"], "audio_seconds": t["audio_seconds"],
               "tile_count": len(t["tile_input_lengths"]),
               "tile_input_lengths": ";".join(str(x) for x in t["tile_input_lengths"])}
        ratios = {}
        for key, disp, op, thkey in NUM_METRICS:
            val = metric_value(v, key); ratio = norm_ratio(val, th[thkey], op)
            row[key] = val; row["norm_" + key] = ratio; ratios[key] = ratio
        wk = max(ratios, key=ratios.get)
        row["worst_normalized_ratio"] = ratios[wk]; row["worst_metric"] = wk
        row["pass"] = bool(v["pass"]); row["pcm24_bit_equal"] = bool(v["pcm24"]["pcm24_bit_equal"])
        row["pcm24_mismatch_fraction"] = v["pcm24"]["pcm24_mismatch_fraction"]
        row["pcm24_max_abs_lsb24_diff"] = v["pcm24"]["pcm24_max_abs_lsb24_diff"]
        brows.append(row)

    pcmrows = []
    for lid, v in numerics["per_latent"].items():
        p = v["pcm24"]
        pcmrows.append({"latent_id": lid, "kind": v["kind"],
                        "pcm24_bit_equal": bool(p["pcm24_bit_equal"]),
                        "pcm24_mismatch_fraction": p["pcm24_mismatch_fraction"],
                        "pcm24_mismatch_samples": p["pcm24_mismatch_samples"],
                        "pcm24_total_values": p["pcm24_total_values"],
                        "pcm24_max_abs_int32_diff": p["pcm24_max_abs_int32_diff"],
                        "pcm24_max_abs_lsb24_diff": p["pcm24_max_abs_lsb24_diff"],
                        "bit_equal_float32": bool(v["metrics"].get("bit_equal_float32", False))})

    mf = [r["pcm24_mismatch_fraction"] for r in pcmrows]
    snr = [metric_value(v, "snr_db") for v in numerics["per_latent"].values()]
    wrow = margins[0]
    summary = [
        ("n_inputs", numerics["n_inputs"], "inputs", "48 real latents + 3 boundary (frames 1023/1024/1025)"),
        ("n_real", numerics["n_real"], "inputs", "24 prompts x c0,c1"),
        ("n_boundary", numerics["n_boundary"], "inputs", "prefix crops of B_p115_c1; core 1024, halo 16"),
        ("n_pass", numerics["n_pass"], "inputs", "all inherited thresholds pass (51/51)"),
        ("all_pass", str(numerics["all_pass"]).lower(), "bool", "VAE_NUMERICS verdict PASS"),
        ("pcm24_bit_equal_count", sum(1 for r in pcmrows if r["pcm24_bit_equal"]), "inputs", "0/51 bit-equal -> inherited pcm24 rule NOT satisfied"),
        ("fp32_bit_equal_count", sum(1 for r in pcmrows if r["bit_equal_float32"]), "inputs", "0/51 bit-equal FP32"),
        ("pcm24_mismatch_fraction_median", statistics.median(mf), "fraction", "all 51 inputs"),
        ("pcm24_mismatch_fraction_min", min(mf), "fraction", "all 51 inputs"),
        ("pcm24_mismatch_fraction_max", max(mf), "fraction", "all 51 inputs"),
        ("pcm24_max_abs_lsb24_diff_max", max(r["pcm24_max_abs_lsb24_diff"] for r in pcmrows), "LSB24", "all 51 inputs"),
        ("snr_db_min", min(snr), "dB", "worst SNR; threshold >= 80 dB"),
        ("snr_db_max", max(snr), "dB", "B_p114_c0"),
        ("worst_normalized_gate", wrow["normalized_worst"], "ratio", "worst/limit or limit/worst; <=1 means PASS"),
        ("worst_normalized_metric", wrow["metric"], "metric", "closest gate (SNR)"),
        ("worst_normalized_latent", wrow["worst_latent"], "latent_id", "min SNR"),
        ("boundary_all_pass", str(boundary["all_pass"]).lower(), "bool", "boundary 1023/1024/1025 all pass"),
        ("tolerance_sha256", numerics["tolerance"]["sha256"], "sha256", "inherited v1.4 vae_tolerance.json (unchanged)"),
        ("verdict_VAE_NUMERICS", f04_summary["verdicts"]["VAE_NUMERICS"], "verdict", "F04"),
        ("verdict_VAE_NUMERICAL_QUALIFICATION", f04_summary["verdicts"]["VAE_NUMERICAL_QUALIFICATION"], "verdict", "numeric PASS but PCM24 rule not cleanly satisfied"),
    ]

    # ---- write files
    per_fields = ["latent_id", "kind", "prompt_index", "candidate_index", "group", "language", "genre",
                  "frames", "audio_seconds"] + [k for k, *_ in NUM_METRICS] + ["norm_" + k for k, *_ in NUM_METRICS] +                  ["worst_normalized_ratio", "worst_metric", "pass", "threshold_checks_failed"]
    write_csv(CD / "fig09_numeric_per_input.csv", per_fields, per_input)

    margin_fields = ["metric", "label", "operator", "threshold", "worst_value", "worst_latent",
                     "normalized_worst", "normalization", "n_pass", "n_inputs", "pass_all"]
    write_csv(CD / "fig09_numeric_threshold_margins.csv", margin_fields, margins)

    bfields = ["latent_id", "frames", "audio_seconds", "tile_count", "tile_input_lengths"] +               [k for k, *_ in NUM_METRICS] + ["norm_" + k for k, *_ in NUM_METRICS] +               ["worst_normalized_ratio", "worst_metric", "pass", "pcm24_bit_equal",
               "pcm24_mismatch_fraction", "pcm24_max_abs_lsb24_diff"]
    write_csv(CD / "fig09_boundary_tests.csv", bfields, brows)

    pfields = ["latent_id", "kind", "pcm24_bit_equal", "pcm24_mismatch_fraction",
               "pcm24_mismatch_samples", "pcm24_total_values", "pcm24_max_abs_int32_diff",
               "pcm24_max_abs_lsb24_diff", "bit_equal_float32"]
    write_csv(CD / "fig09_pcm24_mismatch.csv", pfields, pcmrows)

    write_csv(CD / "fig09_summary.csv", ["quantity", "value", "unit", "note"],
              [{"quantity": a, "value": b, "unit": c, "note": d} for a, b, c, d in summary])

    js = {"n_inputs": numerics["n_inputs"], "n_real": numerics["n_real"], "n_boundary": numerics["n_boundary"],
          "n_pass": numerics["n_pass"], "all_pass": numerics["all_pass"],
          "pcm24_bit_equal_count": 0, "fp32_bit_equal_count": 0,
          "pcm24_mismatch_fraction_median": statistics.median(mf),
          "pcm24_mismatch_fraction_min": min(mf), "pcm24_mismatch_fraction_max": max(mf),
          "pcm24_max_abs_lsb24_diff_max": max(r["pcm24_max_abs_lsb24_diff"] for r in pcmrows),
          "snr_db_min": min(snr), "snr_db_max": max(snr),
          "worst_normalized_gate": wrow["normalized_worst"],
          "worst_normalized_metric": wrow["metric"], "worst_normalized_latent": wrow["worst_latent"],
          "tolerance_sha256": numerics["tolerance"]["sha256"],
          "verdicts": {"VAE_NUMERICS": f04_summary["verdicts"]["VAE_NUMERICS"],
                       "VAE_NUMERICAL_QUALIFICATION": f04_summary["verdicts"]["VAE_NUMERICAL_QUALIFICATION"]}}
    (CD / "fig09_summary.json").write_text(json.dumps(js, indent=2) + chr(10))
    return {"per_input": per_input, "margins": margins, "boundary": brows,
            "pcm24": pcmrows, "summary": summary, "js": js}


# ----------------------------------------------------------------- FIG 10 data
def build_fig10_tables(timing_raw, timing_summary, numerics, repeat, identity, f04_summary):
    meta = numerics["per_latent"]
    ids = sorted([k for k, v in meta.items() if v["kind"] == "real"],
                 key=lambda k: (int(meta[k]["prompt_index"]), int(meta[k]["candidate_index"])))
    rows = []
    for lid in ids:
        a = [float(r["gpu_decode_seconds"]) for r in timing_raw
             if r["variant"] == "V0" and r["latent_id"] == lid and r["phase"] == "steady" and r["kind"] == "real"]
        b = [float(r["gpu_decode_seconds"]) for r in timing_raw
             if r["variant"] == "V1" and r["latent_id"] == lid and r["phase"] == "steady" and r["kind"] == "real"]
        ca = [float(r["gpu_decode_seconds"]) for r in timing_raw
              if r["variant"] == "V0" and r["latent_id"] == lid and r["phase"] == "cold" and r["kind"] == "real"]
        cb = [float(r["gpu_decode_seconds"]) for r in timing_raw
              if r["variant"] == "V1" and r["latent_id"] == lid and r["phase"] == "cold" and r["kind"] == "real"]
        m = meta[lid]
        src_a = next((r["source"] for r in timing_raw if r["variant"] == "V0" and r["latent_id"] == lid and r["phase"] == "steady"), "")
        src_b = next((r["source"] for r in timing_raw if r["variant"] == "V1" and r["latent_id"] == lid and r["phase"] == "steady"), "")
        v0 = statistics.median(a); v1 = statistics.median(b)
        rows.append({
            "latent_id": lid, "prompt_index": m["prompt_index"], "candidate_index": m["candidate_index"],
            "group": m.get("group", ""), "language": m.get("language", ""), "genre": m.get("genre", ""),
            "frames": m.get("frames", ""), "audio_seconds": m.get("audio_seconds", ""),
            "v0_steady_n": len(a), "v0_steady_min_s": min(a), "v0_steady_max_s": max(a),
            "v1_steady_n": len(b), "v1_steady_min_s": min(b), "v1_steady_max_s": max(b),
            "v0_median_s": v0, "v1_median_s": v1,
            "speedup_v0_over_v1": v0 / v1,
            "v0_first_call_s": ca[0] if ca else "", "v1_first_call_s": cb[0] if cb else "",
            "cold_speedup_v0_over_v1": (ca[0] / cb[0]) if ca and cb else "",
            "v0_cold_over_steady": (ca[0] / v0) if ca else "",
            "v1_cold_over_steady": (cb[0] / v1) if cb else "",
            "v0_source": src_a, "v1_source": src_b,
        })

    f10 = ["latent_id", "prompt_index", "candidate_index", "group", "language", "genre",
           "frames", "audio_seconds", "v0_steady_n", "v0_steady_min_s", "v0_steady_max_s",
           "v1_steady_n", "v1_steady_min_s", "v1_steady_max_s", "v0_median_s", "v1_median_s",
           "speedup_v0_over_v1", "v0_first_call_s", "v1_first_call_s", "cold_speedup_v0_over_v1",
           "v0_cold_over_steady", "v1_cold_over_steady", "v0_source", "v1_source"]
    write_csv(CD / "fig10_timing_per_latent.csv", f10, rows)

    v0sum = sum(r["v0_median_s"] for r in rows); v1sum = sum(r["v1_median_s"] for r in rows)
    sp = np.array([r["speedup_v0_over_v1"] for r in rows], dtype=float)
    audio = sum(float(meta[i]["audio_seconds"]) for i in ids)
    c0 = sum(float(r["v0_first_call_s"]) for r in rows); c1 = sum(float(r["v1_first_call_s"]) for r in rows)
    v0cold = [float(r["v0_first_call_s"]) for r in rows]; v1cold = [float(r["v1_first_call_s"]) for r in rows]
    v0m = [r["v0_median_s"] for r in rows]; v1m = [r["v1_median_s"] for r in rows]

    summary_rows = [
        ("n_real_latents", len(rows), "latents", "24 prompts x 2 candidates; boundary excluded from timing totals"),
        ("audio_seconds_total", audio, "s", "sum audio_seconds of 48 real latents"),
        ("v0_sum_median_s", v0sum, "s", "sum of per-latent steady medians"),
        ("v1_sum_median_s", v1sum, "s", "sum of per-latent steady medians"),
        ("speedup_ratio_of_sums", v0sum / v1sum, "x", "sum(V0 medians)/sum(V1 medians) = 14.60x"),
        ("speedup_paired_median", float(statistics.median(sp)), "x", "median of per-latent V0_median/V1_median"),
        ("speedup_paired_mean", float(np.mean(sp)), "x", "mean of per-latent ratios"),
        ("speedup_paired_min", float(np.min(sp)), "x", "min per-latent ratio"),
        ("speedup_paired_max", float(np.max(sp)), "x", "max per-latent ratio"),
        ("v0_min_median_s", min(v0m), "s", "min per-latent steady median"),
        ("v0_max_median_s", max(v0m), "s", "max per-latent steady median"),
        ("v1_min_median_s", min(v1m), "s", "min per-latent steady median"),
        ("v1_max_median_s", max(v1m), "s", "max per-latent steady median"),
        ("v0_sum_first_call_s", c0, "s", "sum of 48 first-call (cold) times"),
        ("v1_sum_first_call_s", c1, "s", "sum of 48 first-call (cold) times"),
        ("cold_speedup_ratio_of_sums", c0 / c1, "x", "first-call sums V0/V1"),
        ("v0_cold_min_s", min(v0cold), "s", ""), ("v0_cold_max_s", max(v0cold), "s", ""),
        ("v1_cold_min_s", min(v1cold), "s", ""), ("v1_cold_max_s", max(v1cold), "s", ""),
        ("v0_steady_n_range", "%d-%d" % (min(r["v0_steady_n"] for r in rows), max(r["v0_steady_n"] for r in rows)), "calls", "per-latent steady samples"),
        ("v1_steady_n_range", "%d-%d" % (min(r["v1_steady_n"] for r in rows), max(r["v1_steady_n"] for r in rows)), "calls", "per-latent steady samples"),
        ("verdict_VAE_REPEATABILITY", f04_summary["verdicts"]["VAE_REPEATABILITY"], "verdict", "F04"),
    ]
    write_csv(CD / "fig10_timing_summary.csv", ["quantity", "value", "unit", "note"],
              [{"quantity": a, "value": b, "unit": c, "note": d} for a, b, c, d in summary_rows])

    # boundary timing
    bsum = timing_summary["boundary"]
    brows = []
    for lid in ("boundary_1023", "boundary_1024", "boundary_1025"):
        b = bsum[lid]
        m = numerics["per_latent"][lid]
        brows.append({"latent_id": lid, "frames": b["frames"], "audio_seconds": m.get("audio_seconds", ""),
                      "v0_median_s": b["v0_median"], "v1_median_s": b["v1_median"],
                      "speedup": b["v0_median"] / b["v1_median"],
                      "v0_first_call_s": b["v0_first_call"], "v1_first_call_s": b["v1_first_call"],
                      "cold_speedup": b["v0_first_call"] / b["v1_first_call"]})
    write_csv(CD / "fig10_timing_boundary.csv",
              ["latent_id", "frames", "audio_seconds", "v0_median_s", "v1_median_s", "speedup",
               "v0_first_call_s", "v1_first_call_s", "cold_speedup"], brows)

    # repeatability checks
    v1 = repeat["v1"]; v0 = repeat["v0"]
    rr = []

    def add(cid, label, num=None, den=None, val=None, status="PASS", note=""):
        rr.append({"check_id": cid, "check": label,
                   "numerator": "" if num is None else num,
                   "denominator": "" if den is None else den,
                   "value": "" if val is None else val,
                   "pct": (100.0 * num / den) if num is not None and den else "",
                   "status": status, "note": note})

    add("v1_start1_reps_bit_equal", "V1 start1 within-rep bit-equal", v1["start1_reps_bit_equal"], v1["n"])
    add("v1_start2_reps_bit_equal", "V1 start2 within-rep bit-equal", v1["start2_reps_bit_equal"], v1["n"])
    add("v1_cross_process_equal", "V1 cross-process equal", v1["cross_process_equal"], v1["n"])
    add("v1_all_5_steady_equal", "V1 all 5 steady equal", v1["all_5_steady_equal"], v1["n"])
    add("v1_cold_equals_steady_start1", "V1 cold == steady start1", v1["cold_equals_steady_start1"], v1["n"])
    add("v0_start1_within_reps_equal", "V0 start1 within-rep equal", v0["start1_within_reps_equal"], v0["start1_n"])
    add("v0_anchors_v15_2proc_5steady_equal", "V0 v1.5 anchors 2-proc x 5 steady equal", v0["anchors_v15_2proc_5steady_equal"], v0["anchor_n"])
    add("v0_boundary_plus_repeat6_cross_process_equal", "V0 boundary + repeat6 cross-process equal", v0["boundary_plus_repeat6_v16_cross_process_equal"], v0["subset_n"])
    add("v0_new40_with_ge5_steady", "V0 new40 with >=5 steady", v0["new40_with_ge5_steady"], v0["new40_n"])
    add("v0_two_process_inputs", "V0 two-process coverage", v0["two_process_inputs"], v0["n"], status="PASS_WITH_DEVIATION")
    add("v0_single_process_inputs", "V0 single-process inputs", v0["single_process_inputs"], v0["n"], status="DEVIATION")
    add("v0_passed_5_steady_all_inputs", "V0 all inputs have >=5 steady", val=str(repeat.get("passed_5_steady_all_inputs_v0")).lower())
    add("v0_passed_two_process_all_inputs", "V0 all inputs two-process", val=str(repeat.get("passed_two_process_all_inputs_v0")).lower(), status="NOT_CLEAN")
    # put percent column for coverage; for boolean rows pct blank.  Fill explicit pct for coverage rows.

    write_csv(CD / "fig10_repeatability_summary.csv",
              ["check_id", "check", "numerator", "denominator", "value", "pct", "status", "note"], rr)

    two = set(repeat.get("v0_two_process_ids", []))
    rinputs = []
    for lid in sorted(meta, key=lambda k: (int(meta[k]["prompt_index"]) if isinstance(meta[k].get("prompt_index"), int) else 999,
                                            str(meta[k].get("candidate_index", "")))):
        m = meta[lid]
        rinputs.append({"latent_id": lid, "kind": m["kind"],
                        "prompt_index": m.get("prompt_index", ""), "candidate_index": m.get("candidate_index", ""),
                        "v0_two_process": str(lid in two).lower(),
                        "v0_steady_count": sum(1 for r in timing_raw if r["variant"] == "V0" and r["latent_id"] == lid and r["phase"] == "steady"),
                        "v1_steady_count": sum(1 for r in timing_raw if r["variant"] == "V1" and r["latent_id"] == lid and r["phase"] == "steady")})
    write_csv(CD / "fig10_repeatability_inputs.csv",
              ["latent_id", "kind", "prompt_index", "candidate_index", "v0_two_process", "v0_steady_count", "v1_steady_count"], rinputs)

    js = {
        "n_real_latents": len(rows), "audio_seconds_total": audio,
        "v0_sum_median_s": v0sum, "v1_sum_median_s": v1sum,
        "speedup_ratio_of_sums": v0sum / v1sum,
        "speedup_paired_median": float(statistics.median(sp)),
        "speedup_paired_mean": float(np.mean(sp)),
        "speedup_paired_min": float(np.min(sp)), "speedup_paired_max": float(np.max(sp)),
        "v0_sum_first_call_s": c0, "v1_sum_first_call_s": c1,
        "cold_speedup_ratio_of_sums": c0 / c1,
        "boundary": brows, "repeatability": rr,
    }
    (CD / "fig10_timing_summary.json").write_text(json.dumps(js, indent=2) + chr(10))
    return {"rows": rows, "summary": summary_rows, "boundary": brows, "repeat": rr,
            "repeat_inputs": rinputs, "js": js}


# ----------------------------------------------------------------- FIG 11 data
def build_fig11_tables(quality, f04_summary, identity):
    cr = quality["candidate_rows"]
    fields = ["slot", "prompt_index", "candidate_index", "language", "genre", "group",
              "native_v0_per_pct", "native_v1_per_pct", "native_delta_pp", "native_abs_delta_pp",
              "native_worse", "fallback_v0_per_pct", "fallback_v1_per_pct", "fallback_delta_pp",
              "fallback_abs_delta_pp", "fallback_worse",
              "native_text_same", "fallback_text_same",
              "native_v0_trunc", "native_v1_trunc", "native_v0_empty", "native_v1_empty",
              "fallback_v0_trunc", "fallback_v1_trunc", "fallback_v0_empty", "fallback_v1_empty",
              "native_v0_repeat_range_pp", "native_v1_repeat_range_pp",
              "fallback_v0_repeat_range_pp", "fallback_v1_repeat_range_pp",
              "songbench_v0", "songbench_v1", "songbench_delta",
              "mulan_v0", "mulan_v1", "mulan_delta",
              "allmusiccaps_v0", "allmusiccaps_v1", "allmusiccaps_delta",
              "songbench_delta_raw", "mulan_delta_raw", "allmusiccaps_delta_raw"]
    crows = []
    for r in cr:
        nd = (float(r["native_v0_per"]) - float(r["native_v1_per"])) * 100.0
        fd = (float(r["fallback_v0_per"]) - float(r["fallback_v1_per"])) * 100.0
        d = {k: r.get(k, "") for k in fields}
        d.update({k: r.get(k) for k in fields if k in r})
        d["native_v0_per_pct"] = float(r["native_v0_per"]) * 100.0
        d["native_v1_per_pct"] = float(r["native_v1_per"]) * 100.0
        d["native_delta_pp"] = nd; d["native_abs_delta_pp"] = abs(nd); d["native_worse"] = nd > 0
        d["fallback_v0_per_pct"] = float(r["fallback_v0_per"]) * 100.0
        d["fallback_v1_per_pct"] = float(r["fallback_v1_per"]) * 100.0
        d["fallback_delta_pp"] = fd; d["fallback_abs_delta_pp"] = abs(fd); d["fallback_worse"] = fd > 0
        d["songbench_delta"] = float(r["songbench_delta"])
        d["mulan_delta"] = float(r["mulan_delta"])
        d["allmusiccaps_delta"] = float(r["allmusiccaps_delta"])
        d["songbench_delta_raw"] = float(r["songbench_v0"]) - float(r["songbench_v1"])
        d["mulan_delta_raw"] = float(r["mulan_v0"]) - float(r["mulan_v1"])
        d["allmusiccaps_delta_raw"] = float(r["allmusiccaps_v0"]) - float(r["allmusiccaps_v1"])
        crows.append(d)
    write_csv(CD / "fig11_quality_candidate_deltas.csv", fields, crows)

    # winner stability, one row per evaluator x prompt
    pr = quality["prompt_results"]
    slot_by_pc = {(x["prompt_index"], x["candidate_index"]): x["slot"] for x in cr}
    ws = []
    for k in sorted(pr, key=lambda z: int(z)):
        p = pr[k]; pi = int(p["prompt_index"])
        for ev in ("native", "fallback"):
            w0 = int(p["winners"][ev]["V0"]); w1 = int(p["winners"][ev]["V1"])
            noise = 0.0
            for x in cr:
                if int(x["prompt_index"]) == pi:
                    noise = max(noise, float(x.get(ev + "_v0_repeat_range_pp", 0) or 0),
                                float(x.get(ev + "_v1_repeat_range_pp", 0) or 0))
            m0 = float(p["winner_margin_pp"][ev]["V0"]); m1 = float(p["winner_margin_pp"][ev]["V1"])
            flip = bool(p["winner_flip"][ev])
            ws.append({"evaluator": ev, "prompt_index": pi, "group": p.get("group", ""),
                       "lang": p.get("lang", ""), "genre": p.get("genre", ""),
                       "v0_winner_index": w0, "v1_winner_index": w1,
                       "v0_winner_slot": slot_by_pc.get((pi, w0), ""),
                       "v1_winner_slot": slot_by_pc.get((pi, w1), ""),
                       "winner_flip": flip, "v0_margin_pp": m0, "v1_margin_pp": m1,
                       "delta_margin_pp": m1 - m0, "noise_max_pp": noise,
                       "flip_beyond_noise": bool(flip and noise == 0)})
    wfields = ["evaluator", "prompt_index", "group", "lang", "genre", "v0_winner_index", "v1_winner_index",
               "v0_winner_slot", "v1_winner_slot", "winner_flip", "v0_margin_pp", "v1_margin_pp",
               "delta_margin_pp", "noise_max_pp", "flip_beyond_noise"]
    write_csv(CD / "fig11_winner_stability.csv", wfields, ws)
    write_csv(CD / "fig11_winner_flips.csv", wfields, [x for x in ws if x["winner_flip"]])

    # metric deltas summary
    mets = [("songbench", "SongBench Global Avg (0–10)"), ("mulan", "MuQ-MuLan (0–1)"), ("allmusiccaps", "AllMusicCaps (0–1)")]
    mrows = []
    for mk, label in mets:
        arr = np.array([float(x[mk + "_delta"]) for x in crows], dtype=float)
        mrows.append({"metric": mk, "metric_label": label, "n": len(arr),
                      "mean_delta": float(np.mean(arr)), "median_delta": float(np.median(arr)),
                      "min_delta": float(np.min(arr)), "max_delta": float(np.max(arr)),
                      "abs_gt_0.01_count": int(np.sum(np.abs(arr) > 0.01)),
                      "v0_higher_count": int(np.sum(arr > 0))})
    write_csv(CD / "fig11_metric_deltas.csv",
              ["metric", "metric_label", "n", "mean_delta", "median_delta", "min_delta", "max_delta",
               "abs_gt_0.01_count", "v0_higher_count"], mrows)

    # truncation changes
    trrows = []
    for ev in ("native", "fallback"):
        for x in cr:
            v0t = int(x.get(ev + "_v0_trunc", 0) or 0); v1t = int(x.get(ev + "_v1_trunc", 0) or 0)
            if v0t > 0 and v1t == 0:
                kind = "new_on_V0"
            elif v0t == 0 and v1t > 0:
                kind = "resolved_on_V0"
            else:
                continue
            trrows.append({"evaluator": ev, "slot": x["slot"], "prompt_index": x["prompt_index"],
                           "candidate_index": x["candidate_index"], "group": x.get("group", ""),
                           "change_kind": kind, "v0_trunc": v0t, "v1_trunc": v1t})
    write_csv(CD / "fig11_truncation_changes.csv",
              ["evaluator", "slot", "prompt_index", "candidate_index", "group", "change_kind", "v0_trunc", "v1_trunc"], trrows)

    native_d = np.array([x["native_delta_pp"] for x in crows], dtype=float)
    fb_d = np.array([x["fallback_delta_pp"] for x in crows], dtype=float)
    def stats(arr):
        return {"mean": float(np.mean(arr)), "median": float(np.median(arr)), "min": float(np.min(arr)),
                "max": float(np.max(arr)), "abs_gt_1": int(np.sum(np.abs(arr) > 1)),
                "abs_gt_5": int(np.sum(np.abs(arr) > 5)), "v0_worse": int(np.sum(arr > 0))}
    ns = stats(native_d); fbs = stats(fb_d)
    # identity
    idc = identity
    sm = f04_summary
    summary_rows = [
        ("n_prompts", quality["n_prompts"], "prompts", "24 prompts x c0,c1 x V0,V1"),
        ("n_candidates", quality["n_candidates"], "candidates", ""),
        ("n_arms", quality["n_candidates"] * 2, "arms", "96/96 complete; all evaluators and 4 metrics"),
        ("verdict_VAE_COMPLETE_PAIRING", sm["verdicts"]["VAE_COMPLETE_PAIRING"], "verdict", "F04"),
        ("verdict_VAE_WINNER_STABILITY", sm["verdicts"]["VAE_WINNER_STABILITY"], "verdict", "F04"),
        ("verdict_VAE_NUMERICAL_QUALIFICATION", sm["verdicts"]["VAE_NUMERICAL_QUALIFICATION"], "verdict", "numeric PASS but PCM24 rule not satisfied"),
        ("native_flips", quality["flips_native"], "prompts", "prompt 12 (c0 -> c1)"),
        ("fallback_flips", quality["flips_fallback"], "prompts", "71,75,103,105,114,149"),
        ("native_flip_count", len(quality["flips_native"]), "prompts", "of 24"),
        ("fallback_flip_count", len(quality["flips_fallback"]), "prompts", "of 24"),
        ("native_delta_mean_pp", ns["mean"], "pp", "V0 minus V1 per candidate"),
        ("native_delta_median_pp", ns["median"], "pp", ""),
        ("native_delta_min_pp", ns["min"], "pp", ""),
        ("native_delta_max_pp", ns["max"], "pp", ""),
        ("native_abs_gt_1pp_count", ns["abs_gt_1"], "candidates", "of 48"),
        ("native_abs_gt_5pp_count", ns["abs_gt_5"], "candidates", "of 48"),
        ("native_v0_worse_count", ns["v0_worse"], "candidates", "of 48"),
        ("fallback_delta_mean_pp", fbs["mean"], "pp", "V0 minus V1 per candidate"),
        ("fallback_delta_median_pp", fbs["median"], "pp", ""),
        ("fallback_delta_min_pp", fbs["min"], "pp", ""),
        ("fallback_delta_max_pp", fbs["max"], "pp", ""),
        ("fallback_abs_gt_1pp_count", fbs["abs_gt_1"], "candidates", "of 48"),
        ("fallback_abs_gt_5pp_count", fbs["abs_gt_5"], "candidates", "of 48"),
        ("fallback_v0_worse_count", fbs["v0_worse"], "candidates", "of 48"),
        ("native_text_changed_count", sum(1 for x in cr if not x["native_text_same"]), "candidates", "of 48"),
        ("fallback_text_changed_count", sum(1 for x in cr if not x["fallback_text_same"]), "candidates", "of 48"),
        ("native_v0_any_trunc_arms", sum(1 for x in cr if x["native_v0_trunc"] > 0), "arms", ""),
        ("native_v1_any_trunc_arms", sum(1 for x in cr if x["native_v1_trunc"] > 0), "arms", ""),
        ("fallback_v0_any_trunc_arms", sum(1 for x in cr if x["fallback_v0_trunc"] > 0), "arms", ""),
        ("fallback_v1_any_trunc_arms", sum(1 for x in cr if x["fallback_v1_trunc"] > 0), "arms", ""),
        ("native_v0_any_empty_arms", sum(1 for x in cr if x["native_v0_empty"] > 0), "arms", ""),
        ("native_v1_any_empty_arms", sum(1 for x in cr if x["native_v1_empty"] > 0), "arms", ""),
        ("fallback_v0_any_empty_arms", sum(1 for x in cr if x["fallback_v0_empty"] > 0), "arms", ""),
        ("fallback_v1_any_empty_arms", sum(1 for x in cr if x["fallback_v1_empty"] > 0), "arms", ""),
        ("new_trunc_native", "B_p012_c1", "slot", "new on V0; 4/4 repeats"),
        ("new_trunc_fallback", "B_p071_c0", "slot", "new on V0; 4/4 repeats"),
        ("resolved_trunc_fallback", "B_p105_c0;B_p164_c0", "slots", "resolved on V0"),
        ("self_repeat_range_max_pp", max([float(x.get("native_v0_repeat_range_pp", 0) or 0) for x in cr] +
                                           [float(x.get("native_v1_repeat_range_pp", 0) or 0) for x in cr] +
                                           [float(x.get("fallback_v0_repeat_range_pp", 0) or 0) for x in cr] +
                                           [float(x.get("fallback_v1_repeat_range_pp", 0) or 0) for x in cr]), "pp", "within-arm 4 ASR repeats"),
        ("v1_identity_formal_real_n", idc.get("formal_real_n"), "candidates", "V1 equals v1.4 formal audio"),
        ("v1_identity_interleaved_fp32_equal", idc.get("interleaved_fp32_equal"), "candidates", "48/48"),
        ("v1_identity_flac_pcm24_mismatches", len(idc.get("flac_pcm24_mismatch", [])), "candidates", "0"),
        ("v1_identity_pass", str(idc.get("pass")).lower(), "bool", ""),
    ]
    sw = [{"quantity": a if not isinstance(a, list) else ";".join(map(str, a)), "value": b, "unit": c, "note": d} for a, b, c, d in summary_rows]
    write_csv(CD / "fig11_quality_summary.csv", ["quantity", "value", "unit", "note"], sw)

    js = {"n_prompts": quality["n_prompts"], "n_candidates": quality["n_candidates"], "n_arms": quality["n_candidates"] * 2,
          "native_flips": quality["flips_native"], "fallback_flips": quality["flips_fallback"],
          "native_stats": ns, "fallback_stats": fbs,
          "metric_deltas": mrows, "identity": idc,
          "verdicts": {k: sm["verdicts"][k] for k in ("VAE_COMPLETE_PAIRING", "VAE_WINNER_STABILITY", "VAE_NUMERICAL_QUALIFICATION")}}
    (CD / "fig11_quality_summary.json").write_text(json.dumps(js, indent=2) + chr(10))
    return {"crows": crows, "winner": ws, "flips": [x for x in ws if x["winner_flip"]],
            "metrics": mrows, "trunc": trrows, "summary": sw, "js": js}


# ------------------------------------------------------------------ FIG 9 plot
def plot_fig09(d):
    margins = d["margins"]; per = d["per_input"]; brows = d["boundary"]
    fig = plt.figure(figsize=(16.6, 11.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.45, 1.0], hspace=0.50, wspace=0.30,
                          top=0.825, bottom=0.085, left=0.225, right=0.985)
    axA = fig.add_subplot(gs[0, :])
    axB = fig.add_subplot(gs[1, 0])
    axC = fig.add_subplot(gs[1, 1])

    fig.text(0.008, 0.988,
             "Figure 9 — VAE numerics: V1 vs V0 on the same latent bytes against inherited thresholds — 51/51 PASS",
             ha="left", va="top", fontsize=16.5, fontweight="bold")
    fig.text(0.008, 0.947,
             "n=51 inputs = 48 real latents (24 prompts x c0,c1) + 3 boundary cases (frames 1023 / 1024 / 1025). "
             "Thresholds identical to v1.4 vae_tolerance.json (sha256 87a29d…; unchanged): every gate passes 51/51. "
             "VAE_NUMERICS = PASS. But VAE_NUMERICAL_QUALIFICATION = NOT_CLEAN: PCM24 is not bit-identical (0/51) → inherited pcm24_rule not satisfied (and winner flips, fig11).",
             ha="left", va="top", fontsize=8.9)

    # ---- (a) worst normalized margin per metric
    xmin = 1e-5
    for i, r in enumerate(margins):
        val = r["normalized_worst"]
        col = "#C44E52" if val >= 0.7 else ("#DD8452" if val >= 0.3 else ("#4C72B0" if val >= 0.01 else "#9DBBD9"))
        bx = max(val - xmin, xmin * 0.001)
        axA.barh(i, bx, left=xmin, height=0.62, color=col, alpha=0.88)
        if val > xmin:
            axA.plot([val], [i], marker="o", ms=4.5, color=col, zorder=3)
    axA.set_xscale("log")
    axA.set_xlim(xmin, 1e6)
    axA.set_xticks([1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0])
    axA.set_xticklabels(["1e-5", "1e-4", "1e-3", "1e-2", "1e-1", "1"])
    axA.axvline(1.0, color="#222222", ls="--", lw=1.4)
    axA.set_yticks(range(len(margins)))
    axA.set_yticklabels([r["label"] for r in margins], fontsize=8.3)
    axA.invert_yaxis()
    axA.set_xlabel("normalized worst margin:  worst / limit (≤ gates)  or  limit / worst (SNR ≥ 80 dB)   ·   ≤ 1 = PASS   ·   dashed vertical = limit 1.0")
    axA.set_title("(a) Worst observed value vs inherited limit — all 51 inputs pass; closest gate is SNR (0.733 of its limit)",
                  loc="left", fontsize=12.0)
    axA.grid(axis="x", alpha=0.22)

    for i, r in enumerate(margins):
        w = r["worst_value"]; th = r["threshold"]; op = r["operator"]; rid = r["worst_latent"]; rat = r["normalized_worst"]
        if w == 0:
            txt = "0 exactly  ·  %s  ·  worst input %s" % (r["metric"], rid)
        elif op == "≥":
            txt = "%s of limit  ·  %s dB ≥ %s  ·  %s" % (sf(rat), sf(w), sf(th), rid)
        else:
            txt = "%s of limit  ·  %s ≤ %s  ·  %s" % (sf(rat), sf(w), sf(th), rid)
        axA.text(1.5, i, txt, ha="left", va="center", fontsize=7.7, color="#222222")
    # ---- (b) per-input SNR, sorted
    snr = sorted([(r["snr_db"], r["latent_id"], r["kind"]) for r in per], key=lambda z: z[0])
    xs = np.arange(len(snr)); ys = [z[0] for z in snr]
    bcol = ["#DD8452" if z[2] == "boundary" else "#4C72B0" for z in snr]
    axB.bar(xs, ys, color=bcol, alpha=0.86, width=0.9)
    axB.axhline(80.0, color="#222222", ls="--", lw=1.4)
    axB.text(0.5, 82.0, "threshold 80 dB", fontsize=7.8, va="bottom", ha="left")
    axB.set_ylim(0, 130)
    axB.set_xlim(-0.8, len(snr) - 0.2)
    axB.set_xticks([0, 25, 50])
    axB.set_xticklabels(["min 109.11 dB\nB_p092_c1", "rank 26", "max 122.11 dB\nB_p114_c0"])
    axB.set_ylabel("SNR (dB)")
    axB.set_title("(b) Per-input SNR — the limiting gate for all 51 inputs", loc="left", fontsize=11.8)
    axB.grid(axis="y", alpha=0.25)
    from matplotlib.patches import Patch
    axB.legend(handles=[Patch(facecolor="#4C72B0", label="real (n=48)"), Patch(facecolor="#DD8452", label="boundary (n=3)")],
               loc="lower right", fontsize=7.5, framealpha=0.95)
    axB.annotate("worst 109.11 dB (B_p092_c1)", xy=(0, 109.11), xytext=(7, 121.5),
                 fontsize=7.8, color="#222222", arrowprops=dict(arrowstyle="->", lw=1.1))
    axB.text(0.99, 0.97,
             "all 51 inputs: limiting gate = SNR\nnext-closest gate: max_abs_error 0.382 of limit\n"
             "SNR range 109.11–122.11 dB; 80 dB min",
             transform=axB.transAxes, ha="right", va="top", fontsize=7.2,
             bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#bbbbbb", alpha=0.9))

    # ---- (c) boundary table + bit-level equality (text block)
    axC.axis("off")
    axC.set_title("(c) Boundary tests and bit-level equality", loc="left", fontsize=11.8)
    lines = []
    lines.append("Boundary prefix crops of B_p115_c1 (core 1024, halo 16) — all 8 gates PASS")
    lines.append("frames  tile(s)      audio_s   max_abs     NRMSE       SNR_dB   norm   pass")
    for b in brows:
        lines.append("%-6d  %-11s  %6.2f  %9.3e  %9.3e  %7.2f  %5.3f  PASS" % (
            int(b["frames"]), "[" + b["tile_input_lengths"].replace(";", ",") + "]", float(b["audio_seconds"]),
            float(b["max_abs_error"]), float(b["nrmse"]), float(b["snr_db"]),
            float(b["worst_normalized_ratio"])))
    lines.append("")
    lines.append("Bit-level V1 vs V0 on identical latent bytes:")
    lines.append("  PCM24 bit-equal 0/51   ·   FP32 bit-equal 0/51")
    lines.append("  PCM24 mismatch fraction: median 0.651  (range 0.457–0.742)")
    lines.append("  max |LSB24| diff = 1600   ·   boundary PCM24 bit-equal 0/3")
    lines.append("")
    lines.append("VAE_NUMERICS = PASS (51/51; shape, finite, 8 numeric gates)")
    lines.append("VAE_NUMERICAL_QUALIFICATION = NOT_CLEAN:")
    lines.append("  inherited pcm24_rule not satisfied (0/51 PCM24 bit-equal;")
    lines.append("  native winner flip + new 4/4 truncation B_p012_c1 — fig11).")
    axC.text(0.0, 0.97, "\n".join(lines), transform=axC.transAxes, ha="left", va="top",
             family="DejaVu Sans Mono", fontsize=7.35, linespacing=1.46, color="#222222")

    fig.text(0.008, 0.012,
             "Sources: F/analysis/f04_vae_v16/VAE_NUMERICS_V16.json (n=51; tolerance.sha256 87a29d…), VAE_BOUNDARY_TESTS_V16.json, V16_F04_SUMMARY.json, V16_F04_VAE_REPORT.md. "
             "Evaluator: deterministic VAE comparison (V1 vs V0 on identical latent bytes; V0=default MIOpen find, V1=fast-path VAE) — no LLM/ASR evaluator involved; n=51 inputs; fixed thresholds.\n"
             "Caveat: numeric thresholds PASS does NOT equal a clean VAE qualification: PCM24 is not bit-identical (0/51) and the pcm24_rule is not satisfied; multires scalar uses max over nfft 256/1024/4096; threshold checks include shape/finite. "
             "Thresholds are inherited verbatim from v1.4 (sha256 87a29db336fdf9ff64fa7aa378e602582d808b8f6a863f0cfbd19b7045563cc7); no relaxation.",
             fontsize=7.1, ha="left", va="bottom")
    return save_figure(fig, "fig09_vae_numerics_thresholds")


# ----------------------------------------------------------------- FIG 10 plot
def plot_fig10(d):
    rows = d["rows"]; js = d["js"]; rep = {x["check_id"]: x for x in d["repeat"]}
    fig = plt.figure(figsize=(16.0, 11.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.0], hspace=0.46, wspace=0.27,
                          top=0.81, bottom=0.09, left=0.07, right=0.985)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[1, 0])
    ax4 = fig.add_subplot(gs[1, 1])

    fig.text(0.008, 0.988,
             "Figure 10 — VAE timing and repeatability: V1 fast path vs V0 default on 48 real latents (14.60× steady-state speedup)",
             ha="left", va="top", fontsize=16.5, fontweight="bold")
    fig.text(0.008, 0.947,
             "n=48 real latents (24 prompts × c0,c1; audio total 10,688.7 s); per-latent steady median over 5–6 calls. V0 1,644.7 s vs V1 112.6 s → 14.60× ratio of sums; per-latent speedup 14.41–15.25×, median 14.59×.\n"
             "First-call (cold) sums: V0 3,529.3 s → V1 156.2 s. Boundary 1023/1024/1025: 6.17/6.16/6.26 s → 0.414/0.415/0.432 s. VAE_REPEATABILITY = PASS_WITH_DEVIATION (V0 two-process coverage 17/51).",
             ha="left", va="top", fontsize=8.8)

    # ---- (a) per-latent V0 vs V1 medians
    groups = sorted(set(r["group"] for r in rows))
    from matplotlib.colors import to_hex
    cmap = ["#4C72B0", "#DD8452", "#55A868", "#8172B3"]
    gcolor = {g: cmap[i % len(cmap)] for i, g in enumerate(groups)}
    for g in groups:
        gr = [r for r in rows if r["group"] == g]
        ax1.scatter([r["v1_median_s"] for r in gr], [r["v0_median_s"] for r in gr], s=27,
                    color=gcolor[g], alpha=0.88, edgecolor="white", linewidth=0.4,
                    label="%s (n=%d)" % (g, len(gr)), zorder=3)
    ratio = js["speedup_ratio_of_sums"]
    xx = np.array([0.62, 4.4])
    ax1.plot(xx, xx * ratio, ls="--", color="#333333", lw=1.3, label="ratio-of-sums %.2f×" % ratio)
    ax1.set_xscale("log"); ax1.set_yscale("log")
    ax1.set_xlim(0.62, 4.4); ax1.set_ylim(8, 70)
    ax1.set_xticks([0.7, 1, 2, 4]); ax1.set_xticklabels(["0.7", "1", "2", "4"])
    ax1.set_yticks([10, 20, 40, 60]); ax1.set_yticklabels(["10", "20", "40", "60"])
    ax1.xaxis.set_minor_formatter(NullFormatter())
    ax1.yaxis.set_minor_formatter(NullFormatter())
    ax1.set_xlabel("V1 steady median per latent (s, log scale)")
    ax1.set_ylabel("V0 steady median per latent (s, log scale)")
    ax1.set_title("(a) Per-latent steady median time — V0 vs V1 (n=48)", loc="left", fontsize=11.8)
    ax1.grid(which="both", alpha=0.22)
    ax1.legend(loc="upper left", fontsize=7.5, framealpha=0.94, edgecolor="#bbbbbb")
    ax1.text(0.985, 0.03,
             "V0 range 10.48–55.50 s\nV1 range 0.72–3.79 s\ndashed = 14.60× slope",
             transform=ax1.transAxes, ha="right", va="bottom", fontsize=7.5,
             bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#bbbbbb", alpha=0.9))

    # ---- (b) speedup distribution
    sp = np.array([r["speedup_v0_over_v1"] for r in rows])
    bins = np.arange(14.35, 15.31, 0.05)
    ax2.hist(sp, bins=bins, color="#4C72B0", alpha=0.82, edgecolor="white")
    ax2.axvline(float(np.median(sp)), color="#C44E52", ls="-", lw=1.8, label="median %.2f×" % float(np.median(sp)))
    ax2.axvline(ratio, color="#222222", ls="--", lw=1.3, label="ratio of sums %.2f×" % ratio)
    ax2.set_xlim(14.35, 15.31)
    ax2.set_xlabel("per-latent speedup = V0 median / V1 median (×)")
    ax2.set_ylabel("latents (count)")
    ax2.set_title("(b) Per-latent speedup distribution (n=48)", loc="left", fontsize=11.8)
    ax2.grid(axis="y", alpha=0.22)
    ax2.legend(loc="upper right", fontsize=7.7, framealpha=0.95, edgecolor="#bbbbbb")
    imin = int(np.argmin(sp)); imax = int(np.argmax(sp))
    ax2.text(0.985, 0.72,
             "min %.2f× %s\nmax %.2f× %s\nmean %.2f×" % (sp[imin], rows[imin]["latent_id"], sp[imax], rows[imax]["latent_id"], float(np.mean(sp))),
             transform=ax2.transAxes, ha="right", va="top", fontsize=7.5,
             bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#bbbbbb", alpha=0.9))

    # ---- (c) summed budget: steady vs cold
    cats = ["steady median sum\n(5–6 calls, per latent)", "first-call (cold) sum\n(one per latent)"]
    v0v = [js["v0_sum_median_s"], js["v0_sum_first_call_s"]]
    v1v = [js["v1_sum_median_s"], js["v1_sum_first_call_s"]]
    x = np.arange(2); w = 0.34
    ax3.bar(x - w / 2, v0v, w, color="#4C72B0", label="V0 (default)")
    ax3.bar(x + w / 2, v1v, w, color="#55A868", label="V1 (fast path)")
    ax3.set_yscale("log"); ax3.set_ylim(60, 9000)
    ax3.set_xticks(x); ax3.set_xticklabels(cats, fontsize=8.5)
    ax3.set_ylabel("summed time (s, log scale)")
    ax3.set_title("(c) Summed VAE latency over 48 real latents", loc="left", fontsize=11.8)
    for xi, (a, b) in enumerate(zip(v0v, v1v)):
        ax3.text(xi - w / 2, a * 1.14, "%.1f s" % a, ha="center", va="bottom", fontsize=8.0)
        ax3.text(xi + w / 2, b * 1.14, "%.1f s" % b, ha="center", va="bottom", fontsize=8.0)
        ax3.text(xi, max(a, b) * 1.55, "%.2f×" % (a / b), ha="center", va="bottom", fontsize=10.0, fontweight="bold")
    ax3.grid(axis="y", which="both", alpha=0.22)
    ax3.legend(loc="lower left", fontsize=7.8, framealpha=0.95)
    # ---- (d) repeatability coverage
    show_ids = ["v1_cross_process_equal", "v1_all_5_steady_equal", "v1_start1_reps_bit_equal",
                "v0_start1_within_reps_equal", "v0_anchors_v15_2proc_5steady_equal",
                "v0_boundary_plus_repeat6_cross_process_equal", "v0_new40_with_ge5_steady",
                "v0_two_process_inputs"]
    labels = ["V1: cross-process equal", "V1: all 5 steady equal", "V1: start1 within-rep equal",
              "V0: start1 within-rep equal", "V0: v1.5 anchors 2-proc equal",
              "V0: boundary+repeat6 2-proc equal", "V0: new40 with ≥5 steady", "V0: two-process coverage — DEVIATION"]
    vals = [float(rep[i]["pct"]) for i in show_ids]
    nums = ["%s/%s" % (rep[i]["numerator"], rep[i]["denominator"]) for i in show_ids]
    cols = ["#55A868"] * 7 + ["#DD8452"]
    yy = np.arange(len(show_ids))[::-1]
    ax4.barh(yy, vals, color=cols, alpha=0.86, height=0.66)
    for y, v, n in zip(yy, vals, nums):
        ax4.text(v + 1.2, y, "%s (%.1f%%)" % (n, v), va="center", ha="left", fontsize=7.8)
    ax4.set_yticks(yy); ax4.set_yticklabels(labels, fontsize=7.7)
    ax4.set_xlim(0, 130)
    ax4.set_xlabel("coverage (%)")
    ax4.set_title("(d) Repeatability coverage — PASS_WITH_DEVIATION", loc="left", fontsize=11.8)
    fig.text(0.008, 0.010,
             "Sources: F/analysis/f04_vae_v16/VAE_TIMING_RAW_V16.csv (621 rows), VAE_TIMING_SUMMARY_V16.json, VAE_REPEATABILITY_V16.json, V16_F04_SUMMARY.json, V16_F04_VAE_REPORT.md. "
             "Evaluator: VAE timing only (GPU decode seconds; not end-to-end) — no LLM/ASR evaluator involved; n=48 real latents for sums, n=51 for repeatability; boundary cases reported separately.\n"
             "Caveat: V0 8 anchors from v1.5 reused by equal input sha; V0 two-process coverage is only 17/51 (34/51 single-process); V0 all inputs ≥5 steady; V1 cold==steady start1 51/51, start2 50/51 (B_p029_c1); timings are medians of steady calls, not a formal throughput benchmark; boundary/cold not in sums. "
             "No production decision is changed by this figure; v1.5 fixed-latent 14.83× (11 inputs) is not this v1.6 estimate (48 real latents).",
             fontsize=7.0, ha="left", va="bottom")
    return save_figure(fig, "fig10_vae_timing_speedup")


# ----------------------------------------------------------------- FIG 11 plot
def plot_fig11(d):
    crows = d["crows"]; flips = d["flips"]; mets = d["metrics"]
    fig = plt.figure(figsize=(16.6, 12.8))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.12, 1.12], hspace=0.44, wspace=0.22,
                          top=0.84, bottom=0.09, left=0.075, right=0.985)
    axN = fig.add_subplot(gs[0, 0])
    axF = fig.add_subplot(gs[0, 1])
    axW = fig.add_subplot(gs[1, 0])
    axM = fig.add_subplot(gs[1, 1])

    fig.text(0.008, 0.988,
             "Figure 11 — VAE quality and winner stability: complete 4-arm V0/V1 comparison over 24 prompts (native and fallback PER)",
             ha="left", va="top", fontsize=16.5, fontweight="bold")
    fig.text(0.008, 0.947,
             "24 prompts × {c0,c1} × {V0,V1} = 96/96 arms complete; 48 candidates; all four metrics. VAE_COMPLETE_PAIRING = PASS. Native PER: mean Δ(V0−V1) = +0.11 pp, median 0.00, range −1.83…+5.26; 1/24 winner flip (prompt 12; new 4/4 truncation B_p012_c1).\n"
             "Fallback PER: mean −4.05 pp, median 0.00, range −587.32…+401.05; 6/24 flips (71,75,103,105,114,149). VAE_WINNER_STABILITY = NOT_CLEAN.\n"
             "V1 audio is identity-proven equal to the formal v1.4 audio: 48/48 FLAC / PCM24 / interleaved FP32 equal. Within-arm 4-repeat self-noise = 0.00 pp → all winner flips are beyond noise.",
             ha="left", va="top", fontsize=8.7)

    # ---------- (a) native delta bars
    def delta_panel(ax, key, title, use_symlog=False):
        vals = np.array([x[key] for x in crows], dtype=float)
        order = np.argsort(vals)
        vv = vals[order]; ss = [crows[i]["slot"] for i in order]
        cols = ["#C44E52" if v > 0 else "#4C72B0" for v in vv]
        ax.bar(np.arange(len(vv)), vv, color=cols, width=0.82, alpha=0.86)
        ax.axhline(0, color="#222222", lw=0.8)
        ax.set_xlim(-1, len(vv))
        if use_symlog:
            ax.set_yscale("symlog", linthresh=1.0, linscale=0.85)
            ax.set_ylim(-1000, 650)
            ax.set_yticks([-500, -100, -10, -1, 0, 1, 10, 100, 500])
            ax.set_yticklabels(["-500", "-100", "-10", "-1", "0", "1", "10", "100", "500"])
        else:
            ax.set_ylim(-2.2, 9.0)
            ax.set_yticks([-2, 0, 2, 4, 6, 8])
        ax.set_xticks([0, 24, 47])
        ax.set_xticklabels(["min", "median", "max"])
        ax.set_xlabel("48 candidates, sorted by ΔPER (V0 − V1)")
        ax.set_ylabel("ΔPER (percentage points; positive = V0 worse)")
        ax.set_title(title, loc="left", fontsize=11.8)
        ax.grid(axis="y", alpha=0.22)
        return vals, order, vv, ss

    nv, nord, nvv, nss = delta_panel(axN, "native_delta_pp", "(a) Native PER Δ (V0 − V1) — formal Native ROCm vLLM evaluator")
    fv, ford, fvv, fss = delta_panel(axF, "fallback_delta_pp", "(b) Fallback PER Δ (V0 − V1) — historical Transformers fallback evaluator", use_symlog=True)

    ndf = d["js"]["native_stats"]; fdf = d["js"]["fallback_stats"]
    axN.text(0.985, 0.97,
             "mean %+.2f pp · median %+.2f pp\nV0 worse: %d/48 · |Δ|>1pp: %d · |Δ|>5pp: %d\nlargest +: %s %+.2f; %s %+.2f\nlargest −: %s %+.2f; %s %+.2f" % (
                 ndf["mean"], ndf["median"], ndf["v0_worse"], ndf["abs_gt_1"], ndf["abs_gt_5"],
                 nss[-1], nvv[-1], nss[-2], nvv[-2], nss[0], nvv[0], nss[1], nvv[1]),
             transform=axN.transAxes, ha="right", va="top", fontsize=7.4,
             bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#bbbbbb", alpha=0.93))
    axF.text(0.985, 0.97,
             "mean %+.2f pp · median %+.2f pp\nV0 worse: %d/48 · |Δ|>1pp: %d · |Δ|>5pp: %d\nlargest +: %s %+.2f; %s %+.2f\nlargest −: %s %+.2f; %s %+.2f" % (
                 fdf["mean"], fdf["median"], fdf["v0_worse"], fdf["abs_gt_1"], fdf["abs_gt_5"],
                 fss[-1], fvv[-1], fss[-2], fvv[-2], fss[0], fvv[0], fss[1], fvv[1]),
             transform=axF.transAxes, ha="right", va="top", fontsize=7.4,
             bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#bbbbbb", alpha=0.93))

    # ---------- (c) winner-flip dumbbells
    fl = sorted(flips, key=lambda x: (0 if x["evaluator"] == "native" else 1, int(x["prompt_index"])))
    yy = np.arange(len(fl))[::-1]
    for y, x in zip(yy, fl):
        m0 = float(x["v0_margin_pp"]); m1 = float(x["v1_margin_pp"])
        col = "#4C72B0" if x["evaluator"] == "native" else "#DD8452"
        axW.plot([m0, m1], [y, y], color=col, lw=2.0, zorder=2)
        axW.plot([m0], [y], "o", color=col, ms=7.0, zorder=3)
        axW.plot([m1], [y], "o", color=col, ms=7.0, markerfacecolor="white", markeredgewidth=1.8, zorder=4)
        axW.text(max(m0, m1) * 1.35, y, "%.2f → %.2f pp" % (m0, m1), ha="left", va="center", fontsize=7.8)
    axW.set_xscale("log")
    axW.set_xlim(0.55, 8000)
    axW.set_xticks([1, 10, 100, 1000]); axW.set_xticklabels(["1", "10", "100", "1000"])
    axW.set_yticks(yy)
    axW.set_yticklabels(["%s p%d (%s→%s)" % (x["evaluator"], x["prompt_index"],
                                             "c%d" % x["v0_winner_index"], "c%d" % x["v1_winner_index"]) for x in fl],
                        fontsize=8.1)
    axW.set_xlabel("winner margin (pp; log scale) — filled = V0, hollow = V1")
    axW.set_title("(c) Winner flips: 7 of 24 prompts — winner margin V0 → V1", loc="left", fontsize=11.8)
    axW.grid(axis="x", alpha=0.22)
    axW.text(0.985, 0.97,
             "native 1/24 (prompt 12) · fallback 6/24\nall flips beyond noise (max self-repeat 0.00 pp)\n"
             "winner = argmin(PER, edits, |hyp−ref|, candidate_index)",
             transform=axW.transAxes, ha="right", va="top", fontsize=7.4,
             bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#bbbbbb", alpha=0.93))

    # ---------- (d) 4-metric delta table + text summary
    axM.axis("off")
    axM.set_title("(d) 4-metric suite: learned-metric differences (V0 − V1; n=48; PER in a–b)", loc="left", fontsize=11.8)
    lines = []
    lines.append("metric                    mean       median     min        max        |Δ|>0.01   V0 higher")
    for m in mets:
        lines.append("%-24s %+.5f   %+.5f   %+.5f   %+.5f       %d          %d" % (
            m["metric_label"].split(" (")[0], m["mean_delta"], m["median_delta"], m["min_delta"], m["max_delta"],
            m["abs_gt_0.01_count"], m["v0_higher_count"]))
    lines.append("")
    lines.append("ASR selected text changed: native 27/48 · fallback 32/48")
    lines.append("new truncation on V0: native B_p012_c1 (4/4 truncated) · fallback B_p071_c0")
    lines.append("resolved on V0 (fallback): B_p105_c0, B_p164_c0")
    lines.append("arms with any truncated repeat: native V0 7 / V1 6; fallback V0 8 / V1 9")
    lines.append("arms with any empty repeat: native V0 3 / V1 3; fallback V0 4 / V1 4")
    lines.append("within-arm 4-repeat self-noise: max 0.00 pp (all 96 arms)")
    lines.append("V1 identity to formal v1.4 audio: 48/48 FLAC/PCM24/FP32 equal")
    lines.append("VAE_COMPLETE_PAIRING = PASS · VAE_WINNER_STABILITY = NOT_CLEAN · VAE_NUMERICAL_QUALIFICATION = NOT_CLEAN")
    axM.text(0.0, 0.93, "\n".join(lines), transform=axM.transAxes, ha="left", va="top",
             family="DejaVu Sans Mono", fontsize=7.3, linespacing=1.42, color="#222222")

    fig.text(0.008, 0.010,
             "Sources: F/analysis/f04_vae_v16/V16_F04_QUALITY_ANALYSIS.json (candidate_rows 48, prompt_results 24, flips), V16_F04_SUMMARY.json, V1_IDENTITY_CHECK.json, V16_F04_VAE_REPORT.md. "
             "Evaluator: formal Native ROCm vLLM PER and historical Transformers fallback PER (both 4 ASR repeats) + SongBench / MuQ-MuLan / AllMusicCaps — no LLM-judge panel; n=48 candidates (24 prompts × c0,c1), 96 arms.\n"
             "Caveat: fallback PER is not deterministic across runs/batches (e.g. B_p105_c0 V0-c0: 19.799% in v1.5 supplementary vs 48.18% v1.6 on identical audio) → fallback flips are not a clean quality signal; "
             "v1.4 fallback V1-c0 635.499% is a 4/4-truncation outlier, resolved natively; native PER is the formal evaluator. Winner flips mean VAE_WINNER_STABILITY = NOT_CLEAN (not a pass).",
             fontsize=6.9, ha="left", va="bottom")
    return save_figure(fig, "fig11_vae_quality_winner_stability")


# ------------------------------------------------------------- README + MANIFEST
def write_vae_readme(hashes):
    lines = []
    lines.append("# F11 v1.6 VAE chart data — figures 9, 10, 11 (round 3; F04 v1.6)")
    lines.append("")
    lines.append("Generated by analysis/f11_v16/figures/plot_f11_vae.py from F04 v1.6 frozen evidence.")
    lines.append("No GPU measurement is part of this figure set; all numbers were read from F04 JSON/CSV artifacts.")
    lines.append("")
    lines.append("## Input sources (read-only; sha256)")
    lines.append("")
    lines.append("| Input | sha256 |")
    lines.append("|---|---|")
    for k, v in hashes.items():
        lines.append("| %s | %s |" % (k, v))
    lines.append("")
    lines.append("## Figure 9 — VAE numerics (VAE_NUMERICS_V16.json; n=51)")
    lines.append("")
    lines.append("51 inputs = 48 real latents (24 prompts × c0,c1) + 3 boundary prefix crops (1023/1024/1025 frames of B_p115_c1).")
    lines.append("Thresholds are inherited verbatim from v1.4 vae_tolerance.json sha256 87a29db336fdf9ff64fa7aa378e602582d808b8f6a863f0cfbd19b7045563cc7.")
    lines.append("8 numeric gates: max_abs_error, nrmse, snr_db, multires_logmag_nrmse, peak_relative_diff, rms_relative_diff,")
    lines.append("silence_fraction_abs_diff, clip_fraction_abs_diff (plus shape_match, finite, clip_clamped).")
    lines.append("normalized worst = worst/limit for ≤ gates; = limit/worst for SNR (min ≥ 80 dB); ≤1 means PASS.")
    lines.append("All 51 pass every gate. Worst normalized gate is SNR 0.733 (109.11 dB, B_p092_c1).")
    lines.append("Other worst values across all 51: max_abs 1.908e-4 (B_p090_c0), nrmse 3.502e-6, multires 2.415e-6, peak 1.174e-6,")
    lines.append("rms 6.164e-9 (boundary_1023; 48-real max is 4.647e-9, B_p005_c0), silence 5.378e-7, clip 0. Boundary worst normalized = 0.704 (1023), 0.703 (1024), 0.692 (1025).")
    lines.append("PCM24 bit-equal 0/51, FP32 bit-equal 0/51; PCM24 mismatch fraction median 0.651 (0.457–0.742); max |LSB24| 1600.")
    lines.append("Caveat: VAE_NUMERICS=PASS (numeric gates), but VAE_NUMERICAL_QUALIFICATION=NOT_CLEAN because inherited pcm24_rule is not satisfied")
    lines.append("(0/51 bit-equal; native winner flip at prompt 12; new 4/4 truncation B_p012_c1 — see fig11).")
    lines.append("")
    lines.append("## Figure 10 — VAE timing and repeatability (VAE_TIMING_RAW_V16.csv etc.; n=48 real latents)")
    lines.append("")
    lines.append("Per-latent steady median from 5–6 calls (V0) / 5 calls (V1); sums over 48 real latents (audio 10,688.7 s).")
    lines.append("V0 sum 1644.677 s; V1 112.619 s; ratio-of-sums 14.604×; paired median 14.591× (14.411–15.251×).")
    lines.append("First-call (cold) sums: V0 3529.260 s → V1 156.155 s (22.60×); boundary steady 6.17/6.16/6.26 → 0.414/0.415/0.432 s.")
    lines.append("Repeatability: V1 51/51 two-process × 5 steady bit-identical; V0 two-process coverage 17/51 (8 v1.5 anchors + boundary3 + 6-new subset):")
    lines.append("34/51 single-process V0 = PASS_WITH_DEVIATION; V0 start1 within-rep equal 43/43; new40 >=5 steady 40/40; all 51 ≥5 steady.")
    lines.append("")
    lines.append("## Figure 11 — VAE quality and winner stability (V16_F04_QUALITY_ANALYSIS.json; n=24 prompts)")
    lines.append("")
    lines.append("24 prompts × 2 candidates × 2 variants = 96/96 arms; both evaluators + 3 learned metrics complete; VAE_COMPLETE_PAIRING=PASS.")
    lines.append("Native PER (formal): mean Δ(V0−V1) +0.11 pp, median 0.00, range −1.83…+5.26, |Δ|>1pp 4, |Δ|>5pp 1, V0 worse 8/48;")
    lines.append("1/24 winner flip (prompt 12, c0→c1; new 4/4 native truncation B_p012_c1). Fallback PER: mean −4.05 pp, median 0.00,")
    lines.append("range −587.32…+401.05, |Δ|>1pp 15, |Δ|>5pp 5, V0 worse 14/48; 6/24 flips (71,75,103,105,114,149); new fallback truncation B_p071_c0;")
    lines.append("resolved on V0: B_p105_c0, B_p164_c0. VAE_WINNER_STABILITY = NOT_CLEAN; all flips beyond within-arm 4-repeat noise (0.00 pp).")
    lines.append("4-metric mean Δ (V0−V1): SongBench +0.00059, MuQ-MuLan −0.00012, AllMusicCaps −0.00008. V1 identity = v1.4 formal audio 48/48.")
    lines.append("Caveats: fallback PER is not deterministic across runs/batches (e.g. B_p105_c0 V0-c0 19.799% v1.5-supp vs 48.18% v1.6 on identical audio);")
    lines.append("native PER is the formal evaluator. Winner flips are beyond noise and mean VAE_WINNER_STABILITY=NOT_CLEAN (not a pass).")
    lines.append("")
    lines.append("## Column notes")
    lines.append("")
    lines.append("fig09_*: per-input values and normalized margins; threshold margins; boundary tests; PCM24 mismatch; summary.")
    lines.append("fig10_*: per-latent timings and speedups; summary; boundary; repeatability checks and input coverage.")
    lines.append("fig11_*: candidate deltas (PER/4 metrics/trunc/text); winner stability (all 48 evaluator×prompt rows) and winner flips;")
    lines.append("metric delta summary; truncation changes; quality summary.")
    (CD / "README_VAE_DATA.md").write_text(chr(10).join(lines) + chr(10))
    return CD / "README_VAE_DATA.md"


def update_manifest(recs, new_input_hashes, rv):
    mp = HERE / "FIGURES_MANIFEST.json"
    m = json.loads(mp.read_text())
    m["updated_utc"] = utc_now()
    m["scope"] = ("F11 v1.6 data figures: foundational 2,3,4,12; mechanistic/accounting 1,5,6,7,8; "
                  "F04 VAE 9,10,11 — 12 figures; four-metric WSB scope only; Q3O CANCELLED_BY_USER; "
                  "no new measurement; no threshold changed.")
    m["scripts"] = ["analysis/f11_v16/figures/plot_f11_foundational.py",
                    "analysis/f11_v16/figures/plot_f11_mechanistic.py",
                    "analysis/f11_v16/figures/plot_f11_vae.py"]
    m["run_sequence"] = ["python3 analysis/f11_v16/figures/plot_f11_foundational.py",
                         "python3 analysis/f11_v16/figures/plot_f11_mechanistic.py",
                         "python3 analysis/f11_v16/figures/plot_f11_vae.py"]
    m["run_command"] = ("source /home/rocm/yue2-int8-blog-1.4/runtime-rocm101/activate_rocm101.sh && "
                        "cd " + str(F) + " && python3 analysis/f11_v16/figures/plot_f11_foundational.py && "
                        "python3 analysis/f11_v16/figures/plot_f11_mechanistic.py && "
                        "python3 analysis/f11_v16/figures/plot_f11_vae.py")
    m.setdefault("input_hashes", {}).update(new_input_hashes)
    m["round3"] = {"updated_utc": utc_now(), "figures_added": [9, 10, 11],
                   "script": "analysis/f11_v16/figures/plot_f11_vae.py",
                   "chart_data_readme": "analysis/f11_v16/chart_data/README_VAE_DATA.md",
                   "input_hashes": new_input_hashes, "verification": rv}
    m.setdefault("verification", {})["round3"] = rv
    keep = [x for x in m["figures"] if x.get("figure_number") not in (9, 10, 11)]
    m["figures"] = sorted(keep + recs, key=lambda x: x["figure_number"])
    m["figure_count"] = len(m["figures"])
    m["round3"]["figures_present"] = [x["figure_number"] for x in m["figures"]]
    m["round3"]["all_12_present"] = [x["figure_number"] for x in m["figures"]] == list(range(1, 13))

    files = []
    for p in sorted(list(CD.iterdir()) + list(HERE.iterdir())):
        if p.is_file() and p.name != "FIGURES_MANIFEST.json":
            files.append({"path": rel(p), "bytes": p.stat().st_size, "sha256": sha256(p)})
    d = F11 / "DEDUP_HARDLINKS.json"
    if d.exists():
        files.append({"path": rel(d), "bytes": d.stat().st_size, "sha256": sha256(d)})
    files.sort(key=lambda x: x["path"])
    m["files"] = files
    m["chart_data_files"] = [rel(p) for p in sorted(CD.iterdir()) if p.is_file()]
    m["n_files"] = len(files)
    m["caveats"] = sorted(set(list(m.get("caveats", [])) + [
        "Round 3 figures 9/10/11 cover F04 VAE: VAE_NUMERICS PASS 51/51 but VAE_NUMERICAL_QUALIFICATION NOT_CLEAN (PCM24 0/51 bit-equal); VAE_WINNER_STABILITY NOT_CLEAN; VAE_REPEATABILITY PASS_WITH_DEVIATION (V0 two-process 17/51).",
        "Figure 10 timing is VAE decode only (48 real latents); boundary and first-call are labelled separately; no end-to-end speedup claimed.",
        "Figure 11 fallback PER is a historical evaluator and non-deterministic across runs/batches; native PER is the formal evaluator.",
    ]))
    (HERE / "FIGURES_MANIFEST.json").write_text(json.dumps(m, indent=2) + chr(10))
    return m


def main():
    t0 = time.time()
    numerics = load_json(D4 / "VAE_NUMERICS_V16.json")
    boundary = load_json(D4 / "VAE_BOUNDARY_TESTS_V16.json")
    f04_summary = load_json(D4 / "V16_F04_SUMMARY.json")
    timing_raw = read_csv(D4 / "VAE_TIMING_RAW_V16.csv")
    timing_summary = load_json(D4 / "VAE_TIMING_SUMMARY_V16.json")
    repeat = load_json(D4 / "VAE_REPEATABILITY_V16.json")
    identity = load_json(D4 / "V1_IDENTITY_CHECK.json")
    quality = load_json(D4 / "V16_F04_QUALITY_ANALYSIS.json")

    d9 = build_fig9_tables(numerics, boundary, f04_summary)
    d10 = build_fig10_tables(timing_raw, timing_summary, numerics, repeat, identity, f04_summary)
    d11 = build_fig11_tables(quality, f04_summary, identity)

    p9 = plot_fig09(d9); p10 = plot_fig10(d10); p11 = plot_fig11(d11)

    def finfo(pair, num, id_, title, q, srcs, n, units, err, evaluator, sources, notes, caption=None, caveat=None):
        png, svg = pair
        dims = png_dims(png)
        return {"figure_number": num, "id": id_, "title": title, "question": q,
                "png": rel(png), "svg": rel(svg), "png_dpi": DPI,
                "png_pixels": [int(dims[0]), int(dims[1])],
                "source_csv": [rel(CD / s) for s in srcs],
                "n": n, "units": units, "error_bars": err,
                "evaluator_identity": evaluator, "sources": sources,
                "notes": notes, "caption": caption, "caveat": caveat}

    recs = [
        finfo(p9, 9, "fig09_vae_numerics_thresholds",
              "Figure 9 — VAE numerics: V1 vs V0 on the same latent bytes against inherited thresholds — 51/51 PASS",
              "Does V1 fast-path VAE reproduce V0 outputs within the inherited numeric thresholds, and is bit-level identity claimed?",
              ["fig09_numeric_per_input.csv", "fig09_numeric_threshold_margins.csv", "fig09_boundary_tests.csv",
               "fig09_pcm24_mismatch.csv", "fig09_summary.csv", "fig09_summary.json"],
              {"inputs": 51, "real": 48, "boundary": 3, "pass": 51, "threshold_metrics": 8},
              "8 numeric metric units; worst normalized margin = value/limit or limit/value (≤1 = PASS)",
              "not applicable — deterministic census of 51 inputs; no sampling interval",
              "deterministic VAE numeric comparison V1 vs V0 on identical latent bytes; no LLM/ASR evaluator; thresholds inherited verbatim from v1.4 vae_tolerance.json sha256 87a29d…",
              ["F/analysis/f04_vae_v16/VAE_NUMERICS_V16.json", "F/analysis/f04_vae_v16/VAE_BOUNDARY_TESTS_V16.json",
               "F/analysis/f04_vae_v16/V16_F04_SUMMARY.json", "F/V16_F04_VAE_REPORT.md",
               "v1.4 environment/vae_tolerance.json (sha256 87a29d…)"],
              ["51/51 inputs pass all 8 inherited numeric gates (48 real + 3 boundary 1023/1024/1025)",
               "worst normalized gate = SNR 0.733 (109.11 dB vs ≥80, B_p092_c1); next max_abs_error 0.382 (1.908e-4 vs ≤5e-4, B_p090_c0)",
               "PCM24 bit-equal 0/51 and FP32 bit-equal 0/51; PCM24 mismatch fraction median 0.651 (0.457–0.742); max |LSB24| 1600",
               "VAE_NUMERICS=PASS but VAE_NUMERICAL_QUALIFICATION=NOT_CLEAN because inherited pcm24_rule is not satisfied"]),
        finfo(p10, 10, "fig10_vae_timing_speedup",
              "Figure 10 — VAE timing and repeatability: V1 fast path vs V0 default on 48 real latents (14.60× steady-state speedup)",
              "How large is the V1 speedup over V0 across the 48 real latents and boundary cases, and is repeatability established?",
              ["fig10_timing_per_latent.csv", "fig10_timing_summary.csv", "fig10_timing_summary.json",
               "fig10_timing_boundary.csv", "fig10_repeatability_summary.csv", "fig10_repeatability_inputs.csv"],
              {"real_latents": 48, "prompts": 24, "boundary_cases": 3, "repeatability_inputs": 51, "steady_calls_per_latent": "5–6"},
              "seconds per VAE decode; speedup ×; percent coverage",
              "no confidence interval — medians of repeated steady calls; spread shown as min–max and histogram",
              "VAE GPU decode timing (no LLM/ASR evaluator); V0 default vs V1 fast path; timing from VAE_TIMING_RAW_V16.csv (621 rows)",
              ["F/analysis/f04_vae_v16/VAE_TIMING_RAW_V16.csv", "F/analysis/f04_vae_v16/VAE_TIMING_SUMMARY_V16.json",
               "F/analysis/f04_vae_v16/VAE_REPEATABILITY_V16.json", "F/analysis/f04_vae_v16/V16_F04_SUMMARY.json",
               "F/V16_F04_VAE_REPORT.md"],
              ["48 real latents (24 prompts × c0,c1; audio 10,688.7 s): V0 1,644.7 s → V1 112.6 s, ratio-of-sums 14.60×; paired median 14.59× (14.41–15.25×)",
               "first-call sums: V0 3,529.3 s → V1 156.2 s; boundary 1023/1024/1025: 6.17/6.16/6.26 s → 0.414/0.415/0.432 s",
               "VAE_REPEATABILITY=PASS_WITH_DEVIATION: V1 two-process × 5 steady 51/51; V0 two-process coverage only 17/51 (34/51 single-process)",
               "V0 all inputs ≥5 steady; V0 start1 within-rep 43/43; new40 40/40; V1 cold==steady start1 51/51; V0 anchors 8/8"]),
        finfo(p11, 11, "fig11_vae_quality_winner_stability",
              "Figure 11 — VAE quality and winner stability: complete 4-arm V0/V1 comparison over 24 prompts (native and fallback PER)",
              "Do V1 and V0 produce quality-equivalent candidates and stable winners across the complete 4-arm evaluation?",
              ["fig11_quality_candidate_deltas.csv", "fig11_winner_stability.csv", "fig11_winner_flips.csv",
               "fig11_metric_deltas.csv", "fig11_truncation_changes.csv", "fig11_quality_summary.csv",
               "fig11_quality_summary.json"],
              {"prompts": 24, "candidates": 48, "arms": 96, "native_flips": 1, "fallback_flips": 6},
              "PER percentage points (pp); SongBench / MuQ-MuLan / AllMusicCaps deltas; counts",
              "no sampling CI — complete 24×4 paired design; 4 ASR repeats per arm; within-arm self-repeat noise 0.00 pp",
              "formal Native ROCm vLLM PER + historical Transformers fallback PER (4 ASR repeats) + SongBench/MuQ-MuLan/AllMusicCaps; no LLM-judge; V1 identity 48/48 against v1.4 formal audio",
              ["F/analysis/f04_vae_v16/V16_F04_QUALITY_ANALYSIS.json", "F/analysis/f04_vae_v16/V16_F04_SUMMARY.json",
               "F/analysis/f04_vae_v16/V1_IDENTITY_CHECK.json", "F/V16_F04_VAE_REPORT.md"],
              ["24 prompts × 2 candidates × 2 variants = 96/96 arms complete; VAE_COMPLETE_PAIRING=PASS",
               "native PER mean Δ(V0−V1) +0.11 pp (median 0, range −1.83…+5.26); 1/24 winner flip (prompt 12; new 4/4 truncation B_p012_c1)",
               "fallback PER mean −4.05 pp (median 0, range −587.32…+401.05); 6/24 flips (71,75,103,105,114,149); new truncation B_p071_c0; resolved B_p105_c0, B_p164_c0",
               "4-metric mean Δ: SongBench +0.00059, MuQ-MuLan −0.00012, AllMusicCaps −0.00008; V1 identity 48/48; self-repeat noise 0.00 pp",
               "VAE_WINNER_STABILITY=NOT_CLEAN; VAE_NUMERICAL_QUALIFICATION=NOT_CLEAN — do not claim clean qualification"]),
    ]

    caps = {
        9: ("Figure 9. VAE numerics: V1 vs V0 on identical latent bytes, n=51 (48 real + boundary 1023/1024/1025). "
            "All 51 pass the 8 inherited numeric gates; worst normalized gate SNR 0.733 (109.11 dB vs >=80, B_p092_c1). "
            "PCM24 bit-equal 0/51. VAE_NUMERICS=PASS; VAE_NUMERICAL_QUALIFICATION=NOT_CLEAN (inherited pcm24_rule not satisfied)."),
        10: ("Figure 10. VAE timing and repeatability, n=48 real latents (24 prompts x c0,c1; 10,688.7 s audio). "
             "V0 1,644.7 s -> V1 112.6 s, ratio-of-sums 14.60x; paired median 14.59x (14.41-15.25x); first-call sums 3,529.3 -> 156.2 s. "
             "VAE_REPEATABILITY=PASS_WITH_DEVIATION: V1 two-process 51/51, V0 two-process 17/51."),
        11: ("Figure 11. VAE quality and winner stability, 24 prompts x {c0,c1} x {V0,V1} = 96/96 arms. "
             "Native PER mean delta(V0-V1) +0.11 pp, 1/24 winner flip (prompt 12); fallback PER mean -4.05 pp, 6/24 flips. "
             "VAE_COMPLETE_PAIRING=PASS; VAE_WINNER_STABILITY=NOT_CLEAN; V1 identity to v1.4 formal audio 48/48."),
    }
    cavs = {
        9: "Deterministic census, no CI; PASS is numeric-only; PCM24 not bit-identical (0/51) so the inherited pcm24_rule is not satisfied; no clean qualification claim.",
        10: "VAE decode timing only (not end-to-end); per-latent steady medians; V0 two-process only 17/51 (34 single-process) is a declared deviation; boundary/cold not in sums; v1.5 14.83x is not this v1.6 estimate.",
        11: "Fallback PER is non-deterministic across runs/batches and must not be mixed with native PER; winner flips are beyond 0.00 pp self-noise; VAE_WINNER_STABILITY=NOT_CLEAN (not a pass).",
    }
    for r in recs:
        r["caption"] = caps[r["figure_number"]]
        r["caveat"] = cavs[r["figure_number"]]

    inputs = [
        "analysis/f04_vae_v16/V16_F04_SUMMARY.json", "analysis/f04_vae_v16/VAE_NUMERICS_V16.json",
        "analysis/f04_vae_v16/VAE_BOUNDARY_TESTS_V16.json", "analysis/f04_vae_v16/VAE_TIMING_RAW_V16.csv",
        "analysis/f04_vae_v16/VAE_TIMING_SUMMARY_V16.json", "analysis/f04_vae_v16/VAE_REPEATABILITY_V16.json",
        "analysis/f04_vae_v16/V1_IDENTITY_CHECK.json", "analysis/f04_vae_v16/V16_F04_QUALITY_ANALYSIS.json",
        "analysis/f04_vae_v16/PREREGISTRATION_V16_F04.json", "analysis/f04_vae_v16/PREREGISTRATION_V16_F04_ADDENDUM_1.json",
        "V16_F04_VAE_REPORT.md",
    ]
    new_input_hashes = {p: sha256(F / p) for p in inputs if (F / p).exists()}
    tolpath = Path(numerics["tolerance"]["source"])
    if tolpath.exists():
        new_input_hashes["vae_tolerance.json"] = sha256(tolpath)

    write_vae_readme(new_input_hashes)

    rv = {
        "n_inputs": d9["js"]["n_inputs"], "n_pass": d9["js"]["n_pass"],
        "pcm24_bit_equal_count": d9["js"]["pcm24_bit_equal_count"],
        "worst_normalized_gate": d9["js"]["worst_normalized_gate"],
        "worst_normalized_metric": d9["js"]["worst_normalized_metric"],
        "n_timing_latents": d10["js"]["n_real_latents"],
        "speedup_ratio_of_sums": d10["js"]["speedup_ratio_of_sums"],
        "speedup_paired_median": d10["js"]["speedup_paired_median"],
        "n_quality_candidates": d11["js"]["n_candidates"],
        "n_quality_arms": d11["js"]["n_arms"],
        "native_flips": d11["js"]["native_flips"],
        "fallback_flips": d11["js"]["fallback_flips"],
        "verdicts": f04_summary["verdicts"],
        "n_round3_input_hashes": len(new_input_hashes),
    }
    m = update_manifest(recs, new_input_hashes, rv)

    print(json.dumps({
        "status": "F11_VAE_FIGURES_COMPLETE",
        "figures_added": [9, 10, 11],
        "manifest_figures": [x["figure_number"] for x in m["figures"]],
        "manifest_n_files": len(m["files"]),
        "manifest_sha256": sha256(HERE / "FIGURES_MANIFEST.json"),
        "all_12_present": m["round3"]["all_12_present"],
        "speedup_ratio_of_sums": d10["js"]["speedup_ratio_of_sums"],
        "n_pass": d9["js"]["n_pass"],
        "native_flips": d11["js"]["native_flips"], "fallback_flips": d11["js"]["fallback_flips"],
        "elapsed_seconds": round(time.time() - t0, 1),
    }, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
