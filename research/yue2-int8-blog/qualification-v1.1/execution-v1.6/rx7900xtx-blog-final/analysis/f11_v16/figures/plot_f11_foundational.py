#!/usr/bin/env python3
"""F11 v1.6 foundational figures 2, 3, 4, 12 — reproducible from frozen F data.

Outputs (all under F/analysis/f11_v16/{figures,chart_data}):
  figures/fig02_rtf_distribution_384.{png,svg}
  figures/fig03_rtf_by_language.{png,svg}
  figures/fig04_stage_time_composition.{png,svg}
  figures/fig12_wsb_four_metric_aggregates.{png,svg}
  figures/FIGURES_MANIFEST.json
  chart_data/*.csv, *.json, README_DATA_SOURCES.md

Run with the runtime-rocm101 venv (matplotlib 3.11.2, numpy 2.5.3):
  source /home/rocm/yue2-int8-blog-1.4/runtime-rocm101/activate_rocm101.sh
  python3 F/analysis/f11_v16/figures/plot_f11_foundational.py

The script recomputes aggregates and re-bootstraps the v1.5 WSB CIs from raw
records (candidate_scores_B.csv, asr_repeats_native_B.jsonl,
metric_results_B.jsonl) and requires exact agreement with WSB_BOOTSTRAP_CI.csv.
It also computes F11-derived prompt-cluster bootstrap CIs for RTF summaries
(not preregistered WSB CIs). No GPU is used; no threshold is changed.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent          # F/analysis/f11_v16/figures
F11 = HERE.parent                               # F/analysis/f11_v16
F = HERE.parents[2]                             # F root
CD = F11 / "chart_data"
CD.mkdir(parents=True, exist_ok=True)

SEED = 74074
N_BOOT = 20000
DPI = 300

STAGE_ORDER = ["abc", "semantic", "nar", "vae_decode", "vae_write", "other"]
STAGE_LABELS = {
    "abc": "ABC",
    "semantic": "Semantic",
    "nar": "NAR",
    "vae_decode": "VAE decode",
    "vae_write": "VAE write",
    "other": "Other / overhead",
}
STAGE_COLORS = {
    "abc": "#4C72B0",
    "semantic": "#DD8452",
    "nar": "#55A868",
    "vae_decode": "#C44E52",
    "vae_write": "#8172B3",
    "other": "#BDBDBD",
}
LANG_COLORS = {"en": "#4C72B0", "zh": "#DD8452"}
LANG_LABELS = {"en": "English", "zh": "Chinese"}

METRIC_ORDER = ["PER", "SongBench", "MuQ-MuLan", "AllMusicCaps"]
METRIC_META = {
    "PER": {
        "label": "Phoneme error rate (micro, %)",
        "short": "PER (micro, %)",
        "unit": "percent",
        "direction": "lower_is_better",
        "estimator": "100 * sum(asr_edits) / sum(asr_ref_phonemes)  [micro-averaged]",
        "wsb_statistic": "micro_PER_pct",
        "evaluator_id": "native-vllm-0.36.0+rocm101__wsb_metrics-2026.09.09.2-rocm101-patched-v14",
        "config_id": "qualification-v1.5-native-per",
        "asr_backend": "native-vllm-rocm101-0.36.0",
    },
    "SongBench": {
        "label": "SongBench mean score (0-10)",
        "short": "SongBench (0-10)",
        "unit": "score (0-10)",
        "direction": "higher_is_better",
        "estimator": "arithmetic mean of candidate SongBench values",
        "wsb_statistic": "mean_SongBench",
        "evaluator_id": "wsb_metrics-2026.09.09.2-rocm101-patched-v14",
        "config_id": "qualification-v1.4",
        "asr_backend": "",
    },
    "MuQ-MuLan": {
        "label": "MuQ-MuLan mean cosine similarity",
        "short": "MuQ-MuLan (cosine)",
        "unit": "cosine similarity",
        "direction": "higher_is_better",
        "estimator": "arithmetic mean of candidate MuQ-MuLan values",
        "wsb_statistic": "mean_MuQ-MuLan",
        "evaluator_id": "wsb_metrics-2026.09.09.2-rocm101-patched-v14",
        "config_id": "qualification-v1.4",
        "asr_backend": "",
    },
    "AllMusicCaps": {
        "label": "AllMusicCaps mean cosine similarity",
        "short": "AllMusicCaps (cosine)",
        "unit": "cosine similarity",
        "direction": "higher_is_better",
        "estimator": "arithmetic mean of candidate AllMusicCaps values",
        "wsb_statistic": "mean_AllMusicCaps",
        "evaluator_id": "wsb_metrics-2026.09.09.2-rocm101-patched-v14",
        "config_id": "qualification-v1.4",
        "asr_backend": "",
    },
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read_jsonl(path):
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]


def read_csv(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def write_csv(path, fieldnames, rows):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})


def utc_now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


# ------------------------------------------------------------------ core data
def load_core():
    rtf_rows = read_csv(F / "RTF_FULL_384.csv")
    gens = read_jsonl(F / "generation_runs_B.jsonl")
    cands = read_csv(F / "candidate_scores_B.csv")
    sels = read_csv(F / "selected_192_B.csv")
    wsb_ci = read_csv(F / "WSB_BOOTSTRAP_CI.csv")
    wsb_stats = json.loads((F / "native_v15" / "WSB_STATISTICS.json").read_text())
    return rtf_rows, gens, cands, sels, wsb_ci, wsb_stats


def build_rtf_records(rtf_rows, gens):
    """Per-candidate RTF records recomputed from the raw generation ledger.

    We use raw generation_runs_B.jsonl values (frames, client_wall_s) so the
    statistics are not limited by the 6-8 decimal rounding of RTF_FULL_384.csv;
    we assert agreement with the frozen RTF_FULL_384.csv rtf column.
    """
    if len(rtf_rows) != 384 or len(gens) != 384:
        raise SystemExit("expected 384 RTF rows / 384 generation rows")
    gmap = {g["slot_id"]: g for g in gens}
    if len(gmap) != 384:
        raise SystemExit("generation slot ids not unique")
    out = []
    max_rtf_delta = 0.0
    for r in rtf_rows:
        g = gmap[r["slot_id"]]
        sr = int(g["audio"]["sample_rate"])
        if sr != 48000:
            raise SystemExit("unexpected sample rate " + str(sr))
        audio = int(g["audio"]["frames"]) / 48000.0
        wall = float(g["client_wall_s"])
        rtf = wall / audio
        delta = abs(rtf - float(r["rtf"]))
        max_rtf_delta = max(max_rtf_delta, delta)
        out.append({
            "slot_id": r["slot_id"],
            "prompt_index": int(r["prompt_index"]),
            "candidate_index": int(r["candidate_index"]),
            "language": r["language"],
            "audio_seconds": audio,
            "client_wall_s": wall,
            "rtf": rtf,
            "rtf_lt_1": int(rtf < 1.0),
            "selected_v15_native": r["selected_v15_native"],
            "selected_v14_fallback": r["selected_v14_fallback"],
        })
    if max_rtf_delta > 5.1e-9:
        raise SystemExit("RTF_FULL_384 rtf column disagrees with raw ledger: %r" % max_rtf_delta)
    return out, max_rtf_delta


def _basic_stats(records):
    n = len(records)
    rt = np.array([r["rtf"] for r in records], dtype=float)
    wall = np.array([r["client_wall_s"] for r in records], dtype=float)
    audio = np.array([r["audio_seconds"] for r in records], dtype=float)
    return {
        "n": n,
        "mean_rtf": float(rt.mean()),
        "weighted_rtf": float(wall.sum() / audio.sum()),
        "median_rtf": float(np.quantile(rt, 0.50)),
        "p05_rtf": float(np.quantile(rt, 0.05)),
        "p25_rtf": float(np.quantile(rt, 0.25)),
        "p75_rtf": float(np.quantile(rt, 0.75)),
        "p95_rtf": float(np.quantile(rt, 0.95)),
        "min_rtf": float(rt.min()),
        "max_rtf": float(rt.max()),
        "n_rtf_lt_1": int((rt < 1.0).sum()),
        "share_rtf_lt_1_pct": float(100.0 * (rt < 1.0).mean()),
        "sum_client_wall_s": float(wall.sum()),
        "sum_audio_seconds": float(audio.sum()),
    }


def bootstrap_rtf_ci(records, n_boot=N_BOOT, seed=SEED):
    """F11-derived prompt-clustered, language-stratified percentile bootstrap.

    Resample prompt_index with replacement within each language stratum; include
    all candidate records of a selected prompt; 20,000 resamples; seed 74074.
    Returns CI for mean RTF and weighted (duration-weighted) RTF plus the raw
    bootstrap samples so contrasts can be formed.
    """
    langs = sorted({r["language"] for r in records})
    by = {}
    for i, r in enumerate(records):
        by.setdefault((r["language"], r["prompt_index"]), []).append(i)
    prompt_keys = {lg: sorted({k[1] for k in by if k[0] == lg}) for lg in langs}
    arr_rtf = np.array([r["rtf"] for r in records], dtype=float)
    arr_wall = np.array([r["client_wall_s"] for r in records], dtype=float)
    arr_audio = np.array([r["audio_seconds"] for r in records], dtype=float)

    rng = np.random.default_rng(seed)
    mean_s = np.empty(n_boot)
    wtd_s = np.empty(n_boot)
    for b in range(n_boot):
        sel = []
        for lg in langs:
            ks = np.array(prompt_keys[lg])
            ch = rng.choice(ks, size=len(ks), replace=True)
            for k in ch:
                sel.extend(by[(lg, int(k))])
        mean_s[b] = arr_rtf[sel].mean()
        wtd_s[b] = arr_wall[sel].sum() / arr_audio[sel].sum()
    return {
        "mean_ci_low": float(np.percentile(mean_s, 2.5)),
        "mean_ci_high": float(np.percentile(mean_s, 97.5)),
        "weighted_ci_low": float(np.percentile(wtd_s, 2.5)),
        "weighted_ci_high": float(np.percentile(wtd_s, 97.5)),
        "_mean_samples": mean_s,
        "_weighted_samples": wtd_s,
        "_n_boot": n_boot,
        "_seed": seed,
    }


# ------------------------------------------------------- WSB CI re-bootstrap
RAW_STATS = ["micro_PER_pct", "mean_SongBench", "mean_MuQ-MuLan", "mean_AllMusicCaps"]


def recompute_wsb_from_raw(candidates, asr_repeats, metric_rows, langmap):
    """Recompute candidate PER from 4 repeats + the other three metric values.

    Returns (cand5, best_edits, best_ref, exp_sel, raw_aggregates).
    """
    byslot = {}
    for r in asr_repeats:
        byslot.setdefault(r["slot_id"], []).append(r)
    by_sm = {}
    for m in metric_rows:
        by_sm[(m["slot_id"], m["metric"])] = m
    slot_ids = [c["slot_id"] for c in candidates]
    if len(slot_ids) != 384 or len(set(slot_ids)) != 384:
        raise SystemExit("candidate table is not 384 unique slots")
    cand5 = {}
    best_edits = {}
    best_ref = {}
    for s in slot_ids:
        rs = byslot.get(s, [])
        if len(rs) != 4:
            raise SystemExit("slot %s has %d repeats, expected 4" % (s, len(rs)))
        best = min(rs, key=lambda r: (float(r["per"]), int(r["edits"]),
                                       abs(int(r["hyp_phonemes"]) - int(r["reference_phonemes"])),
                                       int(r["repeat_index"])))
        cand5[s] = {"PER": float(best["per"])}
        best_edits[s] = int(best["edits"])
        best_ref[s] = int(best["reference_phonemes"])
        for mm in ("SongBench", "MuQ-MuLan", "AllMusicCaps"):
            cand5[s][mm] = float(by_sm[(s, mm)]["value"])

    byprompt = {}
    for c in candidates:
        byprompt.setdefault(int(c["prompt_index"]), {})[int(c["candidate_index"])] = c
    exp_sel = {}
    for pi, cc in byprompt.items():
        if set(cc) != {0, 1}:
            raise SystemExit("prompt %d does not have exactly c0/c1" % pi)
        w = min((cc[0], cc[1]), key=lambda c: (float(c["per"]), int(c["asr_edits"]),
                                                abs(int(c["asr_hyp_phonemes"]) - int(c["asr_ref_phonemes"])),
                                                int(c["candidate_index"])))
        exp_sel[pi] = w["slot_id"]

    def aggregate(ss):
        e = sum(best_edits[s] for s in ss)
        ref = sum(best_ref[s] for s in ss)
        out = {"n": len(ss), "sum_edits": e, "sum_ref_phonemes": ref,
               "micro_PER_pct": 100.0 * e / ref}
        for mm, nm in (("SongBench", "mean_SongBench"), ("MuQ-MuLan", "mean_MuQ-MuLan"),
                       ("AllMusicCaps", "mean_AllMusicCaps")):
            out[nm] = sum(cand5[s][mm] for s in ss) / len(ss)
        return out

    raw_agg = {"all_384": aggregate(slot_ids), "selected_192": aggregate(list(exp_sel.values()))}
    for lg in ("en", "zh"):
        ss = [s for s in slot_ids if langmap[int(s.split("_p")[1].split("_")[0])] == lg]
        raw_agg["all_384_" + lg] = aggregate(ss)
        raw_agg["selected_" + lg] = aggregate([x for x in exp_sel.values() if x in set(ss)])
    return cand5, best_edits, best_ref, exp_sel, raw_agg


def recompute_wsb_bootstrap(cand5, best_edits, best_ref, exp_sel, byprompt, langmap):
    """Re-run the exact v1.5 prompt-clustered language-stratified bootstrap.

    Uses rng = np.random.default_rng(74074), 20,000 resamples per statistic,
    iteration order = all_384 then selected_192; statistics in RAW_STATS order.
    """
    prompts_by_lang = {}
    for pi in sorted(byprompt):
        prompts_by_lang.setdefault(langmap.get(pi, "?"), []).append(pi)
    prompt_all = {pi: ["B_p%03d_c0" % pi, "B_p%03d_c1" % pi] for pi in byprompt}
    prompt_sel = {pi: [exp_sel[pi]] for pi in exp_sel}

    def micro(ss):
        e = sum(best_edits[s] for s in ss); r = sum(best_ref[s] for s in ss)
        return 100.0 * e / r

    def mean_of(ss, mm):
        return sum(cand5[s][mm] for s in ss) / len(ss)

    funcs = {
        "micro_PER_pct": micro,
        "mean_SongBench": lambda ss: mean_of(ss, "SongBench"),
        "mean_MuQ-MuLan": lambda ss: mean_of(ss, "MuQ-MuLan"),
        "mean_AllMusicCaps": lambda ss: mean_of(ss, "AllMusicCaps"),
    }
    rng = np.random.default_rng(SEED)
    out = {}
    for scope in ("all_384", "selected_192"):
        src = prompt_all if scope == "all_384" else prompt_sel
        all_slots = ([s for pi in sorted(byprompt) for s in src[pi]] if scope == "all_384"
                     else [exp_sel[pi] for pi in sorted(exp_sel)])
        for stat in RAW_STATS:
            fn = funcs[stat]
            point = fn(all_slots)
            vals = []
            for _ in range(N_BOOT):
                pick = []
                for lg, pis in prompts_by_lang.items():
                    arr = np.array(pis)
                    ch = rng.choice(arr, size=len(arr), replace=True)
                    for pi in ch:
                        pick.extend(src.get(int(pi), []))
                vals.append(fn(pick))
            lo, hi = np.percentile(vals, [2.5, 97.5])
            out[(scope, stat)] = (float(point), float(lo), float(hi))
    return out


def check_wsb_ci(recomputed, wsb_ci):
    official = {(r["scope"], r["statistic"]): (float(r["estimate"]), float(r["ci_low"]), float(r["ci_high"]))
                for r in wsb_ci}
    rows = []
    max_delta = 0.0
    for key, (p, lo, hi) in recomputed.items():
        op, olo, ohi = official[key]
        dp, dl, dh = abs(p - op), abs(lo - olo), abs(hi - ohi)
        max_delta = max(max_delta, dp, dl, dh)
        rows.append({
            "scope": key[0], "statistic": key[1],
            "estimate_recomputed": p, "ci_low_recomputed": lo, "ci_high_recomputed": hi,
            "estimate_official": op, "ci_low_official": olo, "ci_high_official": ohi,
            "abs_delta_estimate": dp, "abs_delta_ci_low": dl, "abs_delta_ci_high": dh,
        })
    if len(rows) != 8 or max_delta != 0.0:
        raise SystemExit("WSB bootstrap recompute did not match WSB_BOOTSTRAP_CI.csv: max_delta=%r rows=%d"
                         % (max_delta, len(rows)))
    return rows, max_delta


# --------------------------------------------------------- chart_data tables
F2_SUMMARY_FIELDS = [
    "n_candidates", "n_prompts", "mean_rtf", "mean_rtf_ci95_low", "mean_rtf_ci95_high",
    "weighted_rtf", "weighted_rtf_ci95_low", "weighted_rtf_ci95_high",
    "median_rtf", "p05_rtf", "p25_rtf", "p75_rtf", "p95_rtf", "min_rtf", "max_rtf",
    "n_rtf_lt_1", "share_rtf_lt_1_pct", "sum_client_wall_s", "sum_audio_seconds",
    "ci_method", "ci_n_boot", "ci_seed",
]
F3_SUMMARY_FIELDS = ["language"] + F2_SUMMARY_FIELDS
CI_METHOD = ("F11-derived prompt-clustered, language-stratified percentile bootstrap; "
             "20,000 resamples; seed 74074; not a preregistered WSB CI")


def annotate_rtf_stats(st, ci):
    st = dict(st)
    st["mean_rtf_ci95_low"] = ci["mean_ci_low"]
    st["mean_rtf_ci95_high"] = ci["mean_ci_high"]
    st["weighted_rtf_ci95_low"] = ci["weighted_ci_low"]
    st["weighted_rtf_ci95_high"] = ci["weighted_ci_high"]
    st["ci_method"] = CI_METHOD
    st["ci_n_boot"] = N_BOOT
    st["ci_seed"] = SEED
    st["n_candidates"] = st.pop("n")
    return st


def build_f2_f3_tables(rtf_typed):
    per_song_fields = ["slot_id", "prompt_index", "candidate_index", "language",
                       "audio_seconds", "client_wall_s", "rtf", "rtf_lt_1",
                       "selected_v15_native", "selected_v14_fallback"]
    write_csv(CD / "fig02_rtf_distribution_data.csv", per_song_fields, rtf_typed)
    write_csv(CD / "fig03_rtf_by_language_data.csv", per_song_fields, rtf_typed)

    n = len(rtf_typed)
    arr = np.array([r["rtf"] for r in rtf_typed], dtype=float)
    edges = np.linspace(0.70, 1.25, 31)
    counts, _ = np.histogram(arr, bins=edges)
    hist_rows = []
    for i in range(len(counts)):
        left, right = float(edges[i]), float(edges[i + 1])
        hist_rows.append({"bin_index": i, "bin_left": left, "bin_right": right,
                          "bin_center": (left + right) / 2.0, "count": int(counts[i]),
                          "percent_of_n": 100.0 * counts[i] / n,
                          "density_per_unit": counts[i] / (n * (right - left))})
    write_csv(CD / "fig02_rtf_distribution_histogram.csv",
              ["bin_index", "bin_left", "bin_right", "bin_center", "count", "percent_of_n", "density_per_unit"],
              hist_rows)

    # all-384 summary (with F11-derived bootstrap CI)
    st_all = _basic_stats(rtf_typed)
    st_all["n_prompts"] = len({r["prompt_index"] for r in rtf_typed})
    ci_all = bootstrap_rtf_ci(rtf_typed)
    st_all = annotate_rtf_stats(st_all, ci_all)
    write_csv(CD / "fig02_rtf_distribution_summary.csv", F2_SUMMARY_FIELDS, [st_all])

    # by-language summary
    lang_summary = []
    lang_records = {}
    lang_ci = {}
    for lg in ("en", "zh"):
        rr = [r for r in rtf_typed if r["language"] == lg]
        lang_records[lg] = rr
        st = _basic_stats(rr)
        st["n_prompts"] = len({r["prompt_index"] for r in rr})
        ci = bootstrap_rtf_ci(rr)
        lang_ci[lg] = ci
        st = annotate_rtf_stats(st, ci)
        st["language"] = lg
        lang_summary.append(st)
    write_csv(CD / "fig03_rtf_by_language_summary.csv", F3_SUMMARY_FIELDS, lang_summary)

    # by-language histogram (same edges as fig02)
    counts_en, _ = np.histogram(np.array([r["rtf"] for r in lang_records["en"]]), bins=edges)
    counts_zh, _ = np.histogram(np.array([r["rtf"] for r in lang_records["zh"]]), bins=edges)
    hrows = []
    for i in range(len(edges) - 1):
        left, right = float(edges[i]), float(edges[i + 1])
        hrows.append({"bin_index": i, "bin_left": left, "bin_right": right,
                      "bin_center": (left + right) / 2.0,
                      "count_en": int(counts_en[i]), "count_zh": int(counts_zh[i]),
                      "percent_en": 100.0 * counts_en[i] / len(lang_records["en"]),
                      "percent_zh": 100.0 * counts_zh[i] / len(lang_records["zh"])})
    write_csv(CD / "fig03_rtf_by_language_histogram.csv",
              ["bin_index", "bin_left", "bin_right", "bin_center", "count_en", "count_zh",
               "percent_en", "percent_zh"], hrows)

    # descriptive contrasts (en minus zh); bootstrap CI for independent samples
    en_st = [x for x in lang_summary if x["language"] == "en"][0]
    zh_st = [x for x in lang_summary if x["language"] == "zh"][0]
    d_mean = en_st["mean_rtf"] - zh_st["mean_rtf"]
    d_w = en_st["weighted_rtf"] - zh_st["weighted_rtf"]
    d_mean_s = lang_ci["en"]["_mean_samples"] - lang_ci["zh"]["_mean_samples"]
    d_w_s = lang_ci["en"]["_weighted_samples"] - lang_ci["zh"]["_weighted_samples"]
    crows = [
        {"statistic": "mean_rtf", "en": en_st["mean_rtf"], "zh": zh_st["mean_rtf"],
         "en_minus_zh": d_mean, "ci95_low": float(np.percentile(d_mean_s, 2.5)),
         "ci95_high": float(np.percentile(d_mean_s, 97.5)), "ci_method": CI_METHOD,
         "notes": "independent per-language prompt-cluster bootstrap samples"},
        {"statistic": "weighted_rtf", "en": en_st["weighted_rtf"], "zh": zh_st["weighted_rtf"],
         "en_minus_zh": d_w, "ci95_low": float(np.percentile(d_w_s, 2.5)),
         "ci95_high": float(np.percentile(d_w_s, 97.5)), "ci_method": CI_METHOD,
         "notes": "independent per-language prompt-cluster bootstrap samples"},
        {"statistic": "median_rtf", "en": en_st["median_rtf"], "zh": zh_st["median_rtf"],
         "en_minus_zh": en_st["median_rtf"] - zh_st["median_rtf"], "ci95_low": "",
         "ci95_high": "", "ci_method": "", "notes": "descriptive difference; no interval computed"},
        {"statistic": "share_rtf_lt_1_pct", "en": en_st["share_rtf_lt_1_pct"], "zh": zh_st["share_rtf_lt_1_pct"],
         "en_minus_zh": en_st["share_rtf_lt_1_pct"] - zh_st["share_rtf_lt_1_pct"], "ci95_low": "",
         "ci95_high": "", "ci_method": "", "notes": "descriptive difference; no interval computed"},
    ]
    write_csv(CD / "fig03_rtf_by_language_contrasts.csv",
              ["statistic", "en", "zh", "en_minus_zh", "ci95_low", "ci95_high", "ci_method", "notes"], crows)
    return {"all": st_all, "lang": {"en": en_st, "zh": zh_st},
            "lang_ci": lang_ci, "contrasts": crows}


# ----------------------------------------------------------- fig04 accounting
F4_STAGE_FIELDS = ["stage_id", "stage_label", "seconds", "share_of_client_wall_pct",
                   "share_of_accounted_stage_total_pct"]


def _stage_totals(per_song_rows):
    totals = {}
    for sid in STAGE_ORDER:
        totals[sid] = sum(r["_" + sid] for r in per_song_rows)
    totals["client_wall_s"] = sum(r["client_wall_s"] for r in per_song_rows)
    totals["accounted_stage_total_s"] = sum(totals[sid] for sid in ["abc", "semantic", "nar", "vae_decode", "vae_write"])
    return totals


def build_f4_tables(gens, rtf_typed):
    lang_by_slot = {r["slot_id"]: r["language"] for r in rtf_typed}
    per_song = []
    for g in gens:
        slot = g["slot_id"]
        yt = g["yue2_timing"]
        st = g["yue2_stage_seconds"]
        abc = float(yt["abc"]["seconds"])
        sem = float(yt["semantic"]["seconds"])
        nar = float(st["yue2_nar_seconds"])
        dec = float(st["yue2_vae_decode_seconds"])
        wri = float(st["yue2_vae_write_seconds"])
        wall = float(g["client_wall_s"])
        other = wall - (abc + sem + nar + dec + wri)
        if other < 0:
            raise SystemExit("negative stage residual for " + slot)
        per_song.append({
            "slot_id": slot,
            "prompt_index": int(g["prompt_index"]),
            "candidate_index": int(g["candidate_index"]),
            "language": lang_by_slot[slot],
            "client_wall_s": wall,
            "abc_seconds": abc,
            "semantic_seconds": sem,
            "nar_seconds": nar,
            "vae_decode_seconds": dec,
            "vae_write_seconds": wri,
            "other_seconds": other,
            "_abc": abc, "_semantic": sem, "_nar": nar, "_vae_decode": dec,
            "_vae_write": wri, "_other": other,
        })
    out_fields = ["slot_id", "prompt_index", "candidate_index", "language", "client_wall_s",
                  "abc_seconds", "semantic_seconds", "nar_seconds", "vae_decode_seconds",
                  "vae_write_seconds", "other_seconds"]
    write_csv(CD / "fig04_stage_composition_per_song.csv", out_fields, per_song)

    totals = _stage_totals(per_song)
    accounted = totals["accounted_stage_total_s"]
    comp_rows = []
    for sid in STAGE_ORDER:
        comp_rows.append({
            "stage_id": sid, "stage_label": STAGE_LABELS[sid], "seconds": totals[sid],
            "share_of_client_wall_pct": 100.0 * totals[sid] / totals["client_wall_s"],
            "share_of_accounted_stage_total_pct": 100.0 * totals[sid] / accounted,
        })
    write_csv(CD / "fig04_stage_composition_data.csv", F4_STAGE_FIELDS, comp_rows)

    byl_rows = []
    for lg in ("en", "zh"):
        rr = [r for r in per_song if r["language"] == lg]
        tt = _stage_totals(rr)
        acc = tt["accounted_stage_total_s"]
        nprompt = len({r["prompt_index"] for r in rr})
        for sid in STAGE_ORDER:
            byl_rows.append({
                "language": lg, "n_candidates": len(rr), "n_prompts": nprompt,
                "stage_id": sid, "stage_label": STAGE_LABELS[sid], "seconds": tt[sid],
                "share_of_client_wall_pct": 100.0 * tt[sid] / tt["client_wall_s"],
                "share_of_accounted_stage_total_pct": 100.0 * tt[sid] / acc,
            })
    write_csv(CD / "fig04_stage_composition_by_language.csv",
              ["language", "n_candidates", "n_prompts"] + F4_STAGE_FIELDS, byl_rows)

    summary = {
        "n_candidates": len(per_song),
        "n_prompts": len({r["prompt_index"] for r in per_song}),
        "total_client_wall_s": totals["client_wall_s"],
        "total_accounted_stage_s": accounted,
        "accounted_share_of_client_wall_pct": 100.0 * accounted / totals["client_wall_s"],
        "other_s": totals["other"],
        "other_share_of_client_wall_pct": 100.0 * totals["other"] / totals["client_wall_s"],
        "vae_decode_s": totals["vae_decode"],
        "vae_write_s": totals["vae_write"],
        "vae_decode_plus_write_s": totals["vae_decode"] + totals["vae_write"],
        "vae_decode_plus_write_share_of_client_wall_pct": 100.0 * (totals["vae_decode"] + totals["vae_write"]) / totals["client_wall_s"],
        "note": "exact sums over the 384 build ledger rows; no sampling interval (census accounting)",
    }
    write_csv(CD / "fig04_stage_composition_summary.csv",
              list(summary.keys()), [summary])
    return per_song, comp_rows, byl_rows, summary, totals


# ------------------------------------------------------------- fig12 tables
F12_FIELDS = ["metric", "metric_label", "metric_unit", "direction", "estimator", "wsb_statistic",
              "scope", "n_candidates", "n_prompts", "estimate", "ci_low", "ci_high", "ci_level",
              "n_boot", "seed", "resample_unit", "stratified", "evaluator_id", "config_id",
              "asr_backend", "estimate_recomputed_raw", "ci_low_recomputed_raw",
              "ci_high_recomputed_raw", "recompute_max_abs_delta", "source_ci_file"]


def build_f12_tables(candidates, sels, wsb_ci, wsb_stats, raw_agg, recomputed, check_rows):
    ci_by = {(r["scope"], r["statistic"]): r for r in wsb_ci}
    rec_by = {(r["scope"], r["statistic"]): r for r in check_rows}
    rows = []
    for metric in METRIC_ORDER:
        meta = METRIC_META[metric]
        for scope in ("all_384", "selected_192"):
            c = ci_by[(scope, meta["wsb_statistic"])]
            rc = rec_by[(scope, meta["wsb_statistic"])]
            est = float(c["estimate"]); lo = float(c["ci_low"]); hi = float(c["ci_high"])
            rawv = raw_agg[scope][meta["wsb_statistic"]]
            rows.append({
                "metric": metric, "metric_label": meta["label"], "metric_unit": meta["unit"],
                "direction": meta["direction"], "estimator": meta["estimator"],
                "wsb_statistic": meta["wsb_statistic"], "scope": scope,
                "n_candidates": 384 if scope == "all_384" else 192,
                "n_prompts": 192,
                "estimate": est, "ci_low": lo, "ci_high": hi,
                "ci_level": 0.95, "n_boot": int(c["n_boot"]), "seed": int(c["seed"]),
                "resample_unit": c["unit"], "stratified": c["stratified"],
                "evaluator_id": meta["evaluator_id"], "config_id": meta["config_id"],
                "asr_backend": meta["asr_backend"],
                "estimate_recomputed_raw": rawv,
                "ci_low_recomputed_raw": rc["ci_low_recomputed"],
                "ci_high_recomputed_raw": rc["ci_high_recomputed"],
                "recompute_max_abs_delta": max(rc["abs_delta_estimate"], rc["abs_delta_ci_low"], rc["abs_delta_ci_high"]),
                "source_ci_file": "F/WSB_BOOTSTRAP_CI.csv",
            })
    write_csv(CD / "fig12_four_metric_aggregates_data.csv", F12_FIELDS, rows)

    # per-candidate values backing the aggregates (long table)
    cfields = ["slot_id", "prompt_index", "candidate_index", "language",
               "selected_v15_native", "per", "per_pct", "asr_edits", "asr_ref_phonemes",
               "songbench", "mulan", "allmusiccaps"]
    sel_set = {r["slot_id"] for r in sels}
    # language from RTF_FULL via the rtf_typed table is loaded separately in main;
    # use prompt-index language from candidate-independent language source passed below.
    return rows, cfields, sel_set


def build_f12_candidate_values(candidates, rtf_typed):
    lang_by_slot = {r["slot_id"]: r["language"] for r in rtf_typed}
    rows = []
    for c in candidates:
        rows.append({
            "slot_id": c["slot_id"],
            "prompt_index": int(c["prompt_index"]),
            "candidate_index": int(c["candidate_index"]),
            "language": lang_by_slot[c["slot_id"]],
            "selected_v15_native": c.get("selected", ""),
            "per": float(c["per"]),
            "per_pct": 100.0 * float(c["per"]),
            "asr_edits": int(c["asr_edits"]),
            "asr_ref_phonemes": int(c["asr_ref_phonemes"]),
            "songbench": float(c["songbench"]),
            "mulan": float(c["mulan"]),
            "allmusiccaps": float(c["allmusiccaps"]),
        })
    fields = ["slot_id", "prompt_index", "candidate_index", "language", "selected_v15_native",
              "per", "per_pct", "asr_edits", "asr_ref_phonemes", "songbench", "mulan", "allmusiccaps"]
    write_csv(CD / "fig12_four_metric_per_candidate_values.csv", fields, rows)
    return rows


# --------------------------------------------------------------- plot helpers
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "svg.fonttype": "none",
})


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


# ----------------------------------------------------------------- figure 2
def plot_fig02(rtf_typed, st):
    arr = np.array([r["rtf"] for r in rtf_typed], dtype=float)
    edges = np.linspace(0.70, 1.25, 31)
    counts, _ = np.histogram(arr, bins=edges)

    fig = plt.figure(figsize=(10.8, 7.6))
    gs = fig.add_gridspec(2, 1, height_ratios=[3.0, 1.05], hspace=0.42, top=0.875, bottom=0.15)
    fig.text(0.012, 0.986, "Figure 2 — All 384 candidate songs: real-time factor (RTF) distribution",
             ha="left", va="top", fontsize=14, fontweight="bold")
    fig.text(0.012, 0.931, "RTF = client_wall_s / audio_seconds (48000 Hz); all values from frozen F ledger; lower is faster",
             ha="left", va="top", fontsize=9.0)
    ax = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1], sharex=ax)

    ax.bar(edges[:-1], counts, width=np.diff(edges), align="edge",
           color="#5B8DC9", edgecolor="white", linewidth=0.6, alpha=0.92, label="candidate RTF histogram")

    l_rt = ax.axvline(1.0, color="#333333", ls="--", lw=1.4)
    l_w = ax.axvline(st["weighted_rtf"], color="#DD8452", ls="-", lw=2.0)
    l_m = ax.axvline(st["median_rtf"], color="#C44E52", ls=":", lw=2.0)

    handles = [
        Patch(facecolor="#5B8DC9", label="candidate RTF histogram (30 bins)"),
        l_rt, l_w, l_m,
    ]
    labels = ["candidate RTF histogram (30 bins)",
              "RTF = 1.0 (real-time boundary)",
              "weighted RTF = %.4f" % st["weighted_rtf"],
              "median RTF = %.4f" % st["median_rtf"]]
    ax.legend(handles, labels, loc="upper left", frameon=True, framealpha=0.93,
              edgecolor="#BBBBBB", fontsize=8.0)

    txt = ("n = 384 candidates (192 prompts x c0 / c1)\n"
           "mean RTF = %.4f  [95%% CI %.4f, %.4f]\n"
           "weighted RTF = %.4f  [95%% CI %.4f, %.4f]\n"
           "median = %.4f | P95 = %.4f | range %.4f-%.4f\n"
           "RTF < 1: %d / 384 (%.1f%%)"
           % (st["mean_rtf"], st["mean_rtf_ci95_low"], st["mean_rtf_ci95_high"],
              st["weighted_rtf"], st["weighted_rtf_ci95_low"], st["weighted_rtf_ci95_high"],
              st["median_rtf"], st["p95_rtf"], st["min_rtf"], st["max_rtf"],
              st["n_rtf_lt_1"], st["share_rtf_lt_1_pct"]))
    ax.text(0.985, 0.975, txt, transform=ax.transAxes, ha="right", va="top", fontsize=8.4,
            bbox=dict(boxstyle="round,pad=0.45", fc="white", ec="#999999", alpha=0.95))

    ax.set_ylabel("Candidate songs (count)")
    ax.set_xlim(0.70, 1.30)
    ax.set_ylim(0, max(counts) * 1.30)
    ax.tick_params(labelbottom=False)
    ax.grid(axis="y", alpha=0.25)

    # bottom: mean / weighted with 95% bootstrap CI error bars
    yv = [1.0, 0.0]
    ax2.errorbar([st["mean_rtf"]], [1.0],
                 xerr=[[st["mean_rtf"] - st["mean_rtf_ci95_low"]],
                       [st["mean_rtf_ci95_high"] - st["mean_rtf"]]],
                 fmt="o", color="#4C72B0", ecolor="#4C72B0", capsize=4, lw=1.7, ms=6)
    ax2.errorbar([st["weighted_rtf"]], [0.0],
                 xerr=[[st["weighted_rtf"] - st["weighted_rtf_ci95_low"]],
                       [st["weighted_rtf_ci95_high"] - st["weighted_rtf"]]],
                 fmt="s", color="#DD8452", ecolor="#DD8452", capsize=4, lw=1.7, ms=6)
    ax2.axvline(1.0, color="#333333", ls="--", lw=1.2)
    ax2.set_yticks(yv)
    ax2.set_yticklabels(["mean RTF", "weighted RTF"])
    ax2.set_ylim(-0.6, 1.6)
    ax2.set_xlabel("Real-time factor (client wall seconds per audio second)")
    ax2.set_title("Summary with 95% prompt-cluster bootstrap CI (F11-derived; 20,000 resamples; seed 74,074)",
                  loc="left", fontsize=9.8)
    ax2.grid(axis="x", alpha=0.25)
    ax2.text(0.008, 0.94,
             "mean %.4f [%.4f, %.4f]" % (st["mean_rtf"], st["mean_rtf_ci95_low"], st["mean_rtf_ci95_high"]),
             transform=ax2.transAxes, ha="left", va="top", fontsize=8.3)
    ax2.text(0.008, 0.24,
             "weighted %.4f [%.4f, %.4f]" % (st["weighted_rtf"], st["weighted_rtf_ci95_low"], st["weighted_rtf_ci95_high"]),
             transform=ax2.transAxes, ha="left", va="top", fontsize=8.3)

    fig.text(0.01, 0.012,
             "Sources: F/RTF_FULL_384.csv; F/generation_runs_B.jsonl (raw audio.frames/48000 and client_wall_s). "
             "Intervals are F11-derived prompt-cluster language-stratified percentile bootstrap (20,000 resamples; seed 74,074), not a preregistered WSB CI.\n"
             "Distribution is descriptive; no per-bin interval is claimed. Offline generation RTF includes request round trip; not streaming/full-duplex.",
             fontsize=7.4, ha="left", va="bottom")
    return save_figure(fig, "fig02_rtf_distribution_384")


# ----------------------------------------------------------------- figure 3
def plot_fig03(rtf_typed, st_by_lang, contrasts):
    en = np.array([r["rtf"] for r in rtf_typed if r["language"] == "en"], dtype=float)
    zh = np.array([r["rtf"] for r in rtf_typed if r["language"] == "zh"], dtype=float)
    edges = np.linspace(0.70, 1.25, 31)

    fig = plt.figure(figsize=(10.8, 7.9))
    gs = fig.add_gridspec(2, 2, height_ratios=[2.8, 1.25], hspace=0.52, wspace=0.30, top=0.865, bottom=0.135)
    fig.text(0.012, 0.986, "Figure 3 — Chinese vs English RTF distribution (all 384 candidates)",
             ha="left", va="top", fontsize=14, fontweight="bold")
    fig.text(0.012, 0.938, "RTF = client_wall_s / audio_seconds; dashed line = RTF 1.0 (real-time boundary)",
             ha="left", va="top", fontsize=9.0)
    axh = fig.add_subplot(gs[0, :])
    axm = fig.add_subplot(gs[1, 0])
    axw = fig.add_subplot(gs[1, 1])

    axh.hist(en, bins=edges, histtype="stepfilled", alpha=0.38, color=LANG_COLORS["en"],
             edgecolor=LANG_COLORS["en"], linewidth=1.6, label="English: n=196 candidates / 98 prompts")
    axh.hist(zh, bins=edges, histtype="stepfilled", alpha=0.38, color=LANG_COLORS["zh"],
             edgecolor=LANG_COLORS["zh"], linewidth=1.6, label="Chinese: n=188 candidates / 94 prompts")
    axh.axvline(1.0, color="#333333", ls="--", lw=1.4)
    axh.legend(loc="upper left", frameon=True, framealpha=0.93, edgecolor="#BBBBBB", fontsize=8.3)
    axh.set_ylabel("Candidate songs (count)")
    axh.set_xlim(0.70, 1.30)
    mx = max(np.histogram(en, bins=edges)[0].max(), np.histogram(zh, bins=edges)[0].max())
    axh.set_ylim(0, mx * 1.35)
    axh.grid(axis="y", alpha=0.25)
    axh.tick_params(labelbottom=False)

    en_st = st_by_lang["en"]; zh_st = st_by_lang["zh"]
    txt = ("English: n=196 candidates / 98 prompts; median %.4f\n"
           "    weighted %.4f [95%% CI %.4f, %.4f]; RTF<1 %d/196 (%.1f%%)\n"
           "Chinese: n=188 candidates / 94 prompts; median %.4f\n"
           "    weighted %.4f [95%% CI %.4f, %.4f]; RTF<1 %d/188 (%.1f%%)"
           % (en_st["median_rtf"], en_st["weighted_rtf"], en_st["weighted_rtf_ci95_low"], en_st["weighted_rtf_ci95_high"],
              en_st["n_rtf_lt_1"], en_st["share_rtf_lt_1_pct"],
              zh_st["median_rtf"], zh_st["weighted_rtf"], zh_st["weighted_rtf_ci95_low"], zh_st["weighted_rtf_ci95_high"],
              zh_st["n_rtf_lt_1"], zh_st["share_rtf_lt_1_pct"]))
    axh.text(0.985, 0.975, txt, transform=axh.transAxes, ha="right", va="top", fontsize=7.8,
             bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="#999999", alpha=0.95))

    for ax, key, label in ((axm, "mean_rtf", "Mean RTF"), (axw, "weighted_rtf", "Weighted RTF (sum wall / sum audio)")):
        for xi, lg in ((0, "en"), (1, "zh")):
            s = st_by_lang[lg]
            ax.errorbar([xi], [s[key]],
                        yerr=[[s[key] - s[key + "_ci95_low"]], [s[key + "_ci95_high"] - s[key]]],
                        fmt="o", color=LANG_COLORS[lg], ecolor=LANG_COLORS[lg],
                        capsize=5, lw=1.8, ms=6)
            ax.text(xi, s[key + "_ci95_high"] + 0.006,
                    "%.4f\n[%.4f, %.4f]" % (s[key], s[key + "_ci95_low"], s[key + "_ci95_high"]),
                    ha="center", va="bottom", fontsize=8.0)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["English\n(n=196)", "Chinese\n(n=188)"])
        ax.set_ylabel("RTF")
        ax.set_title(label, loc="left", fontsize=10.5)
        ax.grid(axis="y", alpha=0.25)
        lo = min(st_by_lang["en"][key + "_ci95_low"], st_by_lang["zh"][key + "_ci95_low"])
        hi = max(st_by_lang["en"][key + "_ci95_high"], st_by_lang["zh"][key + "_ci95_high"])
        ax.set_ylim(lo - 0.016, hi + 0.025)
    axm.set_xlim(-0.55, 1.55); axw.set_xlim(-0.55, 1.55)

    c_mean = [c for c in contrasts if c["statistic"] == "mean_rtf"][0]
    c_w = [c for c in contrasts if c["statistic"] == "weighted_rtf"][0]
    contrast_txt = ("English minus Chinese (independent prompt-cluster bootstrap): "
                    "mean RTF %+.4f [%+.4f, %+.4f]; weighted RTF %+.4f [%+.4f, %+.4f]"
                    % (c_mean["en_minus_zh"], c_mean["ci95_low"], c_mean["ci95_high"],
                       c_w["en_minus_zh"], c_w["ci95_low"], c_w["ci95_high"]))
    fig.text(0.01, 0.012,
             "Sources: F/RTF_FULL_384.csv; F/generation_runs_B.jsonl; language from RTF_FULL_384.csv (v1.4 targets_languages). "
             "Intervals: F11-derived 95% prompt-clustered, language-stratified bootstrap (20,000 resamples; seed 74,074), not a preregistered WSB CI.\n"
             + contrast_txt + ". Descriptive distribution; no per-bin interval is claimed. Offline generation; not streaming.",
             fontsize=7.3, ha="left", va="bottom")
    return save_figure(fig, "fig03_rtf_by_language")


# ----------------------------------------------------------------- figure 4
def plot_fig04(comp_rows, byl_rows, summary):
    byid = {r["stage_id"]: r for r in comp_rows}
    bylang = {}
    for r in byl_rows:
        bylang.setdefault(r["language"], {})[r["stage_id"]] = r

    fig = plt.figure(figsize=(13.4, 7.3))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.25], hspace=0.60, top=0.86, bottom=0.15, left=0.075, right=0.70)
    fig.text(0.008, 0.986, "Figure 4 — Time composition across 384 songs: ABC, Semantic, NAR, VAE and other",
             ha="left", va="top", fontsize=14, fontweight="bold")
    fig.text(0.008, 0.938, "Share of total client wall time = 81,364.54 s across 384 candidates; device-reported stage seconds; exact ledger sums (no sampling interval)",
             ha="left", va="top", fontsize=9.0)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])

    def stacked(ax, rowdict, y, height):
        left = 0.0
        for sid in STAGE_ORDER:
            pct = rowdict[sid]["share_of_client_wall_pct"]
            ax.barh([y], [pct], left=left, height=height, color=STAGE_COLORS[sid],
                    edgecolor="white", linewidth=1.2)
            if pct >= 8.0:
                ax.text(left + pct / 2.0, y, "%.2f%%" % pct, ha="center", va="center",
                        color="white", fontsize=9.5, fontweight="bold")
            left += pct

    stacked(ax1, byid, 0, 0.52)
    ax1.set_xlim(0, 100)
    ax1.set_yticks([0])
    ax1.set_yticklabels(["All 384\n(192 prompts)"])
    ax1.set_xlabel("Share of total client wall time (%)")

    stacked(ax2, bylang["en"], 1, 0.55)
    stacked(ax2, bylang["zh"], 0, 0.55)
    ax2.set_xlim(0, 100)
    ax2.set_yticks([1, 0])
    ax2.set_yticklabels(["English\n(n=196; 98 prompts)", "Chinese\n(n=188; 94 prompts)"])
    ax2.set_xlabel("Share of language client wall time (%)")
    ax2.set_title("Stage share by language (share of each language's client wall)", loc="left", fontsize=10.8)
    ax2.grid(axis="x", alpha=0.25)

    handles = []
    labels = []
    for sid in STAGE_ORDER:
        r = byid[sid]
        handles.append(Patch(facecolor=STAGE_COLORS[sid], edgecolor="white"))
        labels.append("%s: %s s (%.2f%%)" % (STAGE_LABELS[sid], format(r["seconds"], ",.1f"),
                                             r["share_of_client_wall_pct"]))
    fig.legend(handles, labels, loc="center left", frameon=False,
               bbox_to_anchor=(0.705, 0.45), fontsize=8.8,
               title="Stage totals (all 384) and share of client wall", title_fontsize=9.2)

    fig.text(0.01, 0.012,
             "Sources: F/generation_runs_B.jsonl (n=384; 192 prompts). ABC and Semantic = yue2_timing.{abc,semantic}.seconds; "
             "NAR = yue2_stage_seconds.yue2_nar_seconds; VAE decode/write = yue2_vae_decode_seconds / yue2_vae_write_seconds.\n"
             "Other = client_wall_s - sum(stages) = %.2f s (%.3f%%); accounted stages = %.2f s (%.3f%%); VAE decode+write = %.2f s (%.3f%% of client wall).\n"
             "By language, VAE decode share of client wall: English %.2f%%, Chinese %.2f%% (small slices are in the legend, not inside the bars)."
             % (summary["other_s"], summary["other_share_of_client_wall_pct"],
                summary["total_accounted_stage_s"], summary["accounted_share_of_client_wall_pct"],
                summary["vae_decode_plus_write_s"], summary["vae_decode_plus_write_share_of_client_wall_pct"],
                [r for r in byl_rows if r["language"] == "en" and r["stage_id"] == "vae_decode"][0]["share_of_client_wall_pct"],
                [r for r in byl_rows if r["language"] == "zh" and r["stage_id"] == "vae_decode"][0]["share_of_client_wall_pct"]),
             fontsize=7.4, ha="left", va="bottom")
    return save_figure(fig, "fig04_stage_time_composition")


# ---------------------------------------------------------------- figure 12
def _fmt_metric(metric, v):
    if metric == "PER":
        return "%.2f" % v
    return "%.3f" % v


def plot_fig12(agg_rows):
    bym = {}
    for r in agg_rows:
        bym.setdefault(r["metric"], {})[r["scope"]] = r

    titles = {
        "PER": "(a) PER — micro-averaged (%)\nlower is better",
        "SongBench": "(b) SongBench — mean score (0–10)\nhigher is better",
        "MuQ-MuLan": "(c) MuQ-MuLan — mean cosine similarity\nhigher is better",
        "AllMusicCaps": "(d) AllMusicCaps — mean cosine similarity\nhigher is better",
    }
    xlabels = {
        "PER": "micro-averaged PER (%)",
        "SongBench": "SongBench mean score (0–10)",
        "MuQ-MuLan": "mean MuQ-MuLan cosine similarity",
        "AllMusicCaps": "mean AllMusicCaps cosine similarity",
    }
    cohort_colors = {"all_384": "#4C72B0", "selected_192": "#DD8452"}
    cohort_marks = {"all_384": "o", "selected_192": "s"}

    fig, axes = plt.subplots(1, 4, figsize=(16.6, 7.6))
    fig.subplots_adjust(left=0.093, right=0.992, top=0.775, bottom=0.275, wspace=0.30)

    for j, metric in enumerate(METRIC_ORDER):
        ax = axes[j]
        rows = bym[metric]
        # zoomed x-range spanning both CIs
        lo = min(rows[s]["ci_low"] for s in ("all_384", "selected_192"))
        hi = max(rows[s]["ci_high"] for s in ("all_384", "selected_192"))
        pad = (hi - lo) * 0.30
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_ylim(-0.55, 1.55)
        ax.axhspan(0.5, 1.5, color="#F2F6FB", zorder=0)

        for yi, scope in ((1, "all_384"), (0, "selected_192")):
            r = rows[scope]
            col = cohort_colors[scope]
            ax.errorbar([r["estimate"]], [yi],
                        xerr=[[r["estimate"] - r["ci_low"]], [r["ci_high"] - r["estimate"]]],
                        fmt=cohort_marks[scope], color=col, ecolor=col,
                        capsize=4, lw=1.9, ms=7.0, zorder=3)
            label = "%s [%s, %s]" % (_fmt_metric(metric, r["estimate"]),
                                       _fmt_metric(metric, r["ci_low"]),
                                       _fmt_metric(metric, r["ci_high"]))
            ax.text(r["estimate"], yi + 0.16, label, ha="center", va="bottom",
                    fontsize=8.1, color=col, zorder=4)

        ax.set_title(titles[metric], loc="left", fontsize=11.2)
        ax.set_xlabel(xlabels[metric], fontsize=9.5)
        ax.grid(axis="x", alpha=0.25)
        ax.tick_params(axis="y", length=0)
        if j == 0:
            ax.set_yticks([0, 1])
            ax.set_yticklabels(["Selected 192\n(n=192; 192 prompts)", "All 384\n(n=384; 192 prompts)"], fontsize=9.2)
        else:
            ax.set_yticks([0, 1])
            ax.set_yticklabels([])
        for tick in ax.get_yticklabels():
            tick.set_color("#333333")

    fig.text(0.006, 0.985,
             "Figure 12 — WildSongBench four-metric aggregates with 95% confidence intervals (v1.5 native-PER dataset)",
             ha="left", va="top", fontsize=15.5, fontweight="bold")
    fig.text(0.006, 0.925,
             "Point = aggregate; horizontal error bars = 95% percentile bootstrap CI (prompt-clustered, language-stratified; 20,000 resamples; seed 74,074; unit = prompt). "
             "n = 384 candidates (all 384) / 192 candidates (selected 192); 192 prompts in both scopes.",
             ha="left", va="top", fontsize=9.3)
    fig.text(0.006, 0.892,
             "x-axes are zoomed to the interval range. PER = native vLLM 0.36.0+rocm101 evaluator (qualification-v1.5-native-per); "
             "SongBench, MuQ-MuLan, AllMusicCaps = v1.4 wsb_metrics evaluator (qualification-v1.4).",
             ha="left", va="top", fontsize=9.0)

    footer = (
        "Evaluator identity — PER: evaluator_id native-vllm-0.36.0+rocm101__wsb_metrics-2026.09.09.2-rocm101-patched-v14; config qualification-v1.5-native-per; asr_backend native-vllm-rocm101-0.36.0. "
        "SongBench / MuQ-MuLan / AllMusicCaps: evaluator_id wsb_metrics-2026.09.09.2-rocm101-patched-v14; config qualification-v1.4.\n"
        "Estimates recomputed from raw (candidate_scores_B.csv, 1536 native ASR repeats, metric_results_B.jsonl) and equal WSB_STATISTICS.json; CIs re-bootstrapped from raw and equal WSB_BOOTSTRAP_CI.csv exactly (max |delta| = 0).\n"
        "Four-metric scope only: Q3O = CANCELLED_BY_USER (not a five-metric WildSongBench). Selected 192 = per-prompt winner by (PER, edits, |hyp-ref|, candidate_index) on native PER. No missing number is claimed."
    )
    fig.text(0.006, 0.012, footer, ha="left", va="bottom", fontsize=7.5)
    return save_figure(fig, "fig12_wsb_four_metric_aggregates")


# ------------------------------------------------------- manifest and README
def compare_aggregates(raw_agg, wsb_stats):
    fields = ["n", "sum_edits", "sum_ref_phonemes", "micro_PER_pct",
              "mean_SongBench", "mean_MuQ-MuLan", "mean_AllMusicCaps"]
    maxd = 0.0
    for scope, ours in raw_agg.items():
        theirs = wsb_stats["aggregates"].get(scope)
        if theirs is None:
            raise SystemExit("scope missing in WSB_STATISTICS: " + scope)
        for k in fields:
            a = ours[k]; b = theirs[k]
            d = abs(float(a) - float(b))
            maxd = max(maxd, d)
    if maxd > 1e-12:
        raise SystemExit("raw aggregate recompute disagrees with WSB_STATISTICS: %r" % maxd)
    return maxd


def load_f10_rtf_cohorts():
    p = F / "analysis" / "f10_v16" / "RTF_COHORTS.json"
    if p.exists():
        return json.loads(p.read_text())
    return None


# ------------------------------------------------------------------- main
def main():
    t0 = time.time()
    rtf_rows, gens, cands, sels, wsb_ci, wsb_stats = load_core()
    rtf_typed, max_rtf_delta = build_rtf_records(rtf_rows, gens)

    langmap = {int(r["prompt_index"]): r["language"] for r in rtf_rows}
    if len(set(langmap.values())) != 2:
        raise SystemExit("expected en/zh language map")

    asr = read_jsonl(F / "asr_repeats_native_B.jsonl")
    mets = read_jsonl(F / "metric_results_B.jsonl")
    if len(asr) != 1536 or len(mets) != 1536:
        raise SystemExit("unexpected raw ledger sizes")

    cand5, best_edits, best_ref, exp_sel, raw_agg = recompute_wsb_from_raw(cands, asr, mets, langmap)
    sel_set_file = {r["slot_id"] for r in sels}
    if set(exp_sel.values()) != sel_set_file:
        raise SystemExit("recomputed selection differs from selected_192_B.csv")
    # candidate_scores_B.csv should agree with the raw-derived per-candidate values
    max_cand_per_delta = max(abs(float(c["per"]) - cand5[c["slot_id"]]["PER"]) for c in cands)
    max_cand_other_delta = max(abs(float(c["songbench"]) - cand5[c["slot_id"]]["SongBench"]) for c in cands)
    if max_cand_per_delta > 1e-15 or max_cand_other_delta > 1e-15:
        raise SystemExit("candidate_scores_B.csv disagrees with raw-derived values")

    byprompt = {}
    for c in cands:
        byprompt.setdefault(int(c["prompt_index"]), {})[int(c["candidate_index"])] = c
    recomputed = recompute_wsb_bootstrap(cand5, best_edits, best_ref, exp_sel, byprompt, langmap)
    check_rows, wsb_boot_max_delta = check_wsb_ci(recomputed, wsb_ci)
    agg_max_delta = compare_aggregates(raw_agg, wsb_stats)

    f23 = build_f2_f3_tables(rtf_typed)
    per_song4, comp_rows, byl_rows, stage_summary, stage_totals = build_f4_tables(gens, rtf_typed)
    agg_rows, _cfields, _sset = build_f12_tables(cands, sels, wsb_ci, wsb_stats, raw_agg, recomputed, check_rows)
    build_f12_candidate_values(cands, rtf_typed)

    wsb_check_doc = {
        "schema": "yue2-v16-f11-wsb-bootstrap-recompute-check/1",
        "created_utc": utc_now(),
        "purpose": "Independent from-raw recomputation of v1.5 WSB aggregates and 95% bootstrap CIs used by figure 12.",
        "source_raw_records": [
            "F/candidate_scores_B.csv", "F/asr_repeats_native_B.jsonl", "F/metric_results_B.jsonl",
            "F/selected_192_B.csv",
        ],
        "official_ci_file": "F/WSB_BOOTSTRAP_CI.csv",
        "official_ci_sha256": sha256(F / "WSB_BOOTSTRAP_CI.csv"),
        "official_statistics_file": "F/native_v15/WSB_STATISTICS.json",
        "official_statistics_sha256": sha256(F / "native_v15" / "WSB_STATISTICS.json"),
        "method": "same prompt-clustered, language-stratified 20,000-resample percentile bootstrap as v1.5 independent recompute; seed 74074; unit=prompt",
        "n_boot": N_BOOT,
        "seed": SEED,
        "n_stats": len(check_rows),
        "bootstrap_max_abs_delta": wsb_boot_max_delta,
        "bootstrap_all_match": wsb_boot_max_delta == 0.0,
        "aggregate_max_abs_delta": agg_max_delta,
        "aggregate_all_match": agg_max_delta <= 1e-12,
        "aggregates_checked": sorted(raw_agg.keys()),
        "bootstrap_rows": check_rows,
    }
    (CD / "fig12_bootstrap_recompute_check.json").write_text(json.dumps(wsb_check_doc, indent=2) + chr(10))

    # ---- figures ----
    png2, svg2 = plot_fig02(rtf_typed, f23["all"])
    png3, svg3 = plot_fig03(rtf_typed, f23["lang"], f23["contrasts"])
    png4, svg4 = plot_fig04(comp_rows, byl_rows, stage_summary)
    png12, svg12 = plot_fig12(agg_rows)

    dims2 = png_dims(png2); dims3 = png_dims(png3); dims4 = png_dims(png4); dims12 = png_dims(png12)

    def rel(p):
        return Path(p).resolve().relative_to(F).as_posix()

    # ---- README_DATA_SOURCES.md ----
    inputs = {
        "RTF_FULL_384.csv": sha256(F / "RTF_FULL_384.csv"),
        "generation_runs_B.jsonl": sha256(F / "generation_runs_B.jsonl"),
        "candidate_scores_B.csv": sha256(F / "candidate_scores_B.csv"),
        "selected_192_B.csv": sha256(F / "selected_192_B.csv"),
        "WSB_BOOTSTRAP_CI.csv": sha256(F / "WSB_BOOTSTRAP_CI.csv"),
        "native_v15/WSB_STATISTICS.json": sha256(F / "native_v15" / "WSB_STATISTICS.json"),
        "asr_repeats_native_B.jsonl": sha256(F / "asr_repeats_native_B.jsonl"),
        "metric_results_B.jsonl": sha256(F / "metric_results_B.jsonl"),
    }
    readme = []
    readme.append("# F11 v1.6 foundational figure data — sources and definitions")
    readme.append("")
    readme.append("Generated by analysis/f11_v16/figures/plot_f11_foundational.py (reproducible; single script).")
    readme.append("Scope: F11 v1.6 foundational figures 2, 3, 4 and 12; four-metric scope only; Q3O CANCELLED_BY_USER; no new measurement.")
    readme.append("")
    readme.append("## Input sources (read-only; sha256)")
    readme.append("")
    readme.append("| Input | sha256 |")
    readme.append("|---|---|")
    for k, v in inputs.items():
        readme.append("| F/%s | %s |" % (k, v))
    readme.append("")
    readme.append("The language of each candidate (196 en / 188 zh; 98 / 94 prompts) comes from the language column")
    readme.append("of F/RTF_FULL_384.csv, which is inherited from D/protocol/targets_languages.json.")
    readme.append("")
    readme.append("## Common definitions")
    readme.append("")
    readme.append("- audio_seconds = audio.frames / 48000 (sample rate verified 48000 for all 384).")
    readme.append("- rtf = client_wall_s / audio_seconds; lower is faster. Offline generation; includes request round trip.")
    readme.append("- weighted_rtf = sum(client_wall_s) / sum(audio_seconds); mean_rtf = arithmetic mean of the 384 per-candidate rtf.")
    readme.append("- quantiles: numpy linear interpolation (type 7), k = (n-1)*p/100.")
    readme.append("- F11-derived RTF CI: prompt-clustered, language-stratified percentile bootstrap; 20,000 resamples; seed 74,074;")
    readme.append("  prompt_index sampled with replacement within each language stratum; both candidates of a sampled prompt included.")
    readme.append("  This is NOT the preregistered WSB CI (which exists only for the four-metric aggregates).")
    readme.append("- WSB 4-metric CI: 95% percentile bootstrap, prompt unit, language-stratified, n_boot=20,000, seed 74,074 (F/WSB_BOOTSTRAP_CI.csv);")
    readme.append("  re-bootstrapped from raw in this script and matched exactly (max |delta| = 0).")
    readme.append("")
    readme.append("## Figure 2 — 384-song RTF distribution")
    readme.append("")
    readme.append("Files: fig02_rtf_distribution_data.csv (384 rows), fig02_rtf_distribution_histogram.csv (30 bins on [0.70,1.25)), fig02_rtf_distribution_summary.csv.")
    readme.append("n = 384 candidates = 192 prompts x c0/c1. Histogram is all 384 candidates, not only selected winners.")
    readme.append("n_rtf_lt_1 = 308/384 (80.2%). The summary includes F11-derived 95% bootstrap CI for mean and weighted RTF.")
    readme.append("Vertical lines: RTF=1.0 boundary; weighted RTF; median RTF. No per-bin interval is claimed.")
    readme.append("")
    readme.append("## Figure 3 — Chinese vs English RTF distribution")
    readme.append("")
    readme.append("Files: fig03_rtf_by_language_data.csv (384 rows), fig03_rtf_by_language_histogram.csv, fig03_rtf_by_language_summary.csv, fig03_rtf_by_language_contrasts.csv.")
    readme.append("English: n=196 candidates / 98 prompts. Chinese: n=188 candidates / 94 prompts. Same 30-bin histogram edges as figure 2.")
    readme.append("Contrasts = en minus zh; CIs from independent per-language prompt-cluster bootstrap samples; median/share differences are descriptive only.")
    readme.append("")
    readme.append("## Figure 4 — ABC / Semantic / NAR / VAE time composition")
    readme.append("")
    readme.append("Files: fig04_stage_composition_data.csv (all-384 stage totals), fig04_stage_composition_by_language.csv, fig04_stage_composition_per_song.csv (384 rows), fig04_stage_composition_summary.csv.")
    readme.append("- ABC = yue2_timing.abc.seconds; Semantic = yue2_timing.semantic.seconds.")
    readme.append("- NAR = yue2_stage_seconds.yue2_nar_seconds; VAE decode = yue2_stage_seconds.yue2_vae_decode_seconds; VAE write = yue2_stage_seconds.yue2_vae_write_seconds.")
    readme.append("- other = client_wall_s - (ABC + Semantic + NAR + VAE decode + VAE write).")
    readme.append("- share_of_client_wall_pct = 100 * stage seconds / sum(client_wall_s) (= 81364.53792 s over 384);")
    readme.append("  share_of_accounted_stage_total_pct = 100 * stage seconds / (sum of the five stages = 81287.95289932583 s).")
    readme.append("- These are exact census sums over 384 ledger rows: no sampling interval (error bars are not applicable).")
    readme.append("- The decode-only share of audio is 3.54% (denominator = audio_seconds 86728.528 s); decode-only share of client wall is 3.77%;")
    readme.append("  decode+write is 3.84% of client wall (3.60% of audio). Do not mix denominators.")
    readme.append("")
    readme.append("## Figure 12 — WildSongBench four-metric aggregates with 95% CIs")
    readme.append("")
    readme.append("Files: fig12_four_metric_aggregates_data.csv (8 rows = 4 metrics x 2 scopes), fig12_four_metric_per_candidate_values.csv (384 rows), fig12_bootstrap_recompute_check.json.")
    readme.append("Metrics: PER micro = 100*sum(asr_edits)/sum(asr_ref_phonemes); SongBench, MuQ-MuLan, AllMusicCaps = arithmetic mean of candidate values.")
    readme.append("Scopes: all_384 = both candidates per prompt (n=384); selected_192 = per-prompt winner by (PER, asr_edits, |hyp-ref|, candidate_index) on native PER (n=192).")
    readme.append("Evaluator identity — PER: native-vllm-0.36.0+rocm101__wsb_metrics-2026.09.09.2-rocm101-patched-v14, config qualification-v1.5-native-per, asr_backend native-vllm-rocm101-0.36.0.")
    readme.append("SongBench / MuQ-MuLan / AllMusicCaps: wsb_metrics-2026.09.09.2-rocm101-patched-v14, config qualification-v1.4.")
    readme.append("CI: F/WSB_BOOTSTRAP_CI.csv (same values re-bootstrapped from raw; max |delta| = 0). x-axes are zoomed to the CI range.")
    readme.append("Four-metric scope only: Q3O has 0 rows and is CANCELLED_BY_USER; this is not a five-metric WildSongBench.")
    readme.append("")
    readme.append("## Sources of every chart_data file")
    readme.append("")
    readme.append("All files under analysis/f11_v16/chart_data were produced by plot_f11_foundational.py from the inputs listed above.")
    readme.append("See FIGURES_MANIFEST.json (in figures/) for per-figure source CSV lists and sha256 values.")
    (CD / "README_DATA_SOURCES.md").write_text(chr(10).join(readme) + chr(10))

    # ---- figure records ----
    fig_records = [
        {
            "figure_number": 2,
            "id": "fig02_rtf_distribution_384",
            "title": "Figure 2 — All 384 candidate songs: real-time factor (RTF) distribution",
            "question": "How is RTF distributed across all 384 candidate generations?",
            "png": rel(png2), "svg": rel(svg2), "png_dpi": DPI,
            "png_pixels": [int(dims2[0]), int(dims2[1])],
            "source_csv": [rel(CD / "fig02_rtf_distribution_data.csv"),
                           rel(CD / "fig02_rtf_distribution_histogram.csv"),
                           rel(CD / "fig02_rtf_distribution_summary.csv")],
            "n": {"candidates": 384, "prompts": 192},
            "units": "RTF = client_wall_s / audio_seconds (dimensionless; lower is faster)",
            "error_bars": "95% prompt-clustered, language-stratified bootstrap CI for mean and weighted RTF (F11-derived; 20,000 resamples; seed 74,074); histogram has no per-bin interval",
            "sources": ["F/RTF_FULL_384.csv", "F/generation_runs_B.jsonl"],
            "notes": ["30 histogram bins on [0.70,1.25); all 384 candidates (not only selected winners)",
                      "RTF<1: 308/384 (80.2%); weighted RTF 0.93815195; median 0.91088210; P95 1.10616593",
                      "RTF = client_wall_s / (audio.frames/48000); offline generation, client_wall_s includes request round trip"],
        },
        {
            "figure_number": 3,
            "id": "fig03_rtf_by_language",
            "title": "Figure 3 — Chinese vs English RTF distribution (all 384 candidates)",
            "question": "How does the RTF distribution differ between Chinese and English candidate songs?",
            "png": rel(png3), "svg": rel(svg3), "png_dpi": DPI,
            "png_pixels": [int(dims3[0]), int(dims3[1])],
            "source_csv": [rel(CD / "fig03_rtf_by_language_data.csv"),
                           rel(CD / "fig03_rtf_by_language_histogram.csv"),
                           rel(CD / "fig03_rtf_by_language_summary.csv"),
                           rel(CD / "fig03_rtf_by_language_contrasts.csv")],
            "n": {"candidates": 384, "prompts": 192,
                  "en": {"candidates": 196, "prompts": 98}, "zh": {"candidates": 188, "prompts": 94}},
            "units": "RTF = client_wall_s / audio_seconds (dimensionless; lower is faster)",
            "error_bars": "95% prompt-clustered within-language bootstrap CI for mean and weighted RTF; en-minus-zh contrast CI from independent per-language bootstrap samples (F11-derived; 20,000 resamples; seed 74,074)",
            "sources": ["F/RTF_FULL_384.csv", "F/generation_runs_B.jsonl"],
            "notes": ["overlaid 30-bin histograms (same edges as figure 2); dashed line = RTF 1.0",
                      "English n=196 / 98 prompts; Chinese n=188 / 94 prompts",
                      "median/share contrasts are descriptive; no interval computed for them"],
        },
        {
            "figure_number": 4,
            "id": "fig04_stage_time_composition",
            "title": "Figure 4 — Time composition across 384 songs: ABC, Semantic, NAR, VAE and other",
            "question": "How is the 384-song client wall time composed across ABC, Semantic, NAR and VAE stages?",
            "png": rel(png4), "svg": rel(svg4), "png_dpi": DPI,
            "png_pixels": [int(dims4[0]), int(dims4[1])],
            "source_csv": [rel(CD / "fig04_stage_composition_data.csv"),
                           rel(CD / "fig04_stage_composition_by_language.csv"),
                           rel(CD / "fig04_stage_composition_per_song.csv"),
                           rel(CD / "fig04_stage_composition_summary.csv")],
            "n": {"candidates": 384, "prompts": 192},
            "units": "seconds and share of total client wall time (%)",
            "error_bars": "not applicable: exact census sums over all 384 ledger rows; no sampling interval",
            "sources": ["F/generation_runs_B.jsonl", "F/RTF_FULL_384.csv (language)"],
            "notes": ["ABC 14.52%, Semantic 52.67%, NAR 28.88%, VAE decode 3.77%, VAE write 0.07%, other 0.09% of client wall",
                      "share denominator = sum(client_wall_s) = 81364.53792 s; accounted stages 81287.952899 s (99.906%); other 76.585021 s (0.094%)",
                      "decode+write share of client wall 3.84% (of audio 3.60%); do not mix denominators"],
        },
        {
            "figure_number": 12,
            "id": "fig12_wsb_four_metric_aggregates",
            "title": "Figure 12 — WildSongBench four-metric aggregates with 95% confidence intervals (v1.5 native-PER dataset)",
            "question": "What are the four formal metric aggregates (all 384 candidates and selected 192) and their 95% confidence intervals?",
            "png": rel(png12), "svg": rel(svg12), "png_dpi": DPI,
            "png_pixels": [int(dims12[0]), int(dims12[1])],
            "source_csv": [rel(CD / "fig12_four_metric_aggregates_data.csv"),
                           rel(CD / "fig12_four_metric_per_candidate_values.csv"),
                           rel(CD / "fig12_bootstrap_recompute_check.json")],
            "n": {"all_384": {"candidates": 384, "prompts": 192},
                  "selected_192": {"candidates": 192, "prompts": 192},
                  "native_asr_repeats": 1536, "metric_rows": 1536},
            "units": "PER = micro-averaged %; SongBench = mean score (0-10); MuQ-MuLan and AllMusicCaps = mean cosine similarity",
            "error_bars": "95% percentile bootstrap CI, prompt-clustered language-stratified, n_boot=20,000, seed=74,074, unit=prompt; taken from F/WSB_BOOTSTRAP_CI.csv and exactly re-bootstrapped from raw (max abs delta = 0)",
            "sources": ["F/WSB_BOOTSTRAP_CI.csv", "F/native_v15/WSB_STATISTICS.json",
                        "F/candidate_scores_B.csv", "F/asr_repeats_native_B.jsonl", "F/metric_results_B.jsonl"],
            "evaluator_identity": {
                "PER": "native-vllm-0.36.0+rocm101__wsb_metrics-2026.09.09.2-rocm101-patched-v14 / qualification-v1.5-native-per / asr_backend native-vllm-rocm101-0.36.0",
                "SongBench": "wsb_metrics-2026.09.09.2-rocm101-patched-v14 / qualification-v1.4",
                "MuQ-MuLan": "wsb_metrics-2026.09.09.2-rocm101-patched-v14 / qualification-v1.4",
                "AllMusicCaps": "wsb_metrics-2026.09.09.2-rocm101-patched-v14 / qualification-v1.4",
            },
            "notes": ["four-metric scope only; Q3O CANCELLED_BY_USER (0 rows), not a five-metric WildSongBench",
                      "selected_192 = per-prompt winner by (PER, asr_edits, |hyp-ref|, candidate_index) on native PER",
                      "x-axes are zoomed to the CI range; estimates ground-truthed from raw records; no missing number claimed"],
        },
    ]

    # ---- all file hashes, manifest ----
    files = []
    for p in sorted(list(CD.iterdir()) + list(HERE.iterdir())):
        if not p.is_file() or p.name == "FIGURES_MANIFEST.json":
            continue
        files.append({"path": rel(p), "bytes": p.stat().st_size, "sha256": sha256(p)})
    files.sort(key=lambda x: x["path"])

    manifest = {
        "schema": "yue2-v16-f11-foundational-figures-manifest/1",
        "created_utc": utc_now(),
        "campaign": "YUE2-INT8-1.6-RX7900XTX-BLOG-FINAL",
        "scope": "F11 v1.6 foundational figures 2, 3, 4, 12 (data-figure deliverables only; four-metric WSB scope; Q3O CANCELLED_BY_USER).",
        "owner": "F11 data-figures (f10-metrics extension)",
        "root": str(F),
        "figures_dir": rel(HERE),
        "chart_data_dir": rel(CD),
        "script": rel(HERE / "plot_f11_foundational.py"),
        "run_command": "source /home/rocm/yue2-int8-blog-1.4/runtime-rocm101/activate_rocm101.sh && python3 " + rel(HERE / "plot_f11_foundational.py"),
        "environment": {"python": "3.12.3", "numpy": "2.5.3", "matplotlib": "3.11.2", "backend": "Agg", "png_dpi": DPI},
        "input_hashes": inputs,
        "figures": fig_records,
        "chart_data_files": [rel(p) for p in sorted(CD.iterdir()) if p.is_file()],
        "files": files,
        "verification": {
            "candidate_rows": 384,
            "prompt_count": 192,
            "native_asr_repeats": len(asr),
            "metric_rows": len(mets),
            "selected_rows": len(sels),
            "rtf_rows": len(rtf_typed),
            "wsb_ci_bootstrap_rows": len(check_rows),
            "wsb_ci_bootstrap_max_abs_delta": wsb_boot_max_delta,
            "wsb_ci_bootstrap_all_match": wsb_boot_max_delta == 0.0,
            "wsb_aggregate_max_abs_delta": agg_max_delta,
            "wsb_aggregate_all_match": agg_max_delta <= 1e-12,
            "candidate_scores_vs_raw_max_abs_delta_per": max_cand_per_delta,
            "rtf_full_vs_raw_max_abs_delta": max_rtf_delta,
            "selection_recomputed_equals_selected_192": set(exp_sel.values()) == sel_set_file,
            "rtf_summary_matches_f10_RTF_COHORTS": None,
        },
        "caveats": [
            "No new GPU measurement; all RTF/stage values come from the frozen v1.4/v1.5 generation ledger (one row per slot).",
            "RTF bootstrap CIs are F11-derived descriptive intervals and are not preregistered WSB CIs.",
            "Four-metric scope only: Q3O CANCELLED_BY_USER; no five-metric WildSongBench claim.",
            "PER uses the native vLLM 0.36.0+rocm101 evaluator; SongBench/MuQ-MuLan/AllMusicCaps use the v1.4 wsb_metrics evaluator. They are separate evaluator identities.",
            "Selected_192 equals selected_v15_native (v16 final); no accepted v1.6 production change exists at this snapshot."
        ],
        "chart_data_readme": rel(CD / "README_DATA_SOURCES.md"),
        "elapsed_seconds": None,
    }

    # cross-check against F10 RTF_COHORTS.json if present
    f10 = load_f10_rtf_cohorts()
    if f10 is not None:
        chk = (abs(f10["cohorts"]["all_384"]["weighted_rtf"] - f23["all"]["weighted_rtf"]) < 1e-15
               and abs(f10["cohorts"]["all_384"]["p50_rtf"] - f23["all"]["median_rtf"]) < 1e-15)
        manifest["verification"]["rtf_summary_matches_f10_RTF_COHORTS"] = bool(chk)

    manifest["elapsed_seconds"] = round(time.time() - t0, 1)
    (HERE / "FIGURES_MANIFEST.json").write_text(json.dumps(manifest, indent=2) + chr(10))

    print(json.dumps({
        "status": "F11_FOUNDATIONAL_FIGURES_COMPLETE",
        "figures": [f["id"] for f in fig_records],
        "manifest": str(HERE / "FIGURES_MANIFEST.json"),
        "n_files": len(files),
        "wsb_bootstrap_max_abs_delta": wsb_boot_max_delta,
        "aggregate_max_abs_delta": agg_max_delta,
        "elapsed_seconds": manifest["elapsed_seconds"],
    }, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
