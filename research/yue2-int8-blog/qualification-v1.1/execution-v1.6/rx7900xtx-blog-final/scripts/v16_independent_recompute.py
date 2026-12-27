#!/usr/bin/env python3
"""SECOND independent CPU validator for v1.6 F10 (raw records only, no GPU/numpy).

This is a from-scratch second validator (does not import v15_independent_recompute
or the shared v16_f10_metrics_lib).  It recomputes, from raw records only:

  * counts (384 candidates, 1536 native ASR repeats, 1536 metric rows, 192 selected);
  * PER from the 4 native ASR repeats per candidate, and the four metrics;
  * per-prompt selection (frozen tuple rule) and winner-change invariants;
  * RTF from generation_runs_B.jsonl and the three selection cohorts;
  * hashes / audio identity across ledgers.

It then compares everything to the F outputs (candidate_scores_B.csv,
selected_192_B.csv, winner_changes.csv, RTF_FULL_384.csv, RTF_COHORTS.json,
WSB_STATISTICS.json) and writes analysis/f10_v16/INDEPENDENT_RECOMPUTE_V16.json.

Run:  python3 F/scripts/v16_independent_recompute.py
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import statistics
import time
import argparse
from pathlib import Path

F_DEFAULT = Path(__file__).resolve().parents[1]

EXPECTED_INPUT_SHA = {
    "candidate_scores_B.csv": "58b7a00cb9413dc5584d7304a1e4810274475bb4bfc88354e4ff7f458d72f551",
    "selected_192_B.csv": "4a45a0293db63285538235efcc3a5fa473b37507197a3b3fd70ff8cb58235cde",
    "asr_repeats_native_B.jsonl": "2a7c5794822b582bf5699a04906adf4dfd44350baa1120246fc660e7734c9f04",
    "metric_results_B.jsonl": "f466504b32e3591f10cbdcae614052fcc0d42b255991b732679e99c47bb9ae85",
    "generation_runs_B.jsonl": "5d2bfb541f635661349d55c2c0f8bf75c791dc76f9508957b17271c6f2d624c9",
    "v14_fallback_inherited/candidate_scores_B.csv": "70aa37886e1f29818d87732653df99a1e74df5911d6bbceaa4ab85cc30b1b483",
    "v14_fallback_inherited/asr_repeats_B.jsonl": "6464c6fba76da485dbbbf481bc0a7d4e7a1a96c8c63c19fea8946cb9419ec80e",
    "v14_fallback_inherited/metric_results_B.jsonl": "e1e5f3b3a923da9f046d7201ce10b2bfeb571d036d8acbbaaf27143f252e9e58",
    "v14_fallback_inherited/selected_192_B.csv": "aa38276f4916d085816ce16c32366c2165ba4a210c8d63cc578611b2240e5c47",
}

FOUR = ["PER", "SongBench", "MuQ-MuLan", "AllMusicCaps"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read_jsonl(path: Path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def read_csv(path: Path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def percentile_linear(values, p):
    """numpy-default linear percentile, implemented independently."""
    a = sorted(float(v) for v in values)
    n = len(a)
    if n == 1:
        return a[0]
    pos = (n - 1) * p / 100.0
    left = math.floor(pos)
    right = min(left + 1, n - 1)
    w = pos - left
    return a[left] * (1.0 - w) + a[right] * w


def close(a, b, tol=1e-12):
    return abs(float(a) - float(b)) <= tol * max(1.0, abs(float(a)), abs(float(b)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, help="Use a temporary destination to keep the frozen tree clean")
    args = parser.parse_args()
    F = F_DEFAULT
    outdir = F / "analysis" / "f10_v16"
    outdir.mkdir(parents=True, exist_ok=True)

    errors = []
    checks = {}

    def chk(name, ok, detail=None):
        checks[name] = bool(ok)
        if not ok:
            errors.append(name + ((": " + str(detail)) if detail is not None else ""))

    # ---------------- load raw + comparison outputs ----------------
    gens = read_jsonl(F / "generation_runs_B.jsonl")
    asr_n = read_jsonl(F / "asr_repeats_native_B.jsonl")
    asr_f = read_jsonl(F / "v14_fallback_inherited" / "asr_repeats_B.jsonl")
    mets = read_jsonl(F / "metric_results_B.jsonl")
    cand = read_csv(F / "candidate_scores_B.csv")
    cand_fb = read_csv(F / "v14_fallback_inherited" / "candidate_scores_B.csv")
    sel = read_csv(F / "selected_192_B.csv")
    sel_fb = read_csv(F / "v14_fallback_inherited" / "selected_192_B.csv")
    wc = read_csv(F / "winner_changes.csv")
    rtf = read_csv(F / "RTF_FULL_384.csv")
    wsb = json.loads((F / "WSB_STATISTICS.json").read_text())
    first_validator = json.loads((F / "INDEPENDENT_RECOMPUTE.json").read_text())
    cohorts_doc = json.loads((outdir / "RTF_COHORTS.json").read_text())

    # ---------------- input hashes ----------------
    in_sha = {}
    for rel in EXPECTED_INPUT_SHA:
        p = F / rel
        in_sha[rel] = sha256(p) if p.exists() else None
        chk("sha_expected::" + rel, in_sha[rel] == EXPECTED_INPUT_SHA[rel], in_sha[rel])
    for rel in ["winner_changes.csv", "RTF_FULL_384.csv"]:
        in_sha[rel] = sha256(F / rel)

    # ---------------- counts / identity ----------------
    chk("candidate_rows_384", len(cand) == 384, len(cand))
    c_slots = [r["slot_id"] for r in cand]
    chk("candidate_slots_unique_384", len(set(c_slots)) == 384)
    chk("candidate_index_counts_192_192", [sum(1 for r in cand if r["candidate_index"] == "0"),
                                           sum(1 for r in cand if r["candidate_index"] == "1")] == [192, 192])
    pairs = {}
    for r in cand:
        pairs.setdefault(int(r["prompt_index"]), set()).add(int(r["candidate_index"]))
    chk("prompt_pairs_192", len(pairs) == 192 and all(v == {0, 1} for v in pairs.values()))
    chk("slot_id_names_consistent", all(r["slot_id"] == "B_p%03d_c%d" % (int(r["prompt_index"]), int(r["candidate_index"])) for r in cand))

    chk("generation_rows_384_unique", len(gens) == 384 and len({g["slot_id"] for g in gens}) == 384)
    gmap = {g["slot_id"]: g for g in gens}
    chk("generation_slots_equal_candidates", set(gmap) == set(c_slots))

    chk("native_asr_repeats_1536", len(asr_n) == 1536, len(asr_n))
    n_by = {}
    for r in asr_n:
        n_by.setdefault(r["slot_id"], []).append(r)
    chk("native_asr_slots_384", len(n_by) == 384)
    chk("native_asr_4_per_slot", all(len(v) == 4 for v in n_by.values()))
    chk("native_asr_repeat_indices_0_3", all(sorted(int(x["repeat_index"]) for x in v) == [0, 1, 2, 3] for v in n_by.values()))
    chk("native_asr_slots_equal_candidates", set(n_by) == set(c_slots))
    chk("native_asr_backend_all_native", {r.get("asr_backend") for r in asr_n} == {"native-vllm-rocm101-0.36.0"})

    chk("fallback_asr_repeats_1536", len(asr_f) == 1536, len(asr_f))
    f_by = {}
    for r in asr_f:
        f_by.setdefault(r["slot_id"], []).append(r)
    chk("fallback_asr_slots_384", len(f_by) == 384 and set(f_by) == set(c_slots))
    chk("fallback_asr_4_per_slot", all(len(v) == 4 for v in f_by.values()))

    chk("metric_rows_1536", len(mets) == 1536, len(mets))
    m_by_key = {}
    m_by_metric = {m: {} for m in FOUR}
    for r in mets:
        k = (r["slot_id"], r["metric"])
        if k in m_by_key:
            errors.append("duplicate_metric_row::%s::%s" % k)
        m_by_key[k] = r
        if r["metric"] in m_by_metric:
            m_by_metric[r["metric"]][r["slot_id"]] = r
    chk("metric_counts_4x384", all(len(m_by_metric[m]) == 384 for m in FOUR),
        {m: len(m_by_metric[m]) for m in FOUR})
    chk("metric_rows_unique_slot_metric", len(m_by_key) == 1536)
    chk("metric_status_all_complete", all(r.get("status") == "complete" for r in mets))
    chk("q3o_rows_0", sum(1 for r in mets if r.get("metric") == "Q3O") == 0)

    chk("selected_rows_192", len(sel) == 192, len(sel))
    sel_slots = {r["slot_id"] for r in sel}
    chk("selected_slots_unique_192", len(sel_slots) == 192 and sel_slots <= set(c_slots))
    chk("selected_one_per_prompt", len({int(r["prompt_index"]) for r in sel}) == 192)
    chk("v14_selected_rows_192", len(sel_fb) == 192)
    sel_fb_slots = {r["slot_id"] for r in sel_fb}

    # ---------------- PER from native repeats (best-repeat tuple rule) ----------------
    def repeat_key(r):
        return (float(r["per"]), int(r["edits"]), abs(int(r["hyp_phonemes"]) - int(r["reference_phonemes"])), int(r["repeat_index"]))

    def best_of(rs):
        return min(rs, key=repeat_key)

    chk("native_repeat_per_equals_edits_over_ref_1536",
        all(int(r["reference_phonemes"]) > 0 and abs(float(r["per"]) - int(r["edits"]) / int(r["reference_phonemes"])) < 1e-15 for r in asr_n))
    chk("fallback_repeat_per_equals_edits_over_ref_1536",
        all(int(r["reference_phonemes"]) > 0 and abs(float(r["per"]) - int(r["edits"]) / int(r["reference_phonemes"])) < 1e-15 for r in asr_f))

    nbest = {s: best_of(v) for s, v in n_by.items()}
    fbest = {s: best_of(v) for s, v in f_by.items()}

    cby = {r["slot_id"]: r for r in cand}
    chk("candidate_per_matches_native_best_repeat_384",
        all(close(cby[s]["per"], nbest[s]["per"], 1e-15) for s in c_slots))
    chk("candidate_asr_edits_matches_native_best_repeat_384",
        all(int(cby[s]["asr_edits"]) == int(nbest[s]["edits"]) for s in c_slots))
    chk("candidate_ref_phonemes_matches_native_best_repeat_384",
        all(int(cby[s]["asr_ref_phonemes"]) == int(nbest[s]["reference_phonemes"]) for s in c_slots))
    chk("candidate_hyp_phonemes_matches_native_best_repeat_384",
        all(int(cby[s]["asr_hyp_phonemes"]) == int(nbest[s]["hyp_phonemes"]) for s in c_slots))
    chk("candidate_best_repeat_index_matches_384",
        all(str(cby[s].get("asr_best_repeat", "")) == str(nbest[s]["repeat_index"]) for s in c_slots))

    # ---------------- four metrics: recompute values and aggregates ----------------
    chk("metric_PER_value_matches_candidate_384",
        all(close(m_by_metric["PER"][s]["value"], cby[s]["per"], 1e-15) for s in c_slots))
    chk("metric_PER_num_den_matches_384",
        all(int(m_by_metric["PER"][s]["numerator"]) == int(cby[s]["asr_edits"])
            and int(m_by_metric["PER"][s]["denominator"]) == int(cby[s]["asr_ref_phonemes"]) for s in c_slots))

    for m, col in (("SongBench", "songbench"), ("MuQ-MuLan", "mulan"), ("AllMusicCaps", "allmusiccaps")):
        chk("candidate_%s_matches_metric_value_384" % m,
            all(close(cby[s][col], m_by_metric[m][s]["value"], 1e-15) for s in c_slots))

    chk("SongBench_value_equals_subscore_mean_384",
        all(close(m_by_metric["SongBench"][s]["value"], sum(m_by_metric["SongBench"][s]["sub_scores"].values()) / len(m_by_metric["SongBench"][s]["sub_scores"]), 1e-12) for s in c_slots))
    chk("MuQ_value_equals_subscore_mulan_384",
        all(close(m_by_metric["MuQ-MuLan"][s]["value"], m_by_metric["MuQ-MuLan"][s]["sub_scores"]["mulan"], 1e-15) for s in c_slots))
    chk("AllMusicCaps_value_equals_subscore_384",
        all(close(m_by_metric["AllMusicCaps"][s]["value"], m_by_metric["AllMusicCaps"][s]["sub_scores"]["allmusiccaps"], 1e-15) for s in c_slots))

    # evaluator identity separation (formal v1.5 native PER vs v1.4 other-metric scores)
    chk("PER_evaluator_is_native_384", all("native-vllm-0.36.0+rocm101" in m_by_metric["PER"][s]["evaluator_id"] for s in c_slots))
    chk("PER_config_is_native_384", all(m_by_metric["PER"][s]["config_id"] == "qualification-v1.5-native-per" for s in c_slots))
    chk("other_metrics_evaluator_is_v14_384", all("wsb_metrics-2026.09.09.2-rocm101-patched-v14" == m_by_metric[m][s]["evaluator_id"] for m in ["SongBench", "MuQ-MuLan", "AllMusicCaps"] for s in c_slots))

    # ---------------- selection recompute (strict frozen tuple rule) ----------------
    def sel_key(r):
        return (float(r["per"]), int(r["asr_edits"]), abs(int(r["asr_hyp_phonemes"]) - int(r["asr_ref_phonemes"])), int(r["candidate_index"]))

    winners_native = {}
    winners_fallback = {}
    fb_by = {r["slot_id"]: r for r in cand_fb}
    for pi in range(192):
        c0, c1 = cby["B_p%03d_c0" % pi], cby["B_p%03d_c1" % pi]
        winners_native[pi] = c0["slot_id"] if sel_key(c0) < sel_key(c1) else c1["slot_id"]
        d0, d1 = fb_by["B_p%03d_c0" % pi], fb_by["B_p%03d_c1" % pi]
        winners_fallback[pi] = d0["slot_id"] if sel_key(d0) < sel_key(d1) else d1["slot_id"]

    derived_native_set = set(winners_native.values())
    derived_fallback_set = set(winners_fallback.values())
    chk("selection_matches_selected_192", derived_native_set == sel_slots)
    chk("selection_matches_candidate_selected_flag",
        all((cby[s].get("selected", "").lower() == "true") == (s in derived_native_set) for s in c_slots))
    chk("fallback_selection_matches_v14_derived", derived_fallback_set == sel_fb_slots)
    chk("fallback_selected_count_192", len(derived_fallback_set) == 192)

    # candidate PER from fallback raw repeats equals fallback candidate_scores
    chk("fallback_candidate_per_matches_raw_best_repeat_384",
        all(close(fb_by[s]["per"], fbest[s]["per"], 1e-15) and int(fb_by[s]["asr_edits"]) == int(fbest[s]["edits"]) for s in c_slots))

    # ---------------- winner_changes repaired file ----------------
    chk("winner_changes_rows_192", len(wc) == 192 and [int(r["prompt_index"]) for r in wc] == list(range(192)))
    chk("winner_changes_v14_winner_matches_derived_192",
        all(wc[i]["winner_v14_fallback"] == winners_fallback[i] for i in range(192)))
    chk("winner_changes_v15_winner_matches_derived_192",
        all(wc[i]["winner_v15_native"] == winners_native[i] for i in range(192)))
    chk("winner_changes_fallback_c0_per_matches_raw_384",
        all(close(wc[i]["fallback_c0_per"], fbest["B_p%03d_c0" % i]["per"], 1e-15) for i in range(192)))
    chk("winner_changes_fallback_c1_per_matches_raw_384",
        all(close(wc[i]["fallback_c1_per"], fbest["B_p%03d_c1" % i]["per"], 1e-15) for i in range(192)))
    chk("winner_changes_native_c0_per_matches_raw_384",
        all(close(wc[i]["native_c0_per"], nbest["B_p%03d_c0" % i]["per"], 1e-15) for i in range(192)))
    chk("winner_changes_native_c1_per_matches_raw_384",
        all(close(wc[i]["native_c1_per"], nbest["B_p%03d_c1" % i]["per"], 1e-15) for i in range(192)))
    chk("winner_changes_flip_flag_equals_winner_inequality_192",
        all((wc[i]["flip_fallback_to_native"] == "True") == (winners_fallback[i] != winners_native[i]) for i in range(192)))
    chk("winner_changes_flip13_flag_equals_winner_inequality_192",
        all((wc[i]["flip_v13_to_native"] == "True") == (wc[i]["winner_v13_w7900d"] != winners_native[i]) for i in range(192)))
    flips = [i for i in range(192) if wc[i]["flip_fallback_to_native"] == "True"]
    chk("winner_changes_flip_count_55", len(flips) == 55, len(flips))
    chk("winner_changes_flip13_count_79", sum(1 for i in range(192) if wc[i]["flip_v13_to_native"] == "True") == 79)
    symdiff = derived_fallback_set ^ derived_native_set
    chk("selected_symmetric_difference_110", len(symdiff) == 110, len(symdiff))
    chk("selected_intersection_137", len(derived_fallback_set & derived_native_set) == 137)
    chk("selected_union_247", len(derived_fallback_set | derived_native_set) == 247)
    chk("flip_prompts_equal_symdiff_pairs",
        symdiff == {("B_p%03d_c0" % i if winners_fallback[i].endswith("c0") else "B_p%03d_c1" % i) for i in flips}
        | {winners_native[i] for i in flips})

    # ---------------- four-metric aggregate recompute from raw ----------------
    def aggregate(slot_set):
        e = sum(int(nbest[s]["edits"]) for s in slot_set)
        ref = sum(int(nbest[s]["reference_phonemes"]) for s in slot_set)
        out = {"n": len(slot_set), "sum_edits": e, "sum_ref_phonemes": ref,
               "micro_PER_pct": 100.0 * e / ref}
        for m, nm in (("SongBench", "mean_SongBench"), ("MuQ-MuLan", "mean_MuQ-MuLan"), ("AllMusicCaps", "mean_AllMusicCaps")):
            out[nm] = sum(float(m_by_metric[m][s]["value"]) for s in slot_set) / len(slot_set)
            out["n_" + nm.split("_", 1)[1]] = len(slot_set)
        return out

    ag_all = aggregate(set(c_slots))
    ag_sel = aggregate(derived_native_set)

    # language strata from D targets_languages.json (ranked sanity, if available)
    lang_path = F.parents[1] / "execution-v1.4" / "rx7900xtx-wsl2-int8-only" / "protocol" / "targets_languages.json"
    langmap = {}
    if lang_path.exists():
        langmap = {int(x["prompt_index"]): x["lang"] for x in json.loads(lang_path.read_text())}
    ag = {"all_384": ag_all, "selected_192": ag_sel}
    if langmap:
        for lg in ("en", "zh"):
            ss = {s for s in c_slots if langmap[int(cby[s]["prompt_index"])] == lg}
            ag["all_384_" + lg] = aggregate(ss)
            ag["selected_" + lg] = aggregate(ss & derived_native_set)

    # compare our raw aggregates to WSB_STATISTICS.json
    agg_diffs = []
    for scope, ours in ag.items():
        theirs = wsb["aggregates"].get(scope)
        if theirs is None:
            agg_diffs.append((scope, "missing_in_WSB"))
            continue
        for k, v in ours.items():
            tv = theirs.get(k)
            if isinstance(v, float) or isinstance(tv, float):
                if not close(v, tv, 1e-12):
                    agg_diffs.append((scope, k, v, tv))
            elif v != tv:
                agg_diffs.append((scope, k, v, tv))
    chk("raw_aggregates_match_WSB_STATISTICS", len(agg_diffs) == 0, agg_diffs[:5])
    chk("wsb_counts_match_raw", wsb["counts"] == {"candidate_rows": 384, "asr_repeats": 1536, "metric_rows": 1536, "selected_rows": 192, "q3o_rows": 0})
    chk("first_validator_v15_verdict_no_errors", first_validator.get("n_errors") == 0 and "PASS" in str(first_validator.get("verdict")))

    # ---------------- RTF from raw generation ledger ----------------
    chk("rtf_rows_384", len(rtf) == 384 and len({r["slot_id"] for r in rtf}) == 384)
    rt_by = {r["slot_id"]: r for r in rtf}
    chk("rtf_slots_equal_candidates", set(rt_by) == set(c_slots))

    raw_audio = {s: gens[i]["audio"]["frames"] / 48000.0 for i, s in enumerate(gmap)}
    raw_wall = {s: float(gmap[s]["client_wall_s"]) for s in gmap}
    raw_rtf = {s: raw_wall[s] / raw_audio[s] for s in gmap}

    max_rtf_err = max(abs(float(rt_by[s]["rtf"]) - raw_rtf[s]) for s in c_slots)
    chk("rtf_column_matches_raw_within_rounding", max_rtf_err < 5.1e-9, max_rtf_err)
    chk("audio_seconds_matches_frames_48000",
        all(abs(float(rt_by[s]["audio_seconds"]) - raw_audio[s]) <= 5.1e-7 for s in c_slots))

    # cohort flags and membership
    flag_sets = {}
    for fl in ("selected_v14_fallback", "selected_v15_native", "selected_v16_final"):
        fs = {r["slot_id"] for r in rtf if r[fl] == "True"}
        flag_sets[fl] = fs
        chk("rtf_flag_" + fl + "_n192", len(fs) == 192)
    chk("rtf_selected_v14_fallback_set_matches", flag_sets["selected_v14_fallback"] == derived_fallback_set)
    chk("rtf_selected_v15_native_set_matches", flag_sets["selected_v15_native"] == derived_native_set)
    chk("rtf_selected_v16_final_equals_v15", flag_sets["selected_v16_final"] == derived_native_set)

    def rtf_stats(slot_set):
        rt = [raw_rtf[s] for s in slot_set]
        w = [raw_wall[s] for s in slot_set]
        a = [raw_audio[s] for s in slot_set]
        return {
            "n": len(slot_set),
            "weighted_rtf": sum(w) / sum(a),
            "mean_rtf": sum(rt) / len(rt),
            "p50_rtf": percentile_linear(rt, 50),
            "p95_rtf": percentile_linear(rt, 95),
            "min_rtf": min(rt), "max_rtf": max(rt),
            "n_rtf_lt_1": sum(1 for x in rt if x < 1.0),
            "sum_client_wall_s": sum(w), "sum_audio_seconds": sum(a),
        }

    raw_cohorts = {
        "all_384": rtf_stats(set(c_slots)),
        "selected_v14_fallback": rtf_stats(derived_fallback_set),
        "selected_v15_native": rtf_stats(derived_native_set),
        "selected_v16_final": rtf_stats(derived_native_set),
    }
    rtf_diffs = []
    for nm, ours in raw_cohorts.items():
        theirs = cohorts_doc["cohorts"].get(nm, {})
        for k, v in ours.items():
            tv = theirs.get(k)
            if tv is None or (isinstance(v, float) and not close(v, tv, 1e-12)) or (not isinstance(v, float) and v != tv):
                rtf_diffs.append((nm, k, v, tv))
    chk("raw_rtf_cohorts_match_RTF_COHORTS_json", len(rtf_diffs) == 0, rtf_diffs[:5])

    chk("all384_weighted_rtf_0.93815195", round(raw_cohorts["all_384"]["weighted_rtf"], 8) == 0.93815195,
        raw_cohorts["all_384"]["weighted_rtf"])
    chk("v14_selected_weighted_0.93122142", round(raw_cohorts["selected_v14_fallback"]["weighted_rtf"], 8) == 0.93122142)
    chk("v14_selected_rtf_lt1_160", raw_cohorts["selected_v14_fallback"]["n_rtf_lt_1"] == 160)
    chk("v15_selected_weighted_0.92740219", round(raw_cohorts["selected_v15_native"]["weighted_rtf"], 8) == 0.92740219)
    chk("v15_selected_p50_0.90475641", round(raw_cohorts["selected_v15_native"]["p50_rtf"], 8) == 0.90475641)
    chk("v15_selected_p95_1.06144674", round(raw_cohorts["selected_v15_native"]["p95_rtf"], 8) == 1.06144674)
    chk("v15_selected_rtf_lt1_164", raw_cohorts["selected_v15_native"]["n_rtf_lt_1"] == 164)
    chk("all384_rtf_lt1_308", raw_cohorts["all_384"]["n_rtf_lt_1"] == 308)

    # ---------------- audio/hash identity across ledgers ----------------
    sha_mis_gen = [s for s in c_slots if cby[s]["audio_sha256"] != gmap[s]["audio"]["flac_sha256"]]
    chk("candidate_audio_sha_equals_generation_flac_sha_384", len(sha_mis_gen) == 0, sha_mis_gen[:5])
    sha_mis_met = [s for s in c_slots if m_by_metric["PER"][s]["audio_sha256"] != gmap[s]["audio"]["flac_sha256"]]
    chk("metric_PER_audio_sha_equals_generation_flac_sha_384", len(sha_mis_met) == 0, sha_mis_met[:5])
    sha_mis_asr = [r["slot_id"] for r in asr_n if r.get("audio_sha256") != gmap[r["slot_id"]]["audio"]["flac_sha256"]]
    chk("native_asr_audio_sha_equals_generation_flac_sha_1536", len(sha_mis_asr) == 0, sha_mis_asr[:5])
    chk("candidate_audio_seconds_matches_generation",
        all(abs(float(cby[s]["audio_seconds"]) - raw_audio[s]) < 1e-9 for s in c_slots))
    chk("metric_all_audio_sha_equal_candidate",
        all(m_by_metric[m][s]["audio_sha256"] == cby[s]["audio_sha256"] for m in FOUR for s in c_slots))
    chk("native_metric_other_metrics_sha_only_score_source",
        all(m_by_metric[m][s]["audio_sha256"] == cby[s]["audio_sha256"] for m in FOUR for s in c_slots))

    # ---------------- verdict / output ----------------
    n_errors = len(errors)
    doc = {
        "schema": "yue2-v16-f10-independent-recompute/1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "role": "SECOND independent CPU validator for v1.6 F10; reads raw ledgers only and compares to F outputs; does not import v15_independent_recompute or v16_f10_metrics_lib",
        "inputs_sha256": in_sha,
        "counts": {
            "candidate_rows": len(cand),
            "native_asr_repeats": len(asr_n),
            "fallback_asr_repeats": len(asr_f),
            "metric_rows": len(mets),
            "metric_rows_by_metric": {m: len(m_by_metric[m]) for m in FOUR},
            "selected_rows": len(sel),
            "rtf_rows": len(rtf),
            "candidate_metric_values": 4 * len(cand),
            "selected_metric_values": 4 * len(derived_native_set),
            "q3o_rows": 0,
            "winner_changes_rows": len(wc),
            "winner_flips_fallback_to_native": len(flips),
        },
        "checks": checks,
        "errors": errors,
        "n_errors": n_errors,
        "verdict": "PASS" if n_errors == 0 else "FAIL",
        "aggregates_recomputed": ag,
        "aggregates_match_WSB_STATISTICS": len(agg_diffs) == 0,
        "aggregate_diffs": agg_diffs[:20],
        "selection": {
            "rule": "min over candidates of (per, asr_edits, |asr_hyp_phonemes-asr_ref_phonemes|, candidate_index)",
            "selected_v15_native_slots": sorted(derived_native_set),
            "selected_v14_fallback_slots": sorted(derived_fallback_set),
            "symmetric_difference_n": len(symdiff),
            "intersection_n": len(derived_fallback_set & derived_native_set),
            "union_n": len(derived_fallback_set | derived_native_set),
            "flip_prompt_indices": flips,
        },
        "rtf": {
            "formula": "rtf = client_wall_s / (audio.frames / 48000); weighted = sum(client_wall_s)/sum(audio_seconds); P50/P95 linear-interpolated (type 7)",
            "cohorts": raw_cohorts,
        },
        "winner_changes": {
            "repaired_sha256": in_sha["winner_changes.csv"],
            "flip_count": len(flips),
            "flip_prompts": flips,
            "symmetric_difference_slots": len(symdiff),
        },
        "comparison_to_F_outputs": {
            "candidate_scores_sha256": in_sha["candidate_scores_B.csv"],
            "selected_192_sha256": in_sha["selected_192_B.csv"],
            "wsb_aggregates_equal": len(agg_diffs) == 0,
            "wsb_statistics_sha256": sha256(F / "WSB_STATISTICS.json"),
            "first_validator_verdict": first_validator.get("verdict"),
            "first_validator_n_errors": first_validator.get("n_errors"),
            "rtf_cohorts_equal": len(rtf_diffs) == 0,
            "rtf_full_sha256": in_sha["RTF_FULL_384.csv"],
        },
        "outputs": {"this_report": "analysis/f10_v16/INDEPENDENT_RECOMPUTE_V16.json"},
        "commands": "python3 F/scripts/v16_independent_recompute.py",
    }
    out_path = args.out or outdir / "INDEPENDENT_RECOMPUTE_V16.json"
    out_path.write_text(json.dumps(doc, indent=2) + chr(10))

    print(json.dumps({"verdict": doc["verdict"], "n_errors": n_errors, "errors": errors[:20],
                      "n_checks": len(checks), "n_checks_failed": sum(1 for v in checks.values() if not v),
                      "all384_weighted_rtf": raw_cohorts["all_384"]["weighted_rtf"],
                      "v14_weighted_rtf": raw_cohorts["selected_v14_fallback"]["weighted_rtf"],
                      "v15_weighted_rtf": raw_cohorts["selected_v15_native"]["weighted_rtf"],
                      "aggregates_match_wsb": len(agg_diffs) == 0}, indent=1))
    return 0 if n_errors == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
