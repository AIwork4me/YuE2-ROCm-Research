#!/usr/bin/env python3
"""Independent five-metric WildSongBench recompute (PER, SongBench, MuQ-MuLan, AllMusicCaps, Q3O).

Everything is rebuilt from the per-song ledgers; nothing is hard-coded:
  * PER  : 1536 native-vLLM ASR repeats (E/asr_repeats_native_B.jsonl) -> best repeat per candidate by
           (per, edits, |hyp-ref phonemes|, repeat_index) -> per-candidate PER
  * SongBench / MuQ-MuLan / AllMusicCaps : E/metric_results_B.jsonl per-song values
  * Q3O  : F/Q3O_RESULTS_B.jsonl (this run), joined by slot AND FLAC SHA256 (never by slot name alone)
  * Selection (Selected 192) : per prompt, minimum (PER, edits, |hyp-ref|, candidate_index)
  * Aggregation : micro PER = 100*sum(edits)/sum(reference_phonemes); other metrics arithmetic mean;
                  Q3O arithmetic mean per song
  * Bootstrap : 20,000 resamples, seed 74074, prompt as the resampling unit, stratified by language,
                All-384 keeps both candidates of a prompt paired, two-sided 95% percentile CI
Outputs Tables A-F (CSV) + summary + bootstrap CI + selection audit.
"""
from __future__ import annotations

import argparse, csv, json, math, sys
from collections import defaultdict
from pathlib import Path

import numpy as np

METRICS = ("per", "songbench", "mulan", "allmusiccaps", "q3o")
N_BOOT = 20000
SEED = 74074


def read_jsonl(p: Path):
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def write_csv(p: Path, rows, cols=None):
    p.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        p.write_text(""); return
    cols = cols or list(rows[0].keys())
    with p.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore"); w.writeheader(); w.writerows(rows)


def best_repeat_key(r):
    return (r["per"], r["edits"], abs(r["hyp_phonemes"] - r["reference_phonemes"]), r["repeat_index"])


def build_candidates(E: Path, q3o_rows):
    rep = read_jsonl(E / "asr_repeats_native_B.jsonl")
    by_slot = defaultdict(list)
    for r in rep:
        by_slot[r["slot_id"]].append(r)
    per_slot = {}
    audit_repeats = []
    for slot, rs in by_slot.items():
        assert len(rs) == 4 and sorted(r["repeat_index"] for r in rs) == [0, 1, 2, 3], (slot, len(rs))
        assert len({r["reference_phonemes"] for r in rs}) == 1, slot
        ok = [r for r in rs if r.get("status") in (None, "complete")]
        best = min(ok, key=best_repeat_key)
        per_slot[slot] = {"per": best["per"], "edits": best["edits"], "reference_phonemes": best["reference_phonemes"],
                          "hyp_phonemes": best["hyp_phonemes"], "best_repeat": best["repeat_index"], "audio_sha256": best["audio_sha256"],
                          "truncated_best": best.get("truncated"), "prompt_index": best["prompt_index"], "candidate_index": best["candidate_index"], "seed": best["seed"]}
        audit_repeats.append({"slot_id": slot, "n_repeats": len(rs), "best_repeat": best["repeat_index"],
                              "edits_each": [r["edits"] for r in sorted(rs, key=lambda r: r["repeat_index"])],
                              "per_each": [r["per"] for r in sorted(rs, key=lambda r: r["repeat_index"])],
                              "any_truncated": any(r.get("truncated") for r in rs), "all_complete": all(r.get("status") in (None, "complete") for r in rs)})
    mr = read_jsonl(E / "metric_results_B.jsonl")
    by_slot_m = defaultdict(dict)
    for r in mr:
        by_slot_m[r["slot_id"]][r["metric"]] = r
    cands = {}
    for slot, m in by_slot_m.items():
        assert set(m) == {"PER", "SongBench", "MuQ-MuLan", "AllMusicCaps"}, (slot, set(m))
        flac = {x["audio_sha256"] for x in m.values()}
        assert len(flac) == 1, slot
        flac = flac.pop()
        assert m["PER"]["status"] == "complete" and m["SongBench"]["status"] == "complete"
        pr = per_slot[slot]
        # cross-check the per-song PER ledger against the rebuilt best repeat
        assert abs(m["PER"]["value"] - pr["per"]) < 1e-12, (slot, m["PER"]["value"], pr["per"])
        cands[slot] = {"slot_id": slot, "prompt_index": m["PER"]["prompt_index"], "candidate_index": m["PER"]["candidate_index"],
                       "seed": m["PER"]["seed"], "flac_sha256": flac, "language": None,
                       "per": pr["per"], "edits": pr["edits"], "reference_phonemes": pr["reference_phonemes"], "hyp_phonemes": pr["hyp_phonemes"],
                       "best_repeat": pr["best_repeat"], "songbench": m["SongBench"]["value"], "mulan": m["MuQ-MuLan"]["value"],
                       "allmusiccaps": m["AllMusicCaps"]["value"], "q3o": None, "q3o_mp3_sha256": None}
    # languages from the transfer manifest (authoritative zh/en per slot)
    return cands, audit_repeats, len(rep)


def select_winners(cands):
    by_prompt = defaultdict(list)
    for c in cands.values():
        by_prompt[c["prompt_index"]].append(c)
    winners = {}
    for pi, cs in by_prompt.items():
        assert sorted(c["candidate_index"] for c in cs) == [0, 1], pi
        w = min(cs, key=lambda c: (c["per"], c["edits"], abs(c["hyp_phonemes"] - c["reference_phonemes"]), c["candidate_index"]))
        winners[pi] = w["slot_id"]
    return winners


def micro_per(rows):
    e = sum(r["edits"] for r in rows); n = sum(r["reference_phonemes"] for r in rows)
    return 100.0 * e / n if n else None


def mean(rows, k):
    """Arithmetic mean over non-None cells; None (never NaN) when a metric has no data."""
    v = [r[k] for r in rows if r[k] is not None]
    return (sum(v) / len(v)) if v else None


def metric_status(rows, k, expected):
    n = sum(1 for r in rows if r[k] is not None)
    return "COMPLETE" if n == expected else ("PENDING" if n == 0 else f"PARTIAL {n}/{expected}")


def bootstrap(rows, strat_key, lang_of, n_boot=N_BOOT, seed=SEED, selected=False):
    """Prompt-stratified (by language) bootstrap. rows: candidates of the population.
    For All-384, both candidates of a prompt stay paired (prompt-level resampling)."""
    rng = np.random.default_rng(seed)
    by_lang = defaultdict(lambda: defaultdict(list))
    lget = lang_of if callable(lang_of) else (lambda p: lang_of[p])
    for r in rows:
        by_lang[lget(r["prompt_index"])][r["prompt_index"]].append(r)
    stats = {k: [] for k in METRICS}
    # pre-pack per prompt
    packed = {}
    for lang, prompts in by_lang.items():
        pids = sorted(prompts)
        per_e = np.array([sum(r["edits"] for r in prompts[p]) for p in pids])
        per_n = np.array([sum(r["reference_phonemes"] for r in prompts[p]) for p in pids])
        per_cnt = np.array([len(prompts[p]) for p in pids])
        song = np.array([sum(r["songbench"] for r in prompts[p]) for p in pids])
        mul = np.array([sum(r["mulan"] for r in prompts[p]) for p in pids])
        amc = np.array([sum(r["allmusiccaps"] for r in prompts[p]) for p in pids])
        q3o = np.array([sum((r["q3o"] or 0) for r in prompts[p]) for p in pids])
        q3o_n = np.array([sum(1 for r in prompts[p] if r["q3o"] is not None) for p in pids])
        packed[lang] = (pids, per_e, per_n, per_cnt, song, mul, amc, q3o, q3o_n)
    E = {k: np.zeros(n_boot) for k in ("e", "n", "cnt", "song", "mul", "amc", "q3o", "q3on")}
    for lang, (pids, per_e, per_n, per_cnt, song, mul, amc, q3o, q3o_n) in packed.items():
        idx = rng.integers(0, len(pids), size=(n_boot, len(pids)))
        E["e"] += per_e[idx].sum(1); E["n"] += per_n[idx].sum(1); E["cnt"] += per_cnt[idx].sum(1)
        E["song"] += song[idx].sum(1); E["mul"] += mul[idx].sum(1); E["amc"] += amc[idx].sum(1); E["q3o"] += q3o[idx].sum(1); E["q3on"] += q3o_n[idx].sum(1)
    draws = {"per": 100.0 * E["e"] / E["n"], "songbench": E["song"] / E["cnt"], "mulan": E["mul"] / E["cnt"],
             "allmusiccaps": E["amc"] / E["cnt"]}
    ci = {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for k, v in draws.items()}
    # Q3O: no data -> no interval (never [0, 0]); a resample with zero Q3O cells is skipped, and if
    # every resample is empty the CI is undefined
    if E["q3on"].min() > 0 and q3o_n.sum() > 0:
        q = E["q3o"] / np.maximum(E["q3on"], 1)
        q = q[E["q3on"] > 0]
        ci["q3o"] = (float(np.percentile(q, 2.5)), float(np.percentile(q, 97.5))) if len(q) else None
    else:
        ci["q3o"] = None
    return ci


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--e", required=True, help="E dir (v1.5 final qualification)")
    ap.add_argument("--manifest", required=True, help="Q3O_AUDIO_TRANSFER_MANIFEST.csv (language + identity)")
    ap.add_argument("--q3o-results", required=True, help="F/Q3O_RESULTS_B.jsonl")
    ap.add_argument("--selected-ref", default="", help="E/selected_192_B.csv to cross-check")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    E, out = Path(a.e), Path(a.out); out.mkdir(parents=True, exist_ok=True)
    man = {r["slot_id"]: r for r in csv.DictReader(open(a.manifest, newline="", encoding="utf-8"))}
    q3o = read_jsonl(Path(a.q3o_results))
    cands, audit_repeats, n_rep = build_candidates(E, q3o)
    for slot, c in cands.items():
        c["language"] = man[slot]["lang"]
        assert man[slot]["flac_sha256"] == c["flac_sha256"], slot
        assert int(man[slot]["seed"]) == c["seed"] and int(man[slot]["prompt_index"]) == c["prompt_index"], slot
    # join Q3O by slot + FLAC sha (the Q3O row carries the MP3 sha; bind MP3 sha -> FLAC sha through the manifest)
    joined = 0; q_invalid = []
    for q in q3o:
        slot = q["slot_id"]; m = man.get(slot)
        if (m is None or q.get("audio_sha256_mp3") != m["q3o_audio_sha256"] or q.get("flac_sha256") != m["flac_sha256"]
                or q.get("status") != "complete" or not isinstance(q.get("score"), (int, float)) or q.get("score") is None
                or not (0 <= q["score"] <= 5) or q.get("finish_reason") != "stop" or (q.get("invalid_score_count") or 0) != 0
                or q.get("truncated") is not False):
            q_invalid.append(slot); continue
        assert cands[slot]["flac_sha256"] == m["flac_sha256"]
        cands[slot]["q3o"] = float(q["score"]); cands[slot]["q3o_mp3_sha256"] = q["audio_sha256_mp3"]; joined += 1
    winners = select_winners(cands)
    sel_audit = {"schema": "yue2-v16q-wsb-selection-audit/1", "rule": "per candidate: min (PER, edits, |hyp-ref phonemes|, repeat_index); per prompt: min (PER, edits, |hyp-ref|, candidate_index)",
                 "asr_repeats_rows": n_rep, "candidates": len(cands), "prompts": len(winners), "repeats_complete_all": all(r["all_complete"] for r in audit_repeats),
                 "repeats_truncated_any": sum(1 for r in audit_repeats if r["any_truncated"]), "q3o_joined": joined, "q3o_not_joined": q_invalid,
                 "q3o_participates_in_selection": False}
    if a.selected_ref:
        ref = list(csv.DictReader(open(a.selected_ref, newline="", encoding="utf-8")))
        ref_slots = sorted(r["slot_id"] for r in ref)
        my_slots = sorted(winners.values())
        sel_audit["selected_ref_rows"] = len(ref); sel_audit["selected_matches_E_selected_192"] = ref_slots == my_slots
        sel_audit["selected_symmetric_difference"] = sorted(set(ref_slots) ^ set(my_slots))[:20]
        # per-candidate ledger cross-check (asr_best_repeat / edits / per) against E/candidate_scores_B.csv
        cs = list(csv.DictReader(open(E / "candidate_scores_B.csv", newline="", encoding="utf-8")))
        mism = []
        for r in cs:
            c = cands.get(r["slot_id"])
            if c is None: mism.append((r["slot_id"], "missing")); continue
            if int(r["asr_best_repeat"]) != c["best_repeat"] or int(r["asr_edits"]) != c["edits"] or abs(float(r["per"]) - c["per"]) > 1e-12:
                mism.append((r["slot_id"], r["asr_best_repeat"], c["best_repeat"]))
        sel_audit["candidate_ledger_rows"] = len(cs); sel_audit["candidate_ledger_mismatches"] = mism[:20]; sel_audit["candidate_ledger_matches"] = not mism
    json.dump(sel_audit, open(out / "WSB_SELECTION_AUDIT.json", "w", encoding="utf-8"), indent=1, allow_nan=False)
    write_csv(out / "analysis" / "PER_REPEAT_AUDIT_384.csv", audit_repeats)
    # ---- tables ----
    all_rows = sorted(cands.values(), key=lambda c: (c["prompt_index"], c["candidate_index"]))
    sel_rows = sorted((cands[s] for s in winners.values()), key=lambda c: c["prompt_index"])
    lang_of = {c["prompt_index"]: c["language"] for c in all_rows}
    def table(rows, name):
        t = {"population": name, "candidates": len(rows), "prompts": len({r["prompt_index"] for r in rows})}
        t["per_micro_percent"] = micro_per(rows); t["per_sum_edits"] = sum(r["edits"] for r in rows); t["per_sum_reference_phonemes"] = sum(r["reference_phonemes"] for r in rows)
        for k in ("songbench", "mulan", "allmusiccaps", "q3o"):
            t[k + "_mean"] = mean(rows, k)
            t[k + "_status"] = metric_status(rows, k, len(rows))
        t["valid_cells"] = sum(1 for r in rows for k in METRICS if r[k] is not None); t["expected_cells"] = 5 * len(rows)
        ci = bootstrap(rows, None, lang_of, selected=(name == "selected_192"))
        for k in METRICS:
            key = "per" if k == "per" else k
            lo_hi = ci[key]
            t[key + "_ci95_low"], t[key + "_ci95_high"] = (lo_hi if lo_hi is not None else (None, None))
            t[key + "_ci95_status"] = "COMPLETE" if lo_hi is not None else "PENDING"
        return t
    tables = [table(all_rows, "all_384"), table(sel_rows, "selected_192"),
              table([r for r in all_rows if r["language"] == "zh"], "zh_all_188"), table([r for r in all_rows if r["language"] == "en"], "en_all_196"),
              table([r for r in sel_rows if r["language"] == "zh"], "zh_selected"), table([r for r in sel_rows if r["language"] == "en"], "en_selected"),
              table([r for r in all_rows if r["candidate_index"] == 0], "candidate_0_all"), table([r for r in all_rows if r["candidate_index"] == 1], "candidate_1_all")]
    write_csv(out / "WSB_FIVE_METRICS_SUMMARY.csv", tables)
    write_csv(out / "WSB_LANGUAGE_BREAKDOWN.csv", [t for t in tables if t["population"].startswith(("zh", "en"))])
    write_csv(out / "WSB_FIVE_METRICS_ALL_384.csv", all_rows)
    write_csv(out / "WSB_FIVE_METRICS_SELECTED_192.csv", [{**r, "winner": True} for r in sel_rows])
    ci_rows = [{"population": t["population"], "metric": k, "point": t["per_micro_percent"] if k == "per" else t[k + "_mean"], "ci95_low": t["per_ci95_low" if k == "per" else k + "_ci95_low"], "ci95_high": t["per_ci95_high" if k == "per" else k + "_ci95_high"],
                "status": t["per_ci95_status" if k == "per" else k + "_ci95_status"],
                "n_bootstrap": N_BOOT, "seed": SEED, "resampling_unit": "prompt", "stratified_by": "language", "paired_all_384": t["population"].endswith("all_384")} for t in tables for k in METRICS]
    write_csv(out / "WSB_BOOTSTRAP_CI.csv", ci_rows)
    # Table F: Q3O distribution + cross-device placeholder (filled by the cross-device script)
    qv = [r["q3o"] for r in all_rows if r["q3o"] is not None]
    dist = {"n": len(qv), "mean": mean(all_rows, "q3o"), "min": min(qv) if qv else None, "max": max(qv) if qv else None,
            "histogram": {str(k): sum(1 for v in qv if abs(v - k) < 1e-9) for k in [i / 9 for i in range(46)] if any(abs(v - k) < 1e-9 for v in qv)} if qv else {}}
    dist["status"] = "COMPLETE" if dist["n"] == len(all_rows) else ("PENDING" if dist["n"] == 0 else f"PARTIAL {dist['n']}/{len(all_rows)}")
    json.dump({"schema": "yue2-v16q-q3o-distribution/1", "all_384": dist, "q3o_joined": joined}, open(out / "Q3O_DISTRIBUTION.json", "w", encoding="utf-8"), indent=1, allow_nan=False)
    summary = {"schema": "yue2-v16q-wsb-five-metrics/1", "all_384": tables[0], "selected_192": tables[1], "language": {"zh_all": tables[2], "en_all": tables[3], "zh_selected": tables[4], "en_selected": tables[5]},
               "candidate_index": {"c0": tables[6], "c1": tables[7]}, "coverage": {"all_384": f"{tables[0]['valid_cells']}/{tables[0]['expected_cells']}", "selected_192": f"{tables[1]['valid_cells']}/{tables[1]['expected_cells']}"},
               "q3o_joined": joined, "selection_audit": {k: v for k, v in sel_audit.items() if k != "candidate_ledger_mismatches"}}
    # the whole summary must be JSON with NO NaN/Infinity: allow_nan=False makes any leak a hard error
    json.dump(summary, open(out / "WSB_FIVE_METRICS_SUMMARY.json", "w", encoding="utf-8"), indent=1, allow_nan=False)
    print(json.dumps({"all_384": {k: tables[0][k] for k in ("per_micro_percent", "songbench_mean", "mulan_mean", "allmusiccaps_mean", "q3o_mean", "valid_cells")},
                      "selected_192": {k: tables[1][k] for k in ("per_micro_percent", "songbench_mean", "mulan_mean", "allmusiccaps_mean", "q3o_mean", "valid_cells")},
                      "selection_matches_E": sel_audit.get("selected_matches_E_selected_192"), "candidate_ledger_matches": sel_audit.get("candidate_ledger_matches"), "q3o_joined": joined}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
