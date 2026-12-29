#!/usr/bin/env python3
"""Q3O distribution + language breakdown + anomalies + missing-value check (mission R3 §11).

  python q3o_distribution.py --q3o-results F/Q3O_RESULTS_B.jsonl --e <E dir> --manifest Q3O_AUDIO_TRANSFER_MANIFEST.csv
                             --v13-metric-results <v1.3 metric_results_B.jsonl> --out <dir>
Outputs Q3O_DISTRIBUTION.json, WSB_LANGUAGE_BREAKDOWN.csv, Q3O_ANOMALIES.csv, Q3O_MISSING_VALUE_CHECK.json.
Populations: All 384 and Selected 192 (PER winners, frozen rule). Bootstrap: 20,000 resamples, seed 74074, the
prompt is the resampling unit (both candidates of a prompt stay paired), stratified by language. Missing data -> null
and status PENDING; never 0, NaN or a fake [0, 0] interval."""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

DIMS = ("vocal_timbre", "vocal_gender", "genre", "mood", "inst", "tempo", "key")
METRICS = ("per", "songbench", "mulan", "allmusiccaps", "q3o")
N_BOOT, SEED = 20000, 74074


def read_jsonl(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def pct(v, q):
    return float(np.percentile(v, q)) if v else None


def describe(v):
    v = [float(x) for x in v if x is not None and math.isfinite(x)]
    if not v:
        return {"n": 0, "mean": None, "median": None, "std": None, "p5": None, "p25": None, "p75": None, "p95": None, "min": None, "max": None}
    a = np.array(v)
    return {"n": len(v), "mean": float(a.mean()), "median": float(np.median(a)), "std": float(a.std(ddof=1)) if len(v) > 1 else 0.0,
            "p5": pct(v, 5), "p25": pct(v, 25), "p75": pct(v, 75), "p95": pct(v, 95), "min": float(a.min()), "max": float(a.max())}


def boot_ci_mean(rows, lang_of, key="score", n_boot=N_BOOT, seed=SEED):
    """prompt-cluster bootstrap of the arithmetic mean, stratified by language. None when there is no data."""
    by_lang = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by_lang[lang_of[r["prompt_index"]]][r["prompt_index"]].append(r[key])
    if not any(any(v) for d in by_lang.values() for v in d.values()):
        return None
    rng = np.random.default_rng(seed)
    sums = np.zeros(n_boot); cnts = np.zeros(n_boot)
    for lang, prompts in by_lang.items():
        pids = sorted(prompts)
        s = np.array([sum(prompts[p]) for p in pids]); c = np.array([len(prompts[p]) for p in pids])
        idx = rng.integers(0, len(pids), size=(n_boot, len(pids)))
        sums += s[idx].sum(1); cnts += c[idx].sum(1)
    ok = cnts > 0
    means = sums[ok] / cnts[ok]
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))] if len(means) else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--q3o-results", required=True); ap.add_argument("--e", required=True); ap.add_argument("--manifest", required=True)
    ap.add_argument("--v13-metric-results", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    E, out = Path(a.e), Path(a.out); out.mkdir(parents=True, exist_ok=True)
    man = {r["slot_id"]: r for r in csv.DictReader(open(a.manifest, newline="", encoding="utf-8"))}
    lang_of = {int(m["prompt_index"]): m["lang"] for m in man.values()}
    q3o = {r["slot_id"]: r for r in read_jsonl(a.q3o_results)}
    mr = read_jsonl(E / "metric_results_B.jsonl")
    by_slot = defaultdict(dict)
    for r in mr:
        by_slot[r["slot_id"]][r["metric"]] = r
    cands = {}
    for slot, m in by_slot.items():
        c = {"slot_id": slot, "prompt_index": m["PER"]["prompt_index"], "candidate_index": m["PER"]["candidate_index"], "language": man[slot]["lang"],
             "per": m["PER"]["value"], "songbench": m["SongBench"]["value"], "mulan": m["MuQ-MuLan"]["value"], "allmusiccaps": m["AllMusicCaps"]["value"], "q3o": None}
        q = q3o.get(slot)
        if q is not None and q.get("status") == "complete" and isinstance(q.get("score"), (int, float)) and man[slot]["flac_sha256"] == q.get("flac_sha256") and man[slot]["q3o_audio_sha256"] == q.get("audio_sha256_mp3"):
            c["q3o"] = float(q["score"]); c["q3o_row"] = q
        cands[slot] = c
    by_prompt = defaultdict(list)
    for c in cands.values():
        by_prompt[c["prompt_index"]].append(c)
    winners = {pi: min(cs, key=lambda c: (c["per"], c["candidate_index"]))["slot_id"] for pi, cs in by_prompt.items()}
    all_rows = sorted(cands.values(), key=lambda c: (c["prompt_index"], c["candidate_index"]))
    sel_rows = sorted((cands[s] for s in winners.values()), key=lambda c: c["prompt_index"])

    # ---- language breakdown of the five metrics (micro PER per stratum; means otherwise) ----
    breakdown = []
    for pop_name, rows in (("All 384", all_rows), ("Selected 192", sel_rows)):
        for lang in ("zh", "en", "all"):
            rs = rows if lang == "all" else [r for r in rows if r["language"] == lang]
            e = sum(1 for r in rs if r["q3o"] is not None)
            breakdown.append({"population": pop_name, "language": lang, "candidates": len(rs), "prompts": len({r["prompt_index"] for r in rs}),
                              "per_micro_percent": None,
                              "songbench_mean": float(np.mean([r["songbench"] for r in rs])) if rs else None,
                              "mulan_mean": float(np.mean([r["mulan"] for r in rs])) if rs else None,
                              "allmusiccaps_mean": float(np.mean([r["allmusiccaps"] for r in rs])) if rs else None,
                              "q3o_n": e, "q3o_mean": (float(np.mean([r["q3o"] for r in rs if r["q3o"] is not None])) if e else None),
                              "q3o_status": "COMPLETE" if rs and e == len(rs) else ("PENDING" if e == 0 else f"PARTIAL {e}/{len(rs)}")})
    # micro PER needs edits / reference phonemes from the per ledger
    per_ledger = {r["slot_id"]: r for r in csv.DictReader(open(E / "candidate_scores_B.csv", newline="", encoding="utf-8"))} if (E / "candidate_scores_B.csv").is_file() else {}
    for b in breakdown:
        rs = [r for r in (all_rows if b["population"] == "All 384" else sel_rows) if b["language"] == "all" or r["language"] == b["language"]]
        if per_ledger and all(s["slot_id"] in per_ledger for s in rs):
            ed = sum(int(per_ledger[s["slot_id"]]["asr_edits"]) for s in rs); nph = sum(int(per_ledger[s["slot_id"]]["asr_ref_phonemes"]) for s in rs)
            b["per_micro_percent"] = (100.0 * ed / nph) if nph else None
    with open(out / "WSB_LANGUAGE_BREAKDOWN.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(breakdown[0].keys())); w.writeheader(); w.writerows(breakdown)

    # ---- Q3O distribution ----
    def dist(rows):
        scores = [r["q3o"] for r in rows]
        d = {"candidates": len(rows), "q3o_score": describe(scores), "q3o_mean_ci95_prompt_cluster_bootstrap": boot_ci_mean([r for r in rows if r["q3o"] is not None], lang_of, key="q3o"),
             "q3o_status": "COMPLETE" if rows and all(s is not None for s in scores) else ("PENDING" if all(s is None for s in scores) else f"PARTIAL {sum(s is not None for s in scores)}/{len(rows)}"),
             "by_language": {}, "dimensions": {}}
        for lang in ("zh", "en"):
            d["by_language"][lang] = describe([r["q3o"] for r in rows if r["language"] == lang])
        for dim in DIMS:
            vals = [((r.get("q3o_row") or {}).get("dimensions") or {}).get(dim, {}).get("score") for r in rows if r.get("q3o_row")]
            wts = [((r.get("q3o_row") or {}).get("dimensions") or {}).get(dim, {}).get("weight") for r in rows if r.get("q3o_row")]
            d["dimensions"][dim] = {**describe(vals), "weight_sum": int(sum(w for w in wts if isinstance(w, int))), "not_applicable_n": sum(1 for v in vals if v is None)}
        return d
    doc = {"schema": "yue2-r3-q3o-distribution/1", "bootstrap": {"n": N_BOOT, "seed": SEED, "unit": "prompt (both candidates paired)", "stratified_by": "language", "ci": "two-sided 95% percentile of the arithmetic mean"},
           "all_384": dist(all_rows), "selected_192": dist(sel_rows), "selected_rule": "per prompt min (PER, candidate_index) from the frozen Native-PER selection (identical to E/selected_192_B.csv)"}
    json.dump(doc, open(out / "Q3O_DISTRIBUTION.json", "w", encoding="utf-8"), indent=1, allow_nan=False)

    # ---- anomalies vs the historical W7900D same-audio reference (reported, never mixed) ----
    v13 = [r for r in read_jsonl(a.v13_metric_results) if r["metric"] == "Q3O" and r["status"] == "complete"]
    v13_by_flac = {}
    for r in v13:
        v13_by_flac.setdefault(r["audio_sha256"], r)
    anomalies = []
    for r in all_rows:
        m = man[r["slot_id"]]
        h = v13_by_flac.get(m["flac_sha256"]) if m.get("same_audio_h_ref") == "1" else None
        if h is None or r["q3o"] is None:
            continue
        q = r["q3o_row"]; diff = r["q3o"] - float(h["value"])
        anomalies.append({"slot_id": r["slot_id"], "h_ref_slot_id": h["slot_id"], "language": r["language"], "q3o_r3": r["q3o"], "q3o_w7900d": float(h["value"]), "diff": round(diff, 6),
                          "score_exact": abs(diff) < 1e-12, "prompt_tokens_r3": q.get("prompt_tokens"), "prompt_tokens_w7900d": (h.get("sub_scores") or {}).get("prompt_tokens"),
                          "generated_tokens_r3": q.get("generated_tokens"), "generated_tokens_w7900d": (h.get("sub_scores") or {}).get("generated_tokens"),
                          "finish_reason_r3": q.get("finish_reason"), "canary_ok": q.get("platform_canary_all_ok")})
    anomalies.sort(key=lambda x: -abs(x["diff"]))
    with open(out / "Q3O_ANOMALIES.csv", "w", newline="", encoding="utf-8") as f:
        if anomalies:
            w = csv.DictWriter(f, fieldnames=list(anomalies[0].keys())); w.writeheader(); w.writerows(anomalies)
    if anomalies:
        d = np.array([x["diff"] for x in anomalies])
        doc["cross_device_same_audio"] = {"n": len(anomalies), "score_exact_agreement_n": sum(x["score_exact"] for x in anomalies), "mean_abs_diff": float(np.abs(d).mean()),
                                          "max_abs_diff": float(np.abs(d).max()), "paired_mean_diff_ci95": boot_ci_mean([{"prompt_index": int(man[x["slot_id"]]["prompt_index"]), "score": x["diff"]} for x in anomalies], lang_of),
                                          "prompt_tokens_equal_n": sum(1 for x in anomalies if x["prompt_tokens_r3"] == x["prompt_tokens_w7900d"])}
        json.dump(doc, open(out / "Q3O_DISTRIBUTION.json", "w", encoding="utf-8"), indent=1, allow_nan=False)

    # ---- missing-value check ----
    miss = {"schema": "yue2-r3-q3o-missing-value-check/1", "expected_slots": 384, "q3o_rows": len(q3o), "q3o_complete_rows": sum(1 for r in q3o.values() if r.get("status") == "complete" and r.get("score") is not None),
            "slots_without_q3o": sorted(set(man) - {s for s, r in q3o.items() if r.get("status") == "complete" and r.get("score") is not None}),
            "selected_192_without_q3o": sorted(s for s in winners.values() if s not in q3o or q3o[s].get("score") is None),
            "dimension_cells_none": {dim: sum(1 for r in q3o.values() if ((r.get("dimensions") or {}).get(dim) or {}).get("score") is None) for dim in DIMS},
            "dimension_cells_none_with_weight": {dim: sum(1 for r in q3o.values() if ((r.get("dimensions") or {}).get(dim) or {}).get("score") is None and ((r.get("dimensions") or {}).get(dim) or {}).get("weight")) for dim in DIMS},
            "canary_failures": sum(1 for r in q3o.values() if r.get("platform_canary_all_ok") is not True),
            "truncated_any": sum(1 for r in q3o.values() if r.get("truncated") is not False or r.get("finish_reason") != "stop"),
            "all_384_complete": False, "selected_192_complete": False}
    miss["all_384_complete"] = miss["q3o_complete_rows"] == 384 and not miss["slots_without_q3o"]
    miss["selected_192_complete"] = not miss["selected_192_without_q3o"]
    json.dump(miss, open(out / "Q3O_MISSING_VALUE_CHECK.json", "w", encoding="utf-8"), indent=1, allow_nan=False)
    print(json.dumps({"all_384": doc["all_384"]["q3o_score"], "all_384_ci": doc["all_384"]["q3o_mean_ci95_prompt_cluster_bootstrap"], "selected_192": doc["selected_192"]["q3o_score"],
                      "cross_device": doc.get("cross_device_same_audio"), "missing": {k: miss[k] for k in ("q3o_complete_rows", "all_384_complete", "selected_192_complete")}}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
