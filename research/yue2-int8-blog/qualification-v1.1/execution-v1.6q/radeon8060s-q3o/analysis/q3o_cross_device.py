#!/usr/bin/env python3
"""Phase 8: cross-device Q3O consistency (Radeon 8060S gfx1151 — R2 WSL2 / R3 Windows-native ROCm — vs historical W7900D 48 GB gfx1100 v1.3).

Comparable set = slots where ALL hold:
  * same original audio identity: FLAC SHA256 equal (v1.3 metric_results audio_sha256 == manifest flac_sha256)
  * same actual Q3O MP3: the MP3 is a deterministic re-encode of that FLAC with the same frozen ffmpeg
    (same evaluator release 2026.09.09.2 / assets.lock.json); the v1.5 manifest row must carry
    same_audio_h_ref=1 with h_ref_slot_id == that v1.3 slot
  * same target (same frozen candidate weights file, sha 16c3e638...), same model revision
    26291f79..., same frozen scorer/protocol (Q3O math untouched by the ROCm admission patches)
Never by slot_id alone.
Also computes Q3O_LOCAL_REPEATABILITY from calibration receipts.
Outputs Q3O_CROSS_DEVICE_COMPARISON.csv / .json, Q3O_CROSS_DEVICE_REPORT.md, Q3O_REPEATABILITY.json.
"""
from __future__ import annotations

import argparse, csv, json, math
from collections import defaultdict
from pathlib import Path

import numpy as np

DIMS = ("vocal_timbre", "vocal_gender", "genre", "mood", "inst", "tempo", "key")  # frozen eval_control.open_format_judge.DIMENSIONS


def read_jsonl(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def pearson(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 2 or x.std() == 0 or y.std() == 0:
        return None  # undefined, never NaN
    return float(np.corrcoef(x, y)[0, 1])


def spearman(x, y):
    from scipy.stats import rankdata
    return pearson(rankdata(x), rankdata(y))


def _mean_or_none(v):
    v = [x for x in v if x is not None]
    return float(np.mean(v)) if v else None  # never NaN


def boot_ci(diff, n=20000, seed=74074):
    rng = np.random.default_rng(seed)
    d = np.asarray(diff, float)
    idx = rng.integers(0, len(d), size=(n, len(d)))
    m = d[idx].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--q3o-results", required=True)
    ap.add_argument("--v13-metric-results", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--calibration-glob", default="", help="glob of calibration summary_*.json (local repeatability)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    man = {r["slot_id"]: r for r in csv.DictReader(open(a.manifest, newline="", encoding="utf-8"))}
    mine = {}
    if Path(a.q3o_results).is_file():
        mine = {r["slot_id"]: r for r in read_jsonl(a.q3o_results)}
    v13 = [r for r in read_jsonl(a.v13_metric_results) if r["metric"] == "Q3O"]
    v13_by_flac = defaultdict(list)
    for r in v13:
        v13_by_flac[r["audio_sha256"]].append(r)
    rows, excluded = [], defaultdict(int)
    exclude_detail = []
    def drop(slot, why, **info):
        excluded[why] += 1
        exclude_detail.append({"slot_id": slot, "reason": why, **info})
    for slot, m in mine.items():
        if slot not in man:
            drop(slot, "slot_not_in_transfer_manifest"); continue
        mf = man[slot]
        # local row must be a VALID formal score (same predicate family as the supervisor)
        if m.get("status") != "complete" or not isinstance(m.get("score"), (int, float)) or m.get("score") is None:
            drop(slot, "local_not_complete", status=m.get("status")); continue
        if m.get("finish_reason") != "stop" or m.get("truncated") is not False or (m.get("invalid_score_count") or 0) != 0:
            drop(slot, "local_not_valid_score", finish_reason=m.get("finish_reason"), invalid=m.get("invalid_score_count")); continue
        # schema: FLAC sha from the local row must equal the transfer manifest's FLAC sha for this slot
        if not m.get("flac_sha256") or m["flac_sha256"] != mf["flac_sha256"]:
            drop(slot, "local_flac_sha_mismatch_or_missing", local=m.get("flac_sha256"), manifest=mf["flac_sha256"]); continue
        if m.get("audio_sha256_mp3") != mf["q3o_audio_sha256"]:
            drop(slot, "local_mp3_sha_mismatch"); continue
        if int(m["prompt_index"]) != int(mf["prompt_index"]) or int(m["candidate_index"]) != int(mf["candidate_index"]) or int(m["seed"]) != int(mf["seed"]):
            drop(slot, "slot_fields_disagree_with_manifest"); continue
        cands = [r for r in v13_by_flac.get(m["flac_sha256"], []) if r["status"] == "complete"]
        if not cands:
            excluded["no_v13_same_flac"] += 1; continue
        if len(cands) > 1:
            excluded["ambiguous_v13_flac"] += 1; continue
        h = cands[0]
        hs, ms = h.get("sub_scores") or {}, (m.get("judgement") or {})
        # never mix models / targets / seeds: the v1.3 row must be the SAME model identity, same slot fields
        if hs.get("model_identity") != m.get("model_identity"):
            drop(slot, "model_identity_differs", v13=hs.get("model_identity"), local=m.get("model_identity")); continue
        if h.get("seed") != m.get("seed") or h.get("prompt_index") != m.get("prompt_index") or h.get("candidate_index") != m.get("candidate_index"):
            drop(slot, "v13_slot_fields_differ"); continue
        if mf["same_audio_h_ref"] != "1" or mf["h_ref_slot_id"] != h["slot_id"]:
            excluded["manifest_h_ref_disagrees"] += 1; continue
        if h.get("evaluator_id") and m.get("evaluator_id") and not str(m["evaluator_id"]).startswith(str(h["evaluator_id"]).rsplit("-", 1)[0]):
            # different evaluator families are reported, not silently mixed (same frozen WSB release lineage)
            excluded["evaluator_family_differs"] += 1; continue
        rows.append({
            "slot_id": slot, "h_ref_slot_id": h["slot_id"], "flac_sha256": m["flac_sha256"], "mp3_sha256_local": m["audio_sha256_mp3"],
            "seed": m["seed"], "language": m["language"],
            "q3o_8060s": float(m["score"]), "q3o_w7900d": float(h["value"]), "diff": float(m["score"]) - float(h["value"]),
            "score_exact": abs(float(m["score"]) - float(h["value"])) < 1e-12,
            "prompt_tokens_8060s": m.get("prompt_tokens"), "prompt_tokens_w7900d": hs.get("prompt_tokens"), "prompt_tokens_equal": m.get("prompt_tokens") == hs.get("prompt_tokens"),
            "generated_tokens_8060s": m.get("generated_tokens"), "generated_tokens_w7900d": hs.get("generated_tokens"), "generated_tokens_equal": m.get("generated_tokens") == hs.get("generated_tokens"),
            "finish_reason_8060s": m.get("finish_reason"), "finish_reason_w7900d": hs.get("finish_reason"), "finish_reason_equal": m.get("finish_reason") == hs.get("finish_reason"),
            "seconds_8060s": m.get("inference_seconds"), "seconds_w7900d": hs.get("seconds"),
            "engine_8060s": m.get("engine_variant"), "engine_w7900d": hs.get("engine_variant"),
            **{f"dim_{d}_8060s": (ms.get(d) or {}).get("score") for d in DIMS}, **{f"dim_{d}_w7900d": ((hs.get("judgement") or {}).get(d) or {}).get("score") for d in DIMS},
        })
    rows.sort(key=lambda r: (r["slot_id"]))
    x = np.array([r["q3o_8060s"] for r in rows]); y = np.array([r["q3o_w7900d"] for r in rows]); d = x - y
    n = len(rows)
    exact = int(sum(r["score_exact"] for r in rows))
    lo, hi = boot_ci(d) if n else (None, None)
    tok_eq = sum(1 for r in rows if r["generated_tokens_equal"]); fin_eq = sum(1 for r in rows if r["finish_reason_equal"]); ptok_eq = sum(1 for r in rows if r["prompt_tokens_equal"])
    anomalies = [r for r in rows if not r["score_exact"]]
    anomalies.sort(key=lambda r: -abs(r["diff"]))
    stats = {
        "schema": "yue2-r3-q3o-cross-device/2",
        "comparable_set_rule": "same FLAC sha (v1.3 metric_result audio_sha256) AND manifest same_audio_h_ref=1 AND h_ref_slot_id match; MP3 = deterministic frozen-ffmpeg re-encode of identical FLAC; same frozen weights/targets/revision/protocol",
        "local_rows": len(mine), "v13_q3o_rows": len(v13), "comparable_n": n, "excluded": dict(excluded),
        "score_exact_agreement_n": exact, "score_exact_agreement_ratio": (exact / n) if n else None,
        "score_max_abs_diff": float(np.abs(d).max()) if n else None, "score_mean_abs_diff": float(np.abs(d).mean()) if n else None,
        "score_rmse": float(np.sqrt((d ** 2).mean())) if n else None, "pearson": pearson(x, y) if n > 1 else None, "spearman": spearman(x, y) if n > 1 else None,
        "paired_mean_diff_8060s_minus_w7900d": float(d.mean()) if n else None, "paired_mean_diff_ci95": [lo, hi] if n else None,
        "status": "COMPLETE" if n else "PENDING", "excluded_detail": exclude_detail[:80],
        "comparability_checks": ["local status==complete, finish_reason==stop, not truncated, invalid_score_count==0",
                                 "local flac_sha256 == transfer manifest flac_sha256 (schema-unified Q3O_RESULTS_B.jsonl)",
                                 "local MP3 sha == manifest q3o_audio_sha256; prompt/candidate/seed == manifest",
                                 "v1.3 row found by FLAC sha; model_identity equal; v1.3 slot fields equal; manifest h_ref agrees"],
        "mean_8060s": float(x.mean()) if n else None, "mean_w7900d": float(y.mean()) if n else None,
        "generated_tokens_equal_n": tok_eq, "finish_reason_equal_n": fin_eq, "prompt_tokens_equal_n": ptok_eq,
        "anomalies_n": len(anomalies), "anomalies_top": [{k: r[k] for k in ("slot_id", "h_ref_slot_id", "language", "q3o_8060s", "q3o_w7900d", "diff", "generated_tokens_8060s", "generated_tokens_w7900d", "prompt_tokens_8060s", "prompt_tokens_w7900d", "finish_reason_8060s", "finish_reason_w7900d")} for r in anomalies[:40]],
        "engines": {"8060s": sorted({r["engine_8060s"] for r in rows}), "w7900d": sorted({r["engine_w7900d"] for r in rows})},
        "seconds_mean_8060s": _mean_or_none([r["seconds_8060s"] for r in rows]),
        "seconds_mean_w7900d": _mean_or_none([r["seconds_w7900d"] for r in rows]),
        "bootstrap": {"n": 20000, "seed": 74074, "ci": "two-sided 95% percentile of paired mean difference"},
    }
    if rows:
        with open(out / "Q3O_CROSS_DEVICE_COMPARISON.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    json.dump(stats, open(out / "Q3O_CROSS_DEVICE_COMPARISON.json", "w", encoding="utf-8"), indent=1, allow_nan=False)
    # local repeatability from calibration summaries
    rep = {"schema": "yue2-v16q-q3o-local-repeatability/1", "sources": []}
    import glob
    all_rep = []
    for g in sorted(glob.glob(a.calibration_glob or "/nonexistent")):
        s = json.loads(Path(g).read_text())
        by = defaultdict(list)
        for r in s["rows"]:
            by[r["slot_id"]].append(r)
        for slot, rs in by.items():
            if len(rs) >= 2:
                scores = [r["score_0_5"] for r in rs]; toks = [r["generated_tokens"] for r in rs]; ptok = [r["prompt_tokens"] for r in rs]; fin = [r["finish_reason"] for r in rs]
                all_rep.append({"source": Path(g).name, "slot_id": slot, "n": len(rs), "scores": scores, "generated_tokens": toks, "prompt_tokens": ptok, "finish_reasons": fin,
                                "identical_score": len(set(scores)) == 1, "identical_tokens": len(set(toks)) == 1, "identical_prompt_tokens": len(set(ptok)) == 1, "identical_finish": len(set(fin)) == 1})
        rep["sources"].append({"file": Path(g).name, "rows": len(s["rows"]), "placement": s.get("placement"), "engine_variant": s.get("engine_variant")})
    rep["repeated_slots"] = all_rep
    rep["all_repeats_identical"] = bool(all_rep) and all(r["identical_score"] and r["identical_tokens"] and r["identical_prompt_tokens"] and r["identical_finish"] for r in all_rep)
    rep["n_repeated_slots"] = len(all_rep); rep["n_identical"] = sum(1 for r in all_rep if r["identical_score"] and r["identical_tokens"])
    json.dump(rep, open(out / "Q3O_REPEATABILITY.json", "w", encoding="utf-8"), indent=1, allow_nan=False)
    # report
    md = [f"# Q3O cross-device consistency — Radeon 8060S (gfx1151; R3: Windows-native ROCm) vs W7900D 48 GB (gfx1100, v1.3 hybrid)", "",
          f"* comparable set: **{n}** slots (of {len(mine)} local / {len(v13)} v1.3); excluded: {dict(excluded)}",
          f"* score exact agreement: **{exact}/{n}** ({(exact/n*100) if n else 0:.2f}%)",
          f"* max |Δ| = {stats['score_max_abs_diff']}, mean |Δ| = {stats['score_mean_abs_diff']}, RMSE = {stats['score_rmse']}",
          f"* Pearson = {stats['pearson']}, Spearman = {stats['spearman']}",
          f"* paired mean diff (8060S − W7900D) = {stats['paired_mean_diff_8060s_minus_w7900d']}  95% CI [{lo}, {hi}]",
          f"* generated_tokens equal: {tok_eq}/{n}; prompt_tokens equal: {ptok_eq}/{n}; finish_reason equal: {fin_eq}/{n}",
          f"* mean seconds/song: 8060S {stats['seconds_mean_8060s']} vs W7900D {stats['seconds_mean_w7900d']}", "",
          "## Anomalies (sorted by |Δ|)", "", "| slot | h_ref | lang | 8060S | W7900D | Δ | gen tok (8060S/W7900D) | prompt tok | finish |", "|---|---|---|---|---|---|---|---|---|"]
    for r in anomalies[:40]:
        md.append(f"| {r['slot_id']} | {r['h_ref_slot_id']} | {r['language']} | {r['q3o_8060s']} | {r['q3o_w7900d']} | {r['diff']:.4f} | {r['generated_tokens_8060s']}/{r['generated_tokens_w7900d']} | {r['prompt_tokens_8060s']}/{r['prompt_tokens_w7900d']} | {r['finish_reason_8060s']}/{r['finish_reason_w7900d']} |")
    md += ["", "## Local repeatability (same device, same input, repeated inference)", "", f"* repeated slots: {rep['n_repeated_slots']}, identical (score+tokens): {rep['n_identical']}, all identical: {rep['all_repeats_identical']}", ""]
    for r in all_rep:
        md.append(f"* {r['slot_id']} ({r['source']}): scores {r['scores']}, gen tokens {r['generated_tokens']}, prompt tokens {r['prompt_tokens']}, finish {r['finish_reasons']}")
    (out / "Q3O_CROSS_DEVICE_REPORT.md").write_text("\n".join(md) + "\n")
    print(json.dumps({k: stats[k] for k in ("comparable_n", "score_exact_agreement_n", "score_exact_agreement_ratio", "score_max_abs_diff", "score_mean_abs_diff", "pearson", "spearman", "paired_mean_diff_8060s_minus_w7900d", "paired_mean_diff_ci95", "generated_tokens_equal_n", "excluded")}, indent=1, default=str))
    print("repeatability:", rep["n_repeated_slots"], rep["n_identical"], rep["all_repeats_identical"])


if __name__ == "__main__":
    main()
