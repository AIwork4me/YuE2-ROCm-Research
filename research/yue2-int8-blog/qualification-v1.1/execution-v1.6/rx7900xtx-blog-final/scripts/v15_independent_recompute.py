#!/usr/bin/env python3
"""v1.5 independent CPU recompute: identities, hashes, 4-ASR candidate selection,
2-candidate prompt selection, statistics, language-stratified bootstrap.

Reads ONLY raw ledgers (slots, generation_runs, asr_repeats, metric_results) and
compares against candidate_scores/selected tables.  No trust in summary files.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, math, pathlib, statistics, sys, time
import numpy as np

METRICS = ["PER", "SongBench", "MuQ-MuLan", "AllMusicCaps", "Q3O"]


def read_jsonl(p):
    out = []
    with open(p) as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line))
    return out


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=pathlib.Path, required=True, help="dir with candidate_scores_B.csv etc.")
    ap.add_argument("--outdir", type=pathlib.Path, required=True)
    ap.add_argument("--languages", type=pathlib.Path, default=None)
    ap.add_argument("--slots", type=pathlib.Path, default=None)
    ap.add_argument("--boot", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=74074)
    ap.add_argument("--tag", default="v15")
    ap.add_argument("--allow-partial", action="store_true")
    args = ap.parse_args()
    root = args.root; out = args.outdir; out.mkdir(parents=True, exist_ok=True)
    errors = []; warnings = []; checks = {}

    cand = list(csv.DictReader(open(root / "candidate_scores_B.csv")))
    sel = list(csv.DictReader(open(root / "selected_192_B.csv")))
    reps = read_jsonl(root / "asr_repeats_B.jsonl")
    mets = read_jsonl(root / "metric_results_B.jsonl")
    gens = read_jsonl(root / "generation_runs_B.jsonl")

    langmap = {}
    if args.languages and args.languages.exists():
        for x in json.loads(args.languages.read_text()):
            langmap[int(x["prompt_index"])] = x["lang"]
    if not langmap:
        warnings.append("no language map; language strata unavailable")
        # derive by character heuristic from prompt? try targets file alongside slots
    slots = None
    if args.slots and args.slots.exists():
        slots = list(csv.DictReader(open(args.slots)))
        checks["slots_rows_384"] = len(slots) == 384
        if len(slots) != 384: errors.append(f"slots rows {len(slots)} != 384")
        if len({s["slot_id"] for s in slots}) != 384: errors.append("slots not unique")

    # --- identity / uniqueness checks ---
    checks["candidate_rows_384"] = len(cand) == 384
    if len(cand) != 384: errors.append(f"candidate rows {len(cand)} != 384")
    slot_ids = [c["slot_id"] for c in cand]
    checks["candidate_slots_unique"] = len(set(slot_ids)) == 384
    if len(set(slot_ids)) != 384: errors.append("candidate slot ids not unique")
    pp = {}
    for c in cand:
        pp.setdefault(int(c["prompt_index"]), set()).add(int(c["candidate_index"]))
    checks["prompt_pairs_192"] = len(pp) == 192 and all(v == {0, 1} for v in pp.values())
    if not checks["prompt_pairs_192"]: errors.append("prompt pairing != 192 x {0,1}")
    checks["candidate_index_counts"] = (sum(1 for c in cand if c["candidate_index"] == "0"),
                                         sum(1 for c in cand if c["candidate_index"] == "1"))
    if checks["candidate_index_counts"] != (192, 192): errors.append("candidate index counts != 192/192")

    gmap = {g["slot_id"]: g for g in gens}
    checks["generation_rows_384_unique"] = len(gmap) == 384 and len(gens) == 384
    if len(gens) != 384: errors.append(f"generation rows {len(gens)} != 384")
    missing_gen = [s for s in slot_ids if s not in gmap]
    if missing_gen: errors.append(f"missing generation rows: {missing_gen[:5]}")

    # --- metric rows: 384 per metric, unique slot-metric ---
    by_sm = {}
    for m in mets:
        k = (m["slot_id"], m["metric"])
        if k in by_sm: errors.append(f"duplicate metric row {k}")
        by_sm[k] = m
    mc = {}
    for m in mets: mc[m["metric"]] = mc.get(m["metric"], 0) + 1
    checks["metric_counts"] = mc
    for mm in ["PER", "SongBench", "MuQ-MuLan", "AllMusicCaps"]:
        if mc.get(mm, 0) != 384: errors.append(f"metric {mm} rows {mc.get(mm,0)} != 384")
    has_q3o = mc.get("Q3O", 0) == 384
    checks["q3o_complete_384"] = has_q3o

    # --- ASR repeats ---
    byslot = {}
    for r in reps: byslot.setdefault(r["slot_id"], []).append(r)
    checks["asr_repeat_rows_1536"] = len(reps) == 1536
    if len(reps) != 1536: errors.append(f"asr repeat rows {len(reps)} != 1536")
    if {r.get("asr_backend") for r in reps}: checks["asr_backends"] = sorted({str(r.get("asr_backend")) for r in reps})
    badrep = []
    for s, ss in byslot.items():
        if len(ss) != 4: badrep.append((s, len(ss)))
    if badrep: errors.append(f"repeats per slot != 4: {badrep[:5]}")
    checks["asr_slots_384"] = len(byslot) == 384

    # --- candidate PER equals best repeat tuple ---
    for c in cand:
        ss = byslot.get(c["slot_id"], [])
        if len(ss) != 4: continue
        best = min(ss, key=lambda r: (float(r["per"]), int(r["edits"]), abs(int(r["hyp_phonemes"]) - int(r["reference_phonemes"])), int(r["repeat_index"])))
        if abs(float(c["per"]) - float(best["per"])) > 1e-12: errors.append(c["slot_id"] + " per != best repeat")
        if int(c["asr_edits"]) != int(best["edits"]): errors.append(c["slot_id"] + " edits != best repeat")
        if int(c["asr_ref_phonemes"]) != int(best["reference_phonemes"]): errors.append(c["slot_id"] + " ref != best")
        if int(c["asr_hyp_phonemes"]) != int(best["hyp_phonemes"]): errors.append(c["slot_id"] + " hyp != best")
        if abs(float(c["per"]) - int(c["asr_edits"]) / max(int(c["asr_ref_phonemes"]), 1)) > 1e-12: errors.append(c["slot_id"] + " per != edits/ref")

    # --- hash identity between generation and metric rows ---
    for m in mets:
        g = gmap.get(m["slot_id"])
        if g and m.get("audio_sha256") and g.get("audio", {}).get("flac_sha256") and m["audio_sha256"] != g["audio"]["flac_sha256"]:
            errors.append(f"{m['slot_id']} {m['metric']} audio sha mismatch vs generation")
    for c in cand:
        g = gmap.get(c["slot_id"])
        if g and c.get("audio_sha256") and c["audio_sha256"] != g["audio"]["flac_sha256"]:
            errors.append(c["slot_id"] + " candidate audio sha mismatch")

    # --- selection recompute ---
    byprompt = {}
    for c in cand: byprompt.setdefault(int(c["prompt_index"]), {})[int(c["candidate_index"])] = c
    exp_sel = {}
    for pi, cc in byprompt.items():
        if set(cc) != {0, 1}: continue
        w = min((cc[0], cc[1]), key=lambda c: (float(c["per"]), int(c["asr_edits"]), abs(int(c["asr_hyp_phonemes"]) - int(c["asr_ref_phonemes"])), int(c["candidate_index"])))
        exp_sel[pi] = w["slot_id"]
    got = {int(r["prompt_index"]): r["slot_id"] for r in sel}
    if got != exp_sel: errors.append("selected_192 table != recomputed selection")
    checks["selected_rows_192"] = len(sel) == 192 and len(exp_sel) == 192
    for c in cand:
        want = (exp_sel.get(int(c["prompt_index"])) == c["slot_id"])
        has = str(c.get("selected")).lower() == "true"
        if want != has: errors.append(c["slot_id"] + " selected flag mismatch")

    # --- metric values match metric_results ---
    for c in cand:
        vals = {"PER": float(c["per"]) if c.get("per") not in (None, "") else None,
                "SongBench": float(c["songbench"]) if c.get("songbench") not in (None, "") else None,
                "MuQ-MuLan": float(c["mulan"]) if c.get("mulan") not in (None, "") else None,
                "AllMusicCaps": float(c["allmusiccaps"]) if c.get("allmusiccaps") not in (None, "") else None,
                "Q3O": float(c["q3o"]) if c.get("q3o") not in (None, "") else None}
        for mm, v in vals.items():
            row = by_sm.get((c["slot_id"], mm))
            rv = None if row is None else row.get("value")
            if (v is None) != (rv is None):
                if v is None and row is not None and row.get("status") != "complete":
                    pass
                else: errors.append(f"{c['slot_id']} {mm} candidate/metric presence mismatch")
            elif v is not None and abs(v - float(rv)) > 1e-12:
                errors.append(f"{c['slot_id']} {mm} candidate value != metric row")

    # --- aggregates from raw rows (not from candidate_scores summary) ---
    def rebuild_values(slot):
        """value per metric reconstructed from raw metric_results and asr repeats."""
        d = {}
        for mm in METRICS:
            row = by_sm.get((slot, mm))
            if row is not None and row.get("status") == "complete" and row.get("value") is not None:
                d[mm] = float(row["value"])
        return d

    # candidate-level five values: recompute PER from repeats; others from metric rows
    cand5 = {}
    for s in slot_ids:
        ss = byslot.get(s, [])
        best = min(ss, key=lambda r: (float(r["per"]), int(r["edits"]), abs(int(r["hyp_phonemes"]) - int(r["reference_phonemes"])), int(r["repeat_index"]))) if ss else None
        v = {"PER": float(best["per"]) if best else None}
        for mm in ["SongBench", "MuQ-MuLan", "AllMusicCaps", "Q3O"]:
            row = by_sm.get((s, mm))
            v[mm] = float(row["value"]) if (row and row.get("status") == "complete" and row.get("value") is not None) else None
        cand5[s] = v
    sel_slots = [exp_sel[p] for p in sorted(exp_sel)] if exp_sel else []

    def stats_for(slots_):
        if not slots_: return None
        out = {"n": len(slots_)}
        edits = sum(int(byslot[s][0]["edits"]) if False else int(min(byslot[s], key=lambda r: (float(r["per"]), int(r["edits"]), abs(int(r["hyp_phonemes"]) - int(r["reference_phonemes"])), int(r["repeat_index"])))["edits"]) for s in slots_ if byslot.get(s))
        ref = sum(int(min(byslot[s], key=lambda r: (float(r["per"]), int(r["edits"]), abs(int(r["hyp_phonemes"]) - int(r["reference_phonemes"])), int(r["repeat_index"])))["reference_phonemes"]) for s in slots_ if byslot.get(s))
        out["sum_edits"] = edits; out["sum_ref_phonemes"] = ref
        out["micro_PER_pct"] = 100.0 * edits / ref if ref else None
        for mm in ["SongBench", "MuQ-MuLan", "AllMusicCaps", "Q3O"]:
            vv = [cand5[s][mm] for s in slots_ if cand5[s].get(mm) is not None]
            out["mean_" + mm] = (sum(vv) / len(vv)) if vv else None
            out["n_" + mm] = len(vv)
        return out

    all_slots = slot_ids
    ag = {"all_384": stats_for(all_slots), "selected_192": stats_for(sel_slots)}
    if langmap:
        for lg in sorted(set(langmap.values())):
            slots_l = [s for s in all_slots if langmap.get(int(s.split("_p")[1].split("_")[0])) == lg]
            sel_l = [s for s in sel_slots if langmap.get(int(s.split("_p")[1].split("_")[0])) == lg]
            ag[f"all_384_{lg}"] = stats_for(slots_l)
            ag[f"selected_{lg}"] = stats_for(sel_l)

    # --- truncation / empty / outlier stats ---
    def repeat_diag(slot):
        ss = byslot.get(slot, [])
        return {"n": len(ss), "truncated": sum(1 for r in ss if r.get("truncated")),
                "all4_truncated": len(ss) == 4 and all(r.get("truncated") for r in ss),
                "empty": sum(1 for r in ss if r.get("empty") or int(r.get("hyp_phonemes", 1)) == 0)}
    trunc_all = [s for s in all_slots if repeat_diag(s)["truncated"] > 0]
    trunc4 = [s for s in all_slots if repeat_diag(s)["all4_truncated"]]
    empty = [s for s in all_slots if repeat_diag(s)["empty"] > 0]
    diag = {"candidates_any_truncated": len(trunc_all), "candidates_all4_truncated": len(trunc4),
            "all4_truncated_slots": trunc4, "any_truncated_slots": trunc_all,
            "candidates_with_empty_repeat": len(empty), "empty_slots": empty,
            "truncated_repeats": sum(repeat_diag(s)["truncated"] for s in all_slots),
            "selected_192_any_truncated": [s for s in sel_slots if repeat_diag(s)["truncated"] > 0],
            "selected_192_all4_truncated": [s for s in sel_slots if repeat_diag(s)["all4_truncated"]]}
    # outliers
    pers = [(s, cand5[s]["PER"]) for s in all_slots if cand5[s]["PER"] is not None]
    diag["per_top10"] = sorted(pers, key=lambda x: -x[1])[:10]
    diag["per_bottom10"] = sorted(pers, key=lambda x: x[1])[:10]
    diag["per_gt_100"] = sum(1 for _, v in pers if v > 1.0)

    # --- bootstrap (prompt unit, language stratified) ---
    boot_rows = []
    def micro_from_slots(ss):
        e = sum(int(min(byslot[s], key=lambda r: (float(r["per"]), int(r["edits"]), abs(int(r["hyp_phonemes"]) - int(r["reference_phonemes"])), int(r["repeat_index"])))["edits"]) for s in ss if byslot.get(s))
        den = sum(int(min(byslot[s], key=lambda r: (float(r["per"]), int(r["edits"]), abs(int(r["hyp_phonemes"]) - int(r["reference_phonemes"])), int(r["repeat_index"])))["reference_phonemes"]) for s in ss if byslot.get(s))
        return 100.0 * e / den if den else None
    def mean_from_slots(ss, mm):
        vv = [cand5[s][mm] for s in ss if cand5[s].get(mm) is not None]
        return sum(vv) / len(vv) if vv else None

    if langmap:
        prompts_by_lang = {}
        for pi in sorted(byprompt): prompts_by_lang.setdefault(langmap.get(pi, "?"), []).append(pi)
    else:
        prompts_by_lang = {"all": sorted(byprompt)}
    rng = np.random.default_rng(args.seed)
    boot_stats = {
        "all_384": [("micro_PER_pct", lambda ss: micro_from_slots(ss)),
                    ("mean_SongBench", lambda ss: mean_from_slots(ss, "SongBench")),
                    ("mean_MuQ-MuLan", lambda ss: mean_from_slots(ss, "MuQ-MuLan")),
                    ("mean_AllMusicCaps", lambda ss: mean_from_slots(ss, "AllMusicCaps")),
                    ("mean_Q3O", lambda ss: mean_from_slots(ss, "Q3O"))],
        "selected_192": [("micro_PER_pct", lambda ss: micro_from_slots(ss)),
                         ("mean_SongBench", lambda ss: mean_from_slots(ss, "SongBench")),
                         ("mean_MuQ-MuLan", lambda ss: mean_from_slots(ss, "MuQ-MuLan")),
                         ("mean_AllMusicCaps", lambda ss: mean_from_slots(ss, "AllMusicCaps")),
                         ("mean_Q3O", lambda ss: mean_from_slots(ss, "Q3O"))],
    }
    # precompute prompt-level slot lists for both scopes
    prompt_all = {pi: [f"B_p{pi:03d}_c0", f"B_p{pi:03d}_c1"] for pi in byprompt}
    prompt_sel = {pi: [exp_sel[pi]] for pi in exp_sel}
    for scope, fns in boot_stats.items():
        src = prompt_all if scope == "all_384" else prompt_sel
        for stat, fn in fns:
            point = fn([s for pi in sorted(byprompt) for s in src.get(pi, [])] if scope == "all_384" else [s for pi in sorted(exp_sel) for s in src[pi]])
            if point is None: continue
            vals = []
            for _ in range(args.boot):
                pick = []
                for lg, pis in prompts_by_lang.items():
                    arr = np.array(pis); ch = rng.choice(arr, size=len(arr), replace=True)
                    for pi in ch: pick.extend(src.get(int(pi), []))
                v = fn(pick)
                if v is not None: vals.append(v)
            if not vals: continue
            lo, hi = np.percentile(vals, [2.5, 97.5])
            boot_rows.append({"scope": scope, "statistic": stat, "estimate": point, "ci_low": float(lo), "ci_high": float(hi),
                              "n_boot": len(vals), "seed": args.seed, "unit": "prompt", "stratified": "language"})

    # --- write outputs ---
    rc = {"schema": "yue2-v15-independent-recompute/1", "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
          "tag": args.tag, "root": str(root), "inputs": {f: sha(root / f) for f in ["candidate_scores_B.csv", "selected_192_B.csv", "asr_repeats_B.jsonl", "metric_results_B.jsonl", "generation_runs_B.jsonl"] if (root / f).exists()},
          "checks": checks, "errors": errors[:500], "n_errors": len(errors), "warnings": warnings,
          "counts": {"candidate_rows": len(cand), "asr_repeats": len(reps), "metric_rows": len(mets), "selected_rows": len(sel), "q3o_rows": mc.get("Q3O", 0)},
          "aggregates": ag, "diagnostics": diag}
    ok = (len(errors) == 0) and checks.get("candidate_rows_384") and checks.get("asr_repeat_rows_1536") and has_q3o
    rc["verdict"] = "PASS" if ok else ("PASS_4_OF_5_NO_Q3O" if len(errors) == 0 and not has_q3o else "FAIL")
    (out / "INDEPENDENT_RECOMPUTE.json").write_text(json.dumps(rc, indent=2) + "\n")
    (out / "WSB_STATISTICS.json").write_text(json.dumps({"schema": "yue2-v15-wsb-statistics/1", "tag": args.tag,
        "counts": rc["counts"], "aggregates": ag, "diagnostics": diag,
        "bootstrap": {"unit": "prompt", "n": args.boot, "seed": args.seed, "stratified": "language", "ci": "two-sided 95 percentile"}}, indent=2) + "\n")
    with open(out / "WSB_BOOTSTRAP_CI.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["scope", "statistic", "estimate", "ci_low", "ci_high", "n_boot", "seed", "unit", "stratified"])
        w.writeheader()
        for r in boot_rows: w.writerow(r)
    (out / "bootstrap_rows.json").write_text(json.dumps(boot_rows, indent=2) + "\n")
    print(json.dumps({"verdict": rc["verdict"], "n_errors": len(errors), "errors": errors[:20], "counts": rc["counts"], "aggregates": ag}, indent=1)[:5000])
    return 0 if (len(errors) == 0 or args.allow_partial) else 2


if __name__ == "__main__":
    sys.exit(main())
