#!/usr/bin/env python3
"""Paired prompt-stratified bootstrap and non-inferiority analysis (CPU only).

Reads public Q scoring tables; resamples prompts within frozen language strata
(94 zh + 98 en), 20,000 times, seed 74074. Both arms and both candidates stay
together per prompt. For each metric the point estimate and interval use the
same prompt intersection where BOTH arms have a complete selected value. Any
metric with fewer than 192 paired prompts is formally INCOMPLETE and cannot
contribute to a joint PASS.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path

import numpy as np

Q = Path(__file__).resolve().parents[1]
LIMITS = {"per_pp": 3.0, "songbench": 0.30, "q3o": 0.25,
          "mulan": 0.03, "allmusiccaps": 0.03}
METRIC_COLS = {"per": "per", "songbench": "songbench", "mulan": "mulan",
               "allmusiccaps": "allmusiccaps", "q3o": "q3o"}


def load_targets():
    p = Path(os.environ.get("WSB_EVAL_ROOT", "evaluator/wsb_eval_rocm")) / "data/evaluation_targets.jsonl"
    if not p.is_file():
        p = Q / "protocol" / "targets_languages.json"
        rows = json.loads(p.read_text())
        return {int(r["prompt_index"]): r["lang"] for r in rows}
    return {int(json.loads(x)["prompt_index"]): json.loads(x)["lang"]
            for x in p.read_text().splitlines() if x.strip()}


def percentile(values, q):
    return float(np.percentile(values, q))


def fnum(v):
    if v in (None, "", "None"):
        return None
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scoring-root", type=Path, default=Q / "evidence" / "scoring")
    ap.add_argument("--out", type=Path, default=Q / "analysis" / "bootstrap_results.json")
    ap.add_argument("--resamples", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=74074)
    args = ap.parse_args()
    languages = load_targets()
    cands = list(csv.DictReader((args.scoring_root / "candidate_scores.csv").open()))
    data = {}
    for r in cands:
        try:
            i = int(r["prompt_index"]); j = int(r["candidate_index"])
        except Exception:
            continue
        vals = {k: fnum(r.get(k)) for k in METRIC_COLS}
        edits = fnum(r.get("asr_edits"))
        ref = fnum(r.get("asr_ref_phonemes"))
        data[(r["arm"], i, j)] = {
            "per": vals["per"], "edits": int(edits) if edits is not None else None,
            "ref": int(ref) if ref is not None else None,
            "songbench": vals["songbench"], "mulan": vals["mulan"],
            "allmusiccaps": vals["allmusiccaps"], "q3o": vals["q3o"],
            "selected": str(r.get("selected", "")).lower() == "true",
            "status": r.get("status"),
        }
    prompts = sorted({i for (_, i, _) in data})
    if not prompts:
        print("no candidate data")
        return 0
    rng = np.random.default_rng(args.seed)
    chosen = {"A": {}, "B": {}}
    for arm in ("A", "B"):
        for i in prompts:
            opts = [data[(arm, i, j)] for j in (0, 1) if (arm, i, j) in data]
            sel = [x for x in opts if x["selected"]]
            if len(sel) == 1:
                chosen[arm][i] = sel[0]
    P = args.resamples

    def has_metric(rec, metric):
        if rec is None:
            return False
        if metric == "per":
            return rec["per"] is not None and rec["edits"] is not None and rec["ref"] is not None
        return rec[metric] is not None

    def point(rows_a, rows_b, metric):
        if not rows_a or not rows_b:
            return None, None
        if metric == "per":
            ea = sum(x["edits"] for x in rows_a); ra = sum(x["ref"] for x in rows_a)
            eb = sum(x["edits"] for x in rows_b); rb = sum(x["ref"] for x in rows_b)
            if not ra or not rb:
                return None, None
            return 100.0 * ea / ra, 100.0 * eb / rb
        return (sum(x[metric] for x in rows_a) / len(rows_a),
                sum(x[metric] for x in rows_b) / len(rows_b))

    def boot_indices(ids):
        by_lang = {"zh": [pos for pos, i in enumerate(ids) if languages.get(i) == "zh"],
                   "en": [pos for pos, i in enumerate(ids) if languages.get(i) == "en"]}
        draws = np.empty((P, len(ids)), dtype=np.int16)
        pos = 0
        for lang in ("zh", "en"):
            stratum = np.asarray(by_lang[lang], dtype=np.int64)
            n = len(stratum)
            if n == 0:
                continue
            idx = rng.integers(0, n, size=(P, n))
            draws[:, pos:pos + n] = stratum[idx]
            pos += n
        return draws, {k: len(v) for k, v in by_lang.items()}

    results = {"schema": "yue2-qual-bootstrap/1", "resamples": P, "seed": args.seed,
               "unit": "prompt (both arms + both candidates resampled together)",
               "candidate_prompt_count": len(prompts), "metrics": {}}
    per_metric_intersection = {}
    for metric in METRIC_COLS:
        inter = [i for i in prompts if i in chosen["A"] and i in chosen["B"]
                 and has_metric(chosen["A"][i], metric)
                 and has_metric(chosen["B"][i], metric)]
        per_metric_intersection[metric] = inter
        block = {"selected": {}, "all_candidates": {}, "delta_selected": {},
                 "paired_prompt_count": len(inter),
                 "required_prompt_count": 192, "complete": len(inter) == 192}
        rows_a = [chosen["A"][i] for i in inter]
        rows_b = [chosen["B"][i] for i in inter]
        pa, pb = point(rows_a, rows_b, metric)
        block["selected"]["A"] = {"point": pa, "n": len(inter)}
        block["selected"]["B"] = {"point": pb, "n": len(inter)}
        # Explicit availability diagnostics (never used to fill the paired delta)
        block["available_selected"] = {
            a: sum(1 for i in prompts if i in chosen[a] and has_metric(chosen[a][i], metric))
            for a in ("A", "B")}
        for arm in ("A", "B"):
            allrows = [data[(arm, i, j)] for i in prompts for j in (0, 1)
                       if (arm, i, j) in data and has_metric(data[(arm, i, j)], metric)]
            if metric == "per":
                e = sum(x["edits"] for x in allrows); r = sum(x["ref"] for x in allrows)
                pv = 100.0 * e / r if r else None
            else:
                pv = sum(x[metric] for x in allrows) / len(allrows) if allrows else None
            block["all_candidates"][arm] = {"point": pv, "n": len(allrows)}
        if inter:
            draws, strata_counts = boot_indices(inter)
            block["bootstrap_strata"] = strata_counts
            if metric == "per":
                ea = np.asarray([chosen["A"][i]["edits"] for i in inter], dtype=np.float64)
                ra = np.asarray([chosen["A"][i]["ref"] for i in inter], dtype=np.float64)
                eb = np.asarray([chosen["B"][i]["edits"] for i in inter], dtype=np.float64)
                rb = np.asarray([chosen["B"][i]["ref"] for i in inter], dtype=np.float64)
                va = 100.0 * ea[draws].sum(axis=1) / ra[draws].sum(axis=1)
                vb = 100.0 * eb[draws].sum(axis=1) / rb[draws].sum(axis=1)
            else:
                va_arr = np.asarray([chosen["A"][i][metric] for i in inter], dtype=np.float64)
                vb_arr = np.asarray([chosen["B"][i][metric] for i in inter], dtype=np.float64)
                va = va_arr[draws].mean(axis=1)
                vb = vb_arr[draws].mean(axis=1)
            diffs = vb - va
            diffs = diffs[np.isfinite(diffs)]
            if len(diffs) and pa is not None and pb is not None:
                block["delta_selected"] = {
                    "point": pb - pa,
                    "ci95_low": percentile(diffs, 2.5),
                    "ci95_high": percentile(diffs, 97.5),
                    "ci98_one_sided99_low": percentile(diffs, 1.0),
                    "ci98_one_sided99_high": percentile(diffs, 99.0),
                    "bootstrap_n": int(len(diffs)),
                }
        results["metrics"][metric] = block
    # non-inferiority assessment relative to pre-registered engineering limits
    ni = {}
    for metric, limit in (("per", LIMITS["per_pp"]), ("songbench", LIMITS["songbench"]),
                          ("q3o", LIMITS["q3o"]), ("mulan", LIMITS["mulan"]),
                          ("allmusiccaps", LIMITS["allmusiccaps"])):
        block = results["metrics"][metric]
        d = block.get("delta_selected", {})
        if block["complete"] and "ci98_one_sided99_high" in d:
            bound = d["ci98_one_sided99_high"] if metric == "per" else d["ci98_one_sided99_low"]
            passed = bound < limit if metric == "per" else bound > -limit
            ni[metric] = {"limit": limit, "direction": "upper" if metric == "per" else "lower",
                          "bound": bound, "passed": bool(passed), "complete": True}
        else:
            ni[metric] = {"limit": limit, "passed": None, "complete": False,
                          "reason": ("incomplete paired coverage: assessed only at 192/192"
                                     if not block["complete"] else "no bootstrap delta"),
                          "provisional_pair_count": block["paired_prompt_count"],
                          "provisional_bound": d.get("ci98_one_sided99_high" if metric == "per"
                                                     else "ci98_one_sided99_low")}
    results["noninferiority_reference"] = ni
    all_complete = all(v.get("complete") for v in ni.values())
    all_pass = all_complete and all(v.get("passed") is True for v in ni.values())
    results["all_five_joint_pass"] = bool(all_pass)
    results["all_five_joint_status"] = ("PASS" if all_pass else
                                        ("FAIL" if all_complete else "INCOMPLETE"))
    results["paired_selected_intersections"] = {
        k: len(v) for k, v in per_metric_intersection.items()}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps({"out": str(args.out), "prompts": len(prompts),
                      "paired_selected_intersections":
                          results["paired_selected_intersections"],
                      "joint_status": results["all_five_joint_status"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
