#!/usr/bin/env python3
"""Paired prompt-stratified bootstrap and non-inferiority analysis (CPU only).

Reads public Q scoring tables; resamples 192 prompts with replacement within
frozen language strata (94 zh + 98 en), 20,000 times, seed 74074. Both arms
and both candidates stay together per prompt; micro PER recomputes numerator
and denominator on every resample.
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


def load_targets():
    # official targets carry language and frozen prompt/target binding
    p = Path(os.environ.get("WSB_EVAL_ROOT", "evaluator/wsb_eval_rocm")) / "data/evaluation_targets.jsonl"
    if not p.is_file():
        p = Q / "protocol" / "targets_languages.json"
        rows = json.loads(p.read_text())
        return {int(r["prompt_index"]): r["lang"] for r in rows}
    return {int(json.loads(x)["prompt_index"]): json.loads(x)["lang"]
            for x in p.read_text().splitlines() if x.strip()}


def percentile(values, q):
    return float(np.percentile(values, q))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scoring-root", type=Path, default=Q / "evidence" / "scoring")
    ap.add_argument("--out", type=Path, default=Q / "analysis" / "bootstrap_results.json")
    ap.add_argument("--resamples", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=74074)
    args = ap.parse_args()
    languages = load_targets()
    cands = list(csv.DictReader((args.scoring_root / "candidate_scores.csv").open()))
    # map (arm,i,j) -> metrics
    data = {}
    for r in cands:
        try:
            i = int(r["prompt_index"]); j = int(r["candidate_index"])
            per = float(r["per"]) if r["per"] not in ("", "None") else None
            edits = int(r["asr_edits"]) if r["asr_edits"] not in ("", "None") else None
            ref = int(r["asr_ref_phonemes"]) if r["asr_ref_phonemes"] not in ("", "None") else None
        except Exception:
            continue
        vals = {}
        for k in ("per", "songbench", "mulan", "allmusiccaps", "q3o"):
            v = r.get(k)
            vals[k] = float(v) if v not in (None, "", "None") else None
        data[(r["arm"], i, j)] = {"per": per, "edits": edits, "ref": ref, **vals,
                                  "selected": r.get("selected") == "True"}
    prompts = sorted({i for (_, i, _) in data})
    if not prompts:
        print("no candidate data")
        return 0
    rng = np.random.default_rng(args.seed)
    # per-prompt selected candidate per arm from current selected flag
    chosen = {"A": {}, "B": {}}
    for arm in ("A", "B"):
        for i in prompts:
            opts = [data[(arm, i, j)] for j in (0, 1) if (arm, i, j) in data]
            sel = [x for x in opts if x["selected"]]
            if sel:
                chosen[arm][i] = sel[0]
    paired_prompts = [i for i in prompts if i in chosen["A"] and i in chosen["B"]]
    by_lang = {"zh": [i for i in paired_prompts if languages.get(i) == "zh"],
               "en": [i for i in paired_prompts if languages.get(i) == "en"]}
    def point_selected(arm, metric):
        rows = [chosen[arm][i] for i in prompts if i in chosen[arm]]
        if metric == "per":
            e = sum(x["edits"] for x in rows if x["edits"] is not None)
            r = sum(x["ref"] for x in rows if x["ref"] is not None)
            return (100.0 * e / r if r else None), len(rows)
        vals = [x[metric] for x in rows if x[metric] is not None]
        return (sum(vals) / len(vals) if vals else None), len(vals)
    def point_all(arm, metric):
        rows = [data[(arm, i, j)] for i in prompts for j in (0, 1) if (arm, i, j) in data]
        if metric == "per":
            e = sum(x["edits"] for x in rows if x["edits"] is not None)
            r = sum(x["ref"] for x in rows if x["ref"] is not None)
            return (100.0 * e / r if r else None), len(rows)
        vals = [x[metric] for x in rows if x[metric] is not None]
        return (sum(vals) / len(vals) if vals else None), len(vals)
    P = args.resamples
    samples = []
    strata = [np.array(by_lang["zh"]), np.array(by_lang["en"])]
    for _ in range(P):
        drawn = []
        for s in strata:
            if len(s):
                drawn.extend(rng.choice(s, size=len(s), replace=True).tolist())
        samples.append(drawn)
    results = {"schema": "yue2-qual-bootstrap/1", "resamples": P, "seed": args.seed,
               "unit": "prompt (both arms + both candidates resampled together)",
               "strata": {k: len(v) for k, v in by_lang.items()},
               "candidate_prompt_count": len(prompts),
               "complete_prompts": len(paired_prompts), "metrics": {}}
    for metric in ("per", "songbench", "mulan", "allmusiccaps", "q3o"):
        block = {"selected": {}, "all_candidates": {}, "delta_selected": {}}
        for arm in ("A", "B"):
            pt, n = point_selected(arm, metric)
            block["selected"][arm] = {"point": pt, "n": n}
            pt2, n2 = point_all(arm, metric)
            block["all_candidates"][arm] = {"point": pt2, "n": n2}
        # bootstrap for metrics with paired prompts available
        avail = paired_prompts
        if avail and block["selected"]["A"]["point"] is not None and block["selected"]["B"]["point"] is not None:
            diffs = []
            for drawn in samples:
                # use only prompts with both arms available
                ids = [i for i in drawn if i in chosen["A"] and i in chosen["B"]]
                if not ids:
                    continue
                if metric == "per":
                    vals = {}
                    for arm in ("A", "B"):
                        rows = [chosen[arm][i] for i in ids if i in chosen[arm]]
                        e = sum(x["edits"] for x in rows if x["edits"] is not None)
                        r = sum(x["ref"] for x in rows if x["ref"] is not None)
                        vals[arm] = 100.0 * e / r if r else math.nan
                else:
                    vals = {}
                    for arm in ("A", "B"):
                        vs = [chosen[arm][i][metric] for i in ids
                              if i in chosen[arm] and chosen[arm][i][metric] is not None]
                        vals[arm] = sum(vs) / len(vs) if vs else math.nan
                diffs.append(vals["B"] - vals["A"])
            diffs = np.array([d for d in diffs if math.isfinite(d)])
            if len(diffs):
                block["delta_selected"] = {
                    "point": block["selected"]["B"]["point"] - block["selected"]["A"]["point"],
                    "ci95_low": percentile(diffs, 2.5), "ci95_high": percentile(diffs, 97.5),
                    "ci98_one_sided99_low": percentile(diffs, 1.0),
                    "ci98_one_sided99_high": percentile(diffs, 99.0),
                    "bootstrap_n": int(len(diffs)),
                }
        results["metrics"][metric] = block
    # non-inferiority assessment relative to pre-registered engineering limits
    ni = {}
    for metric, key, limit in (("per", "per_pp", LIMITS["per_pp"]),
                               ("songbench", "songbench", LIMITS["songbench"]),
                               ("q3o", "q3o", LIMITS["q3o"]),
                               ("mulan", "mulan", LIMITS["mulan"]),
                               ("allmusiccaps", "allmusiccaps", LIMITS["allmusiccaps"])):
        d = results["metrics"][metric].get("delta_selected", {})
        if "ci98_one_sided99_high" in d and len(prompts) == 192 and len(avail) == 192:
            if metric == "per":
                passed = d["ci98_one_sided99_high"] < limit
            else:
                passed = d["ci98_one_sided99_low"] > -limit
            ni[metric] = {"limit": limit, "direction": "upper" if metric == "per" else "lower",
                          "bound": d["ci98_one_sided99_high"] if metric == "per" else d["ci98_one_sided99_low"],
                          "passed": bool(passed), "complete": True}
        elif "ci98_one_sided99_high" in d:
            ni[metric] = {"limit": limit, "passed": None, "complete": False,
                          "reason": "incomplete paired coverage: assessed only at 192/192",
                          "provisional_pair_count": len(avail),
                          "provisional_bound": d["ci98_one_sided99_high"] if metric == "per" else d["ci98_one_sided99_low"]}
        else:
            ni[metric] = {"limit": limit, "passed": None, "complete": False,
                          "reason": "incomplete paired coverage"}
    results["noninferiority_reference"] = ni
    results["all_five_joint_pass"] = bool(len(prompts) == 192 and all(
        v.get("passed") for v in ni.values()))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps({"out": str(args.out), "prompts": len(prompts),
                      "metrics": list(results["metrics"])}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
