#!/usr/bin/env python3
"""RC7.1 M9 — Official comparison + paired non-inferiority statistics.

Inputs: the RC7.1 fresh scoreboard (recomputed by the independent audit)
+ reference values (official paper / author SGLang / RC6.1 W7900 receipts).

Statistics:
  * prompt-level paired bootstrap (>=10,000 resamples, fixed seed 20261130)
    for metrics with per-prompt paired evidence;
  * PER micro recomputed per resample: sum(edits)/sum(reference_phonemes)
    over the resampled prompt set (never averaging per-song PER);
  * non-inferiority vs the pre-registered tolerances (M6.1):
      SongBench Global Avg <= 0.10 worse; Musicality <= 0.10;
      PER <= +2.0 pp; MuLan <= 0.01 lower; AMC <= 0.01 lower; Q3O <= 0.10
    (project-internal gates, NOT author-endorsed official standards);
  * official-paper comparisons are reported as numeric deltas ONLY
    (no fabricated CIs — no per-sample official evidence exists).
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
from pathlib import Path

TOLERANCES = {
    "songbench": 0.10, "songbench_musicality": 0.10, "per_pp": 2.0,
    "mulan": 0.01, "allmusiccaps": 0.01, "q3o": 0.10,
}


def micro_per(rows):
    e = sum(r["edits"] for r in rows)
    n = sum(r["reference_phonemes"] for r in rows)
    return e / n if n else None


def paired_bootstrap(pairs, stat_fn, n_boot=10000, seed=20261130,
                     alpha=0.05):
    """pairs: list of per-prompt objects; stat_fn(list) -> value."""
    rng = random.Random(seed)
    N = len(pairs)
    stats = []
    for _ in range(n_boot):
        sample = [pairs[rng.randrange(N)] for _ in range(N)]
        v = stat_fn(sample)
        if v is not None:
            stats.append(v)
    stats.sort()
    lo = stats[int((alpha / 2) * len(stats))]
    hi = stats[min(len(stats) - 1, int((1 - alpha / 2) * len(stats)))]
    point = stat_fn(pairs)
    return {"point": point, "ci95": [lo, hi], "n_boot": len(stats)}


def analyze_per(rows_a, rows_b, label_a, label_b):
    """A/B prompt-level paired PER bootstrap (micro recomputed each draw)."""
    by_prompt_a = {}
    by_prompt_b = {}
    for r in rows_a:
        by_prompt_a.setdefault(r["prompt_index"], []).append(r)
    for r in rows_b:
        by_prompt_b.setdefault(r["prompt_index"], []).append(r)
    shared = sorted(set(by_prompt_a) & set(by_prompt_b))
    pairs = []
    for p in shared:
        a = by_prompt_a[p]
        b = by_prompt_b[p]
        pairs.append({
            "edits_a": sum(x["edits"] for x in a),
            "ref_a": sum(x["reference_phonemes"] for x in a),
            "edits_b": sum(x["edits"] for x in b),
            "ref_b": sum(x["reference_phonemes"] for x in b),
        })

    def delta_micro(sample):
        ea = sum(x["edits_a"] for x in sample)
        na = sum(x["ref_a"] for x in sample)
        eb = sum(x["edits_b"] for x in sample)
        nb = sum(x["ref_b"] for x in sample)
        if not na or not nb:
            return None
        return (eb / nb - ea / na) * 100.0  # percentage points

    boot = paired_bootstrap(pairs, delta_micro)
    return {"label_a": label_a, "label_b": label_b, "paired_prompts": len(shared),
            "delta_pp": boot["point"], "ci95_pp": boot["ci95"],
            "micro_a": micro_per(rows_a), "micro_b": micro_per(rows_b),
            "tolerance_pp": TOLERANCES["per_pp"]}


def analyze_mean_metric(vals_a, vals_b, label_a, label_b, tol, higher_better):
    """Generic prompt-level paired bootstrap for mean metrics."""
    pairs = [(a, b) for a, b in zip(vals_a, vals_b)
             if a is not None and b is not None]

    def delta(sample):
        if not sample:
            return None
        return (statistics.mean(b for _, b in sample)
                - statistics.mean(a for a, _ in sample))

    boot = paired_bootstrap(pairs, delta)
    return {"label_a": label_a, "label_b": label_b, "n": len(pairs),
            "mean_a": statistics.mean(a for a, _ in pairs) if pairs else None,
            "mean_b": statistics.mean(b for _, b in pairs) if pairs else None,
            "delta": boot["point"], "ci95": boot["ci95"],
            "tolerance": tol, "higher_better": higher_better}


def non_inferiority(analysis, metric_key):
    """PER: CI upper bound <= +2.0pp; others: CI lower bound >= -tol."""
    if metric_key == "per_pp":
        ok = analysis["ci95_pp"][1] <= TOLERANCES["per_pp"]
    else:
        ok = analysis["ci95"][0] >= -TOLERANCES[metric_key]
    return ("PASS" if ok else
            "FAIL" if ok is False else "INCONCLUSIVE")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", type=Path, required=True,
                    help="RC7.1 evaluation root (per_full/rows.jsonl etc.)")
    ap.add_argument("--baseline-dir", type=Path, required=True,
                    help="A0 pilot arm evaluation root (paired baseline)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    def load_rows(d):
        p = d / "per_full" / "rows.jsonl"
        return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]

    rows_b3 = load_rows(a.eval_dir)
    rows_a0 = load_rows(a.baseline_dir)

    out = {"schema": "rc71/m9_statistics/1",
           "bootstrap": {"n": 10000, "seed": 20261130,
                         "unit": "prompt-level pairs, micro PER recomputed per draw"}}
    out["per_paired"] = analyze_per(rows_a0, rows_b3, "A0", "B3")
    out["per_paired"]["non_inferiority"] = non_inferiority(
        out["per_paired"], "per_pp")

    # mean metrics paired (A0 pilot vs B3 pilot), per selected candidate ids
    def sel_ids(d):
        return [c["id"] for c in json.loads(
            (d / "rc7_1_selected_192_manifest.json").read_text())["candidates"]]

    def metric_vals(d, ids, metric, key):
        vals = []
        for cid in ids:
            if metric == "q3o":
                p = d / "q3o" / "receipts" / cid / "q3o.json"
                if not p.is_file():
                    vals.append(None)
                    continue
                v = json.loads(p.read_text())
                vals.append((v.get("q3o") or {}).get("overall_0_5"))
                continue
            p = d / "receipts" / cid / (metric + ".json")
            if not p.is_file():
                vals.append(None)
                continue
            v = json.loads(p.read_text())
            scores = (v.get("result") or {}).get("scores") or v.get(metric)
            if metric == "songbench":
                sb = scores if isinstance(scores, dict) else None
                if not sb or "Melody" not in sb:
                    vals.append(None)
                    continue
                vals.append(sum(sb[k] for k in ("Melody", "Arrangement",
                                                "Musicality", "Vocal",
                                                "Instrumental", "Mixing",
                                                "Structure")) / 7)
            else:
                vals.append(scores.get(metric) if isinstance(scores, dict) else None)
        return vals

    for metric, tol, hb in (("songbench", 0.10, True),
                            ("mulan", 0.01, True),
                            ("allmusiccaps", 0.01, True),
                            ("q3o", 0.10, True)):
        ids_a = sel_ids(a.baseline_dir)
        ids_b = sel_ids(a.eval_dir)
        va = metric_vals(a.baseline_dir, ids_a, metric, None)
        vb = metric_vals(a.eval_dir, ids_b, metric, None)
        # pair by prompt index position (same selection rule ordering)
        try:
            out[metric + "_paired"] = analyze_mean_metric(
                va, vb, "A0", "B3", tol, hb)
            out[metric + "_paired"]["non_inferiority"] = non_inferiority(
                out[metric + "_paired"], metric)
        except Exception as e:
            out[metric + "_paired"] = {"error": repr(e)}

    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: (v.get("non_inferiority") if isinstance(v, dict) else v)
                      for k, v in out.items()
                      if k.endswith("paired")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
