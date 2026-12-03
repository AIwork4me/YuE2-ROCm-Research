#!/usr/bin/env python3
"""RC7.2 M5.3 — Statistical analysis: point estimates vs CI-based gates,
kept strictly separate (no gate flipping).

Computes:
  1. aggregate point estimates vs pre-registered tolerances (RC6.1 arm)
  2. per-prompt paired bootstrap for every pairing that is VALID:
     - PER: RC5.1-audio vs RC7.1-audio (same evaluator family)
     - Q3O: legacy(30 s) vs corrected(full audio) on the SAME audio bytes
  3. pilot CI gates re-stated verbatim (no re-grading)
"""
from __future__ import annotations

import json
import random
import statistics
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
R = REPO / "reports" / "w7900_rc7_2"

TOLERANCES = {"songbench": 0.10, "per": 2.0, "mulan": 0.01,
              "allmusiccaps": 0.01, "q3o": 0.10}


def bootstrap_ci(deltas, n_boot=10000, seed=20261202):
    rng = random.Random(seed)
    n = len(deltas)
    boots = sorted(sum(rng.choice(deltas) for _ in range(n)) / n
                   for _ in range(n_boot))
    return sum(deltas) / n, boots[49], boots[9750]


def per_paired():
    import csv
    a = {}
    with open("/tmp/opencode/rc6.1-audit/reports/w7900_rc5/rc5_1/"
              "07_PER_BEFORE_AFTER.csv") as f:
        for row in csv.DictReader(f):
            a[row["id"]] = float(row["per_corrected_vllm"])
    rows = {json.loads(l)["id"]: json.loads(l)
            for l in open("/data/yue2/rc71/eval_full/per_full/rows.jsonl")}
    ids = sorted(set(a) & set(rows))
    # per-prompt selected PER on both arms (re-derive the winner per arm)
    def sel(perc):
        out = {}
        for p in range(192):
            cs = [c for c in ids if c.startswith(f"wsb_{p:03d}_")]
            out[p] = min(cs, key=lambda c: perc[c])
        return out
    sa, sb = sel(a), sel({c: rows[c]["per"] for c in ids})
    deltas = [a[sa[p]] - rows[sb[p]]["per"] for p in range(192)]
    mean, lo, hi = bootstrap_ci(deltas)
    return {"pairing": "RC5.1 armB audio vs RC7.1 B3 audio (same vLLM "
            "engine family, independent campaigns)",
            "n_pairs": 192, "mean_delta": round(mean, 6),
            "ci95": [round(lo, 6), round(hi, 6)],
            "note": "positive = RC5.1 audio better (lower PER)"}


def q3o_paired():
    man = json.load(open("/data/yue2/rc71/eval_full/"
                         "rc7_1_selected_192_manifest.json"))
    legacy, corrected = {}, {}
    missing = 0
    for c in man["candidates"]:
        cid = c["id"]
        lp = Path(f"/data/yue2/rc71/eval_full/q3o/receipts/{cid}/q3o.json")
        cp = Path(f"/data/yue2/rc72/q3o_corrected/receipts/{cid}/q3o.json")
        legacy[cid] = json.loads(lp.read_text())["q3o"]["overall_0_5"]
        if cp.is_file():
            corrected[cid] = json.loads(cp.read_text())["q3o"]["overall_0_5"]
        else:
            missing += 1
    common = sorted(set(legacy) & set(corrected))
    if len(common) < 192:
        return {"state": "IN_PROGRESS", "n": len(common), "missing": missing}
    deltas = [corrected[c] - legacy[c] for c in common]
    mean, lo, hi = bootstrap_ci(deltas)
    return {"state": "COMPLETE",
            "pairing": "same audio bytes, same selection, same judge "
                       "(weights/prompts/decoding/placement); ONLY the "
                       "audio input length differs (30 s truncation vs "
                       "vLLM-parity full length)",
            "n_pairs": 192, "mean_delta": round(mean, 6),
            "ci95": [round(lo, 6), round(hi, 6)],
            "flips": {"up": sum(1 for d in deltas if d > 0),
                      "down": sum(1 for d in deltas if d < 0),
                      "unchanged": sum(1 for d in deltas if d == 0)},
            "legacy_mean": round(statistics.mean(legacy.values()), 6),
            "corrected_mean": round(statistics.mean(corrected.values()), 6)}


def main() -> int:
    out = {
        "schema": "rc72/statistical_analysis/1",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "levels": {
            "AGGREGATE_POINT_ESTIMATE_WITHIN_TOLERANCE": {
                m: {"rc71": abs(RC71V[m] - RC61V[m]) <= TOLERANCES[m]}
                for m in TOLERANCES
                for RC71V, RC61V in [(
                    {"songbench": 6.74099, "per": 8.702155, "mulan": 0.507012,
                     "allmusiccaps": 0.407567, "q3o": 4.363322},
                    {"songbench": 6.742109, "per": 8.448788, "mulan": 0.504299,
                     "allmusiccaps": 0.403000, "q3o": 4.342293})]
            },
            "PILOT_STATISTICAL_NON_INFERIORITY": {
                "n_prompts": 20, "source": "RC7.1 06_FIVE_METRIC_QUALITY_PILOT",
                "gates_as_recorded": {"songbench": "PASS", "per": "FAIL",
                                      "mulan": "FAIL", "allmusiccaps": "FAIL",
                                      "q3o": "FAIL"},
                "note": "pre-registered CI gates kept verbatim; n=20 was "
                        "mission-anticipated to be underpowered",
            },
            "FULL_STATISTICAL_NON_INFERIORITY": "see paired analyses; "
             "SongBench/MuLan/AMC cross-campaign pairing NOT POSSIBLE "
             "(RC6.1-era per-prompt metric receipts not retained); aggregate "
             "deltas only for those metrics",
        },
        "paired_bootstrap_10k": {"per_cross_audio": per_paired(),
                                 "q3o_same_audio": q3o_paired()},
    }
    # tolerance table
    deltas = {"songbench": 6.74099 - 6.742109, "per": 8.702155 - 8.448788,
              "mulan": 0.507012 - 0.504299,
              "allmusiccaps": 0.407567 - 0.403000, "q3o": 4.363322 - 4.342293}
    out["tolerance_table"] = {
        m: {"delta_rc71_vs_rc61": round(deltas[m], 6),
            "tolerance": TOLERANCES[m],
            "within": abs(deltas[m]) <= TOLERANCES[m]}
        for m in TOLERANCES}
    json.dump(out, open(R / "05_STATISTICAL_ANALYSIS.json", "w"), indent=1)
    print(json.dumps(out["paired_bootstrap_10k"], indent=1))
    print(json.dumps(out["tolerance_table"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
