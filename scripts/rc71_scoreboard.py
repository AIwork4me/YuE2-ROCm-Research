#!/usr/bin/env python3
"""RC7.1 M9 — Build the final five-metric scoreboard + official comparison
tables from the (audited) evaluation outputs. Pure recompute from receipts;
no summary trust.

References (re-verified from the frozen sources this session):
  - official paper values (mission table, cross-checked against the
    WildSongBench dataset card / frozen benchmark results in the bundle)
  - author SGLang values (sglang PR #42106 issue comment, frozen receipt)
  - RC6.1 W7900 values (reports/developer_reference/rc6_1 receipts)
  - RC7.1 (this campaign, fresh 384 + fresh evaluation)
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

REFERENCES = {
    "songbench": {"paper": 6.7316, "author": 6.7146, "rc61": 6.742109,
                  "direction": "higher_better", "unit": "score"},
    "per": {"paper": 8.44, "author": 8.1471, "rc61": 8.448788,
            "direction": "lower_better", "unit": "percent"},
    "mulan": {"paper": 0.5068, "author": 0.49960, "rc61": 0.504299,
              "direction": "higher_better", "unit": "similarity"},
    "allmusiccaps": {"paper": 0.4054, "author": 0.40825, "rc61": 0.403000,
                     "direction": "higher_better", "unit": "similarity"},
    "q3o": {"paper": 4.6819, "author": None, "rc61": 4.342293,
            "direction": "higher_better", "unit": "score_0_5"},
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", type=Path, required=True)
    ap.add_argument("--out-csv", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    a = ap.parse_args()

    d = a.eval_dir
    sel_ids = [c["id"] for c in json.loads(
        (d / "rc7_1_selected_192_manifest.json").read_text())["candidates"]]

    def songbench_vals():
        vals, dims = [], {}
        for cid in sel_ids:
            v = json.loads((d / "receipts" / cid / "songbench.json").read_text())
            s = v["result"]["scores"]
            vals.append(sum(s[k] for k in ("Melody", "Arrangement",
                                           "Musicality", "Vocal",
                                           "Instrumental", "Mixing",
                                           "Structure")) / 7)
            for k, x in s.items():
                dims.setdefault(k, []).append(x)
        return vals, {k: round(statistics.mean(v), 6) for k, v in dims.items()}

    def metric_vals(metric):
        vals = []
        for cid in sel_ids:
            v = json.loads((d / "receipts" / cid / (metric + ".json")).read_text())
            vals.append(v["result"]["scores"][metric])
        return vals

    def q3o_vals():
        vals = []
        for cid in sel_ids:
            v = json.loads((d / "q3o" / "receipts" / cid / "q3o.json").read_text())
            vals.append(v["q3o"]["overall_0_5"])
        return vals

    def per_selected():
        rows = [json.loads(l) for l in
                (d / "per_full" / "rows.jsonl").read_text().splitlines() if l.strip()]
        by_id = {r["id"]: r for r in rows}
        micro_e = sum(by_id[c]["edits"] for c in sel_ids)
        micro_n = sum(by_id[c]["reference_phonemes"] for c in sel_ids)
        macro = statistics.mean(by_id[c]["per"] for c in sel_ids)
        sdi = {k: sum(by_id[c]["sdi"][k] for c in sel_ids)
               for k in ("substitutions", "deletions", "insertions")}
        return (micro_e / micro_n * 100.0, macro * 100.0, sdi,
                len(rows))

    sb, sb_dims = songbench_vals()
    mul = metric_vals("mulan")
    amc = metric_vals("allmusiccaps")
    q3o = q3o_vals()
    per_micro, per_macro, sdi, per_rows = per_selected()

    rc71 = {"songbench": statistics.mean(sb), "per": per_micro,
            "mulan": statistics.mean(mul), "allmusiccaps": statistics.mean(amc),
            "q3o": statistics.mean(q3o)}

    rows = []
    for m in ("songbench", "per", "mulan", "allmusiccaps", "q3o"):
        r = REFERENCES[m]
        v = rc71[m]
        dp = v - r["paper"]
        d61 = v - r["rc61"]
        rel = dp / r["paper"] * 100
        rows.append({
            "metric": m, "unit": r["unit"], "direction": r["direction"],
            "official_paper": r["paper"], "author_sglang": r["author"],
            "rc61_w7900": r["rc61"], "rc71_w7900": round(v, 6),
            "delta_vs_paper": round(dp, 4),
            "delta_vs_paper_pct": round(rel, 2),
            "delta_vs_rc61": round(d61, 4),
            "samples": len(sel_ids),
        })
    with open(a.out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    out = {"schema": "rc71/scoreboard/1",
           "per_rows_total": per_rows, "selected": len(sel_ids),
           "per_macro_pct": round(per_macro, 4), "per_sdi": sdi,
           "songbench_dimensions": sb_dims,
           "scoreboard": rows,
           "notes": [
               "PER: this campaign's fresh 384 candidates x 4 official ASR "
               "repeats, vLLM-native ROCm engine (corrected family), official "
               "best-of-2 selection and micro aggregation.",
               "SongBench/MuLan/AllMusicCaps: official frozen evaluator on the "
               "selected-192 MP3s; ROCm torch-family substitution receipt-recorded.",
               "Q3O: RC6.1-proven ROCm judge (thinker-only BF16 hybrid placement); "
               "official CUDA equivalence NOT established.",
               "Reference values re-verified this session from the frozen sources; "
               "different evaluator backends/generations are NOT strictly "
               "same-caliber comparisons.",
           ]}
    a.out_json.write_text(json.dumps(out, indent=1))
    for r in rows:
        print(f"{r['metric']}: paper {r['official_paper']} author {r['author_sglang']} "
              f"rc61 {r['rc61_w7900']} rc71 {r['rc71_w7900']} "
              f"(d_paper {r['delta_vs_paper']:+})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
