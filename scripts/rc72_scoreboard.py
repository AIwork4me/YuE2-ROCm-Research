#!/usr/bin/env python3
"""RC7.2 M5 — Five-metric scoreboard builder (multi-arm, no mixing).

Arms (never mixed; each binds campaign x selection x evaluator identity):
  paper     official YuE2 paper values (WSB results.md full-precision)
  author    author SGLang reference (no Q3O provided)
  rc61      RC6.1 W7900 (RC5.1 audio corrected arm)
  rc71      RC7.1 W7900 (legacy judge arm — 30 s truncation disclosed)
  rc72      RC7.2 corrected Q3O arm (full-length audio, same audio bytes,
            same selection) — only if the corrected run is COMPLETE

Outputs: 05_FIVE_METRIC_SCOREBOARDS.csv, 05_OFFICIAL_REFERENCE_COMPARISON.json
"""
from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
R = REPO / "reports" / "w7900_rc7_2"

PAPER = {"songbench": 6.7316, "per": 8.44, "mulan": 0.5068,
         "allmusiccaps": 0.4054, "q3o": 4.6819}
AUTHOR = {"songbench": 6.7146, "per": 8.1471, "mulan": 0.49960,
          "allmusiccaps": 0.40825, "q3o": None}
RC61 = {"songbench": 6.742109, "per": 8.448788, "mulan": 0.504299,
        "allmusiccaps": 0.403000, "q3o": 4.342293}
RC71 = {"songbench": 6.74099, "per": 8.702155, "mulan": 0.507012,
        "allmusiccaps": 0.407567, "q3o": 4.363322}


def corrected_q3o(qdir: Path) -> tuple[float | None, int, str | None]:
    if not (qdir / "summary.json").is_file():
        return None, 0, "NOT_RUN"
    s = json.loads((qdir / "summary.json").read_text())
    if s.get("scored") == 192 and not s.get("failed"):
        return s["q3o_mean_0_5"], s["scored"], "COMPLETE"
    return s.get("q3o_mean_0_5"), s.get("scored"), "IN_PROGRESS"


def main() -> int:
    qdir = Path("/data/yue2/rc72/q3o_corrected")
    q72, n72, q72_state = corrected_q3o(qdir)
    rc72 = dict(RC71)
    rc72["q3o"] = q72 if q72_state == "COMPLETE" else None

    arms = {"paper": PAPER, "author": AUTHOR, "rc61": RC61, "rc71": RC71,
            "rc72": rc72}
    rows = []
    for metric in ("songbench", "per", "mulan", "allmusiccaps", "q3o"):
        for arm, vals in arms.items():
            v = vals.get(metric)
            rows.append({
                "metric": metric, "arm": arm, "value": v,
                "delta_vs_paper": (round(v - PAPER[metric], 6)
                                   if v is not None else None),
                "coverage": 192 if v is not None else 0,
            })
    import csv
    with open(R / "05_FIVE_METRIC_SCOREBOARDS.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    comparison = {
        "schema": "rc72/official_reference_comparison/1",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "arm_definitions": {
            "paper": "WSB results.md full-precision paper values (same "
                     "protocol, official audio, official CUDA evaluators)",
            "author": "author SGLang reference row (no Q3O provided)",
            "rc61": "RC6.1 W7900: RC5.1 armB audio x corrected vLLM ASR arm; "
                    "Q3O = legacy 30 s-truncated judge",
            "rc71": "RC7.1 W7900: fresh 384-candidate campaign, all five "
                    "metrics on same-round audio; Q3O = legacy 30 s-"
                    "truncated judge (DEFECT, disclosed)",
            "rc72": "RC7.2: same audio/selection as RC7.1 for four metrics; "
                    "Q3O = full-length audio corrected arm (identity-bound, "
                    f"state {q72_state}, n={n72})",
        },
        "q3o_corrected_arm_state": q72_state,
        "metrics": {m: {arm: arms[arm].get(m) for arm in arms}
                    for m in ("songbench", "per", "mulan", "allmusiccaps",
                              "q3o")},
        "notes": [
            "No sample exclusion anywhere: PER 8.702155% retains wsb_120.",
            "Arms are never mixed: RC7.2 Q3O is same-audio/same-selection "
            "re-scoring with one disclosed judge-input fix, everything else "
            "identical (weights/prompts/decoding/placement).",
            "Legacy Q3O values are retained and published alongside the "
            "corrected arm; both are shown in the scoreboard.",
        ],
    }
    json.dump(comparison, open(R / "05_OFFICIAL_REFERENCE_COMPARISON.json", "w"),
              indent=1)
    print(json.dumps({"q3o_rc72": q72, "state": q72_state, "n": n72}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
