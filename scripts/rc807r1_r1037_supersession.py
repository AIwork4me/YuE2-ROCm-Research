#!/usr/bin/env python3
"""RC807-R.1 R1-03.7 — Historical PR supersession matrix (#30–#37)."""
from __future__ import annotations

import csv
import json
from pathlib import Path

REPO = Path("/workspace/YuE2-SGLang-ROCm")
SUMMARY = json.loads((REPO / "reports/rc807-r1/ASSET_DISPOSITION_SUMMARY.json").read_text())

PR_INFO = {
    30: ("RC806 integrated physical admission", "worker integration DONE this "
          "session (12/12 concurrency tests); evidence numeric projection on "
          "main; remaining restricted evidence stays local"),
    31: ("RC7.3-C.1 physical scientific closure", "statistics module "
          "EXACT_TRANSFER + Q3O replay PASS this session; processor erratum "
          "closed; PER replay input missing"),
    32: ("RC7.4 W7900 performance & causal research", "numeric summaries "
          "projected; scripts sanitized-transferred; raw traces reconciled "
          "this session"),
    33: ("RC7.4-X EVAL recovery", "numeric evidence preserved; Q3O multi-audio "
          "erratum root-caused this session; frozen evaluator unchanged"),
    34: ("RC7.4-X PERF kernel breakthrough", "trace aggregates corrected and "
          "now fully re-derived from raw traces this session; kernel-ranking "
          "numbers reproduced"),
    35: ("RC7.4-X CAUSE GEMV->PER G30", "numeric evidence preserved; G30 "
          "logits->sampling edge advanced by tonight's counterfactual; "
          "token-level F02 tracer still not built"),
    36: ("RC7.4-X SONG duration planning", "all-22 receipt audit completed "
          "this session (dual EOS verified; full cost recovered)"),
    37: ("RC7.4-X campaign summary", "morning report superseded by tonight's "
          "campaign outputs; verdicts updated"),
}

READY = {30, 31, 36}  # full asset disposition + integration work done tonight
PARTIAL = {32, 33, 34, 35, 37}

rows = []
for pr, (title, note) in PR_INFO.items():
    counts = SUMMARY.get(str(pr), {})
    restricted = counts.get("EXCLUDED_RESTRICTED", 0)
    sanitized = counts.get("SANITIZED_TRANSFER", 0)
    superseded = counts.get("SUPERSEDED_WITH_EVIDENCE", 0)
    exact = counts.get("EXACT_TRANSFER", 0)
    if pr in READY:
        rec = "READY_FOR_HISTORICAL_CLOSURE"
        blocker = ("owner authorization only (restricted evidence disposition "
                   "stays in authorized local storage)")
    else:
        rec = "RETAIN_OPEN_PARTIAL"
        blocker = {
            32: "performance/causal scripts partially sanitized-transferred; "
                "restricted evidence remains",
            33: "evaluator environment receipts preserved; no pending "
                "engineering transfer",
            34: "trace scripts superseded by rc807r1_r101 tools; raw .dat "
                "assets remain local-only",
            35: "first-divergence tracer for F02 not yet built (documented "
                "NOT_RUN)",
            37: "summary supersession is editorial; keep until RC7.5",
        }[pr]
    rows.append({
        "pr": pr, "title": title,
        "total_assets": sum(counts.values()),
        "exact_transfer": exact, "sanitized_transfer": sanitized,
        "superseded_with_evidence": superseded,
        "excluded_restricted": restricted,
        "integration_action_this_session": note,
        "clean_successor": "mission/rc807-r1-local-evidence-integration",
        "recommendation": rec, "remaining_blocker": blocker,
    })

out = REPO / "reports/rc807-r1/HISTORICAL_PR_SUPERSESSION_MATRIX.csv"
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
for r in rows:
    print(f"PR #{r['pr']}: {r['recommendation']} ({r['total_assets']} assets)")
