#!/usr/bin/env python3
"""RC807-R.2 ER-03 — evidence-gated historical PR supersession.

Reads the RC807-R.2 disposition matrix and computes each PR's status from
explicit gate predicates.  There is no hard-coded READY set: a PR becomes
READY_FOR_HISTORICAL_CLOSURE only when every changed path carries a concrete
target or citation and nothing needs transfer/semantic review.

Gate predicates (per changed path)
  PASS  EXACT_TRANSFER | CONTENT_ON_MAIN | SUPERSEDED_WITH_EVIDENCE | EXCLUDED_RESTRICTED | NOT_APPLICABLE
  FAIL  PENDING_TRANSFER | PENDING_SEMANTIC_REVIEW
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MATRIX = REPO / "reports/rc807-r2/FULL_ASSET_DISPOSITION_MATRIX.csv"
PASS = {
    "EXACT_TRANSFER",
    "CONTENT_ON_MAIN",
    "SUPERSEDED_WITH_EVIDENCE",
    "EXCLUDED_RESTRICTED",
    "NOT_APPLICABLE",
}


def evaluate(rows: list[dict]) -> list[dict]:
    """Pure gate computation; unit-tested without git access."""
    if not rows:
        raise SystemExit("empty disposition matrix")
    by_pr: dict[int, list[dict]] = {}
    for row in rows:
        by_pr.setdefault(int(row["pr"]), []).append(row)

    out_rows = []
    for pr in sorted(by_pr):
        items = by_pr[pr]
        counts: dict[str, int] = {}
        for item in items:
            counts[item["disposition"]] = counts.get(item["disposition"], 0) + 1
        blockers = sorted(
            {
                f"{item['disposition']}:{item['path']}"
                for item in items
                if item["disposition"] not in PASS
            }
        )
        gate_pass = not blockers
        out_rows.append(
            {
                "pr": pr,
                "changed_paths": len(items),
                "exact_transfer": counts.get("EXACT_TRANSFER", 0),
                "content_on_main": counts.get("CONTENT_ON_MAIN", 0),
                "superseded_with_evidence": counts.get("SUPERSEDED_WITH_EVIDENCE", 0),
                "excluded_restricted": counts.get("EXCLUDED_RESTRICTED", 0),
                "pending_transfer": counts.get("PENDING_TRANSFER", 0),
                "pending_semantic_review": counts.get("PENDING_SEMANTIC_REVIEW", 0),
                "not_applicable": counts.get("NOT_APPLICABLE", 0),
                "recommendation": (
                    "READY_FOR_HISTORICAL_CLOSURE"
                    if gate_pass
                    else "RETAIN_OPEN_PARTIAL"
                ),
                "remaining_blocker": (
                    "owner authorization only"
                    if gate_pass
                    else "; ".join(blockers[:8])
                    + (f"; +{len(blockers) - 8} more" if len(blockers) > 8 else "")
                ),
            }
        )
    return out_rows


def main() -> int:
    rows = list(csv.DictReader(open(MATRIX)))
    out_rows = evaluate(rows)

    out = REPO / "reports/rc807-r2/HISTORICAL_PR_SUPERSESSION_MATRIX.csv"
    with open(out, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(out_rows[0].keys()))
        writer.writeheader()
        writer.writerows(out_rows)
    (REPO / "reports/rc807-r2/HISTORICAL_PR_SUPERSESSION.json").write_text(
        json.dumps(
            {
                "schema": "rc807r2-supersession/1",
                "gate": "all changed paths must be transferred, content-addressed, or explicitly restricted",
                "prs": out_rows,
            },
            indent=1,
        )
        + "\n"
    )
    for row in out_rows:
        print(f"PR #{row['pr']}: {row['recommendation']} ({row['changed_paths']} changed)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
