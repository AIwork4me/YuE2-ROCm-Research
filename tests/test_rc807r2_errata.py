#!/usr/bin/env python3
"""RC807-R.2 ER-01/ER-03 regression tests (pure CPU, no git branches needed)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from rc807r2_supersession import evaluate  # noqa: E402


def row(pr, path, disposition):
    return {"pr": str(pr), "path": path, "disposition": disposition}


def main():
    ok = True

    def check(name, condition, detail=""):
        nonlocal ok
        print(("PASS " if condition else "FAIL ") + name + (" :: " + detail if detail else ""))
        ok = ok and condition

    # A PR with any PENDING_* path can never be READY, regardless of counts.
    pending = evaluate([
        row(30, "scripts/a.py", "EXACT_TRANSFER"),
        row(30, "scripts/b.py", "PENDING_TRANSFER"),
    ])
    check("pending_transfer_blocks_ready",
          pending[0]["recommendation"] == "RETAIN_OPEN_PARTIAL"
          and "PENDING_TRANSFER" in pending[0]["remaining_blocker"])

    # MERGED-equivalent without evidence is not an accepted disposition.
    review = evaluate([row(31, "scripts/c.py", "PENDING_SEMANTIC_REVIEW")])
    check("semantic_review_blocks_ready",
          review[0]["recommendation"] == "RETAIN_OPEN_PARTIAL")

    # Fully evidenced PR becomes READY without any hard-coded PR number.
    ready = evaluate([
        row(99, "scripts/a.py", "EXACT_TRANSFER"),
        row(99, "evidence/x.wav", "EXCLUDED_RESTRICTED"),
        row(99, "reports/x.json", "SUPERSEDED_WITH_EVIDENCE"),
    ])
    check("evidence_gate_allows_ready", ready[0]["recommendation"] == "READY_FOR_HISTORICAL_CLOSURE")

    # Total asset counts come from the PR diff, not the whole tree.
    check("per_pr_counts", ready[0]["changed_paths"] == 3)

    # ER-01 recomputation invariants on the sealed scoreboard.
    board = json.loads((ROOT / "reports/rc74p2/MATCHED_AB_SCOREBOARD.json").read_text())
    for arm, entry in board["scoreboard"].items():
        requests = entry["per_request"]
        tokens = sum(r["abc_tokens"] + r["semantic_tokens"] for r in requests)
        ar = sum(r["ar_total_seconds"] for r in requests)
        agg = ar / tokens * 1000.0
        check(f"aggregate_ar_matches_receipt[{arm}]",
              abs(agg - entry["ar_ms_per_token_mean"]) < 0.01,
              f"recomputed {agg:.3f} vs claimed {entry['ar_ms_per_token_mean']}")
        sem_tokens = sum(r["semantic_tokens"] for r in requests)
        sem_seconds = sum(r["semantic_seconds_only"] for r in requests)
        check(f"semantic_only_is_distinct[{arm}]",
              abs(sem_seconds / sem_tokens * 1000.0 - entry["ar_ms_per_token_mean"]) > 0.01,
              "semantic-only ms/token must not equal aggregate AR ms/token")

    print("ALL_PASS" if ok else "SOME_FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
