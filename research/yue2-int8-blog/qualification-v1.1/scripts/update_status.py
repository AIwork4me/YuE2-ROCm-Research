#!/usr/bin/env python3
"""Update Q/STATUS.json from local ledgers without inventing scores."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

Q = Path(__file__).resolve().parents[1]


def count_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state-root", type=Path, required=True)
    ap.add_argument("--print", action="store_true")
    args = ap.parse_args()
    state = args.state_root
    status_path = Q / "STATUS.json"
    status = json.loads(status_path.read_text())
    gen = status["generation"]
    mech_runs = []
    for p in (state / "mechanism_full/ledger/runs.jsonl",
              state / "mechanism_full/ledger/attempts.jsonl"):
        if p.name == "runs.jsonl":
            mech_runs = count_jsonl(p)
    ok_runs = [r for r in mech_runs if r.get("status") == "success"]
    gen["mechanism_completed"] = len(ok_runs)
    gen["mechanism_failed"] = len([r for r in mech_runs if r.get("status") == "failed"])
    warmups = count_jsonl(state / "mechanism_full/ledger/warmups.jsonl")
    gen["warmups_completed"] = sum(1 for w in warmups if w.get("status") == "success")
    wsb_completed = count_jsonl(state / "wsb/ledger/completed.jsonl")
    gen["wsb_completed_slots"] = len(wsb_completed)
    gen["wsb_arm_A_completed"] = sum(1 for r in wsb_completed if r.get("arm") == "A")
    gen["wsb_arm_B_completed"] = sum(1 for r in wsb_completed if r.get("arm") == "B")
    bypair = {}
    for r in wsb_completed:
        bypair.setdefault((r.get("prompt_index"), r.get("candidate_index")), set()).add(r.get("arm"))
    gen["wsb_pairs_completed"] = sum(1 for v in bypair.values() if v == {"A", "B"})
    gen["wsb_failed_slots"] = len(count_jsonl(state / "wsb/ledger/failures.jsonl"))
    scoring = status["scoring"]
    asr = count_jsonl(Q / "evidence/scoring/asr_repeats.jsonl")
    mres = count_jsonl(Q / "evidence/scoring/metric_results.jsonl")
    scoring["asr_repeats_completed"] = len(asr)
    scoring["metric_results_completed_total"] = len(
        [r for r in mres if r.get("value") is not None and r.get("status") == "complete"])
    for metric in ("PER", "SongBench", "MuQ-MuLan", "AllMusicCaps", "Q3O"):
        rows = [r for r in mres if r.get("metric") == metric and r.get("value") is not None]
        scoring["metrics"][metric]["completed"] = len(rows)
    status["updated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    status_path.write_text(json.dumps(status, indent=2) + "\n")
    if args.print:
        print(json.dumps({"generation": status["generation"],
                          "scoring": {k: v for k, v in status["scoring"].items() if k != "metrics"}},
                         indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
