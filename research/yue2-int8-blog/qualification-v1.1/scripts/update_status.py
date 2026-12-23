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
    import csv as _csv
    sel_rows = {}
    for arm in ("A", "B"):
        sp = Q / "evidence/scoring" / f"selected_192_{arm}.csv"
        sel_rows[arm] = list(_csv.DictReader(sp.open())) if sp.is_file() else []
    scoring["selected_A_completed"] = len(sel_rows["A"])
    scoring["selected_B_completed"] = len(sel_rows["B"])
    col_map = {"PER": "per", "SongBench": "songbench", "MuQ-MuLan": "mulan",
               "AllMusicCaps": "allmusiccaps", "Q3O": "q3o"}
    selected_total = 0
    for metric in ("PER", "SongBench", "MuQ-MuLan", "AllMusicCaps", "Q3O"):
        rows = [r for r in mres if r.get("metric") == metric
                and r.get("value") is not None and r.get("status") == "complete"]
        scoring["metrics"][metric]["completed"] = len(rows)
        scol = col_map[metric]
        sel_done = sum(1 for arm in ("A", "B") for r in sel_rows[arm]
                       if r.get(scol) not in ("", None, "None"))
        scoring["metrics"][metric]["selected_completed"] = sel_done
        selected_total += sel_done
    scoring["selected_results_completed_total"] = selected_total
    gen_n = gen.get("wsb_completed_slots", 0)
    mech_n = gen.get("mechanism_completed", 0)
    gates = status.setdefault("gates", {})
    gates["GEN_FULL"] = "PASS" if gen_n == 768 else ("PARTIAL" if gen_n > 0 else "BLOCKED")
    gates["STANDARD_EVAL"] = "PASS" if (scoring["selected_A_completed"] == 192
                                        and scoring["selected_B_completed"] == 192) else (
                                        "PARTIAL" if selected_total > 0 else "BLOCKED")
    gates["EXTENDED_EVAL"] = "PASS" if scoring["metric_results_completed_total"] == 3840 else (
                                        "PARTIAL" if scoring["metric_results_completed_total"] > 0 else "BLOCKED")
    kern_ok = all((Q / "evidence/kernel" / f"{a}_summary.json").is_file() for a in ("A", "R", "B"))
    gates["KERNEL_ATTRIBUTION"] = "PASS" if kern_ok else "PARTIAL"
    gates["BLOG_READY"] = "BLOCKED"
    status["updated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    status_path.write_text(json.dumps(status, indent=2) + "\n")
    if args.print:
        print(json.dumps({"generation": status["generation"],
                          "scoring": {k: v for k, v in status["scoring"].items() if k != "metrics"}},
                         indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
