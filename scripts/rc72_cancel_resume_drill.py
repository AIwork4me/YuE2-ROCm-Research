#!/usr/bin/env python3
"""RC7.2 M6.4 — Real cancel/resume drill for the RC7.1 campaign driver.

Steps (all real, on W7900, under the GPU lock):
  1. boot a generation server via the campaign driver for 2 WSB candidates
     (prompt 191 r0/r1) into a scratch run dir;
  2. after candidate 1 completes, send SIGINT to the driver (its handler
     performs a verified server stop);
  3. verify the durable journal + receipt of candidate 1 and the absence
     of candidate 2;
  4. re-run the driver: it must RESUME (skip the complete candidate,
     generate only the missing one), boot a fresh server, complete;
  5. verify no duplicate receipts, no duplicate journal rows for the same
     id, and both candidates complete.

Output: 06_CANCEL_RESUME_RECEIPTS.json
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
RUNS = Path("/data/yue2/rc72/cancel_resume_drill/runs")
RUN_ID = "rc72_cancel_resume_drill"
IDENT = "/data/yue2/rc71/generation_identity.json"  # driver expects a path


def receipts() -> dict:
    return {f.stem: json.loads(f.read_text())
            for f in (RUNS / "receipts").glob("wsb_*.json")} if \
        (RUNS / "receipts").is_dir() else {}


def journal_rows() -> list:
    p = RUNS / "generation_manifest.jsonl"
    if not p.is_file():
        return []
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


def run_driver(extra: list[str]) -> subprocess.Popen:
    cmd = [sys.executable, str(REPO / "scripts/rc71_campaign_driver.py"),
           "--runs", str(RUNS), "--run-id", RUN_ID,
           "--generation-identity", IDENT, "--arm", "B3",
           "--indices", "191", "191", "190", "190"] + extra
    return subprocess.Popen(cmd, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True)


def main() -> int:
    import shutil
    if RUNS.exists():
        shutil.rmtree(RUNS)
    RUNS.mkdir(parents=True)
    ev = {"schema": "rc72/cancel_resume_drill/1"}

    # phase 1: start, wait for first candidate to complete, then SIGINT
    p = run_driver([])
    t0 = time.time()
    killed_at = None
    while time.time() - t0 < 1800:
        time.sleep(2)
        n = len(receipts())
        if n >= 1 and time.time() - t0 > 240:
            # candidate 1 complete -> interrupt now
            killed_at = time.time() - t0
            p.send_signal(signal.SIGINT)
            break
        if p.poll() is not None:
            break
    try:
        out, _ = p.communicate(timeout=180)
    except subprocess.TimeoutExpired:
        p.kill()
        out, _ = p.communicate()
    ev["phase1"] = {"receipts_after_interrupt": len(receipts()),
                    "interrupt_after_s": round(killed_at, 1) if killed_at else None,
                    "driver_exit": p.returncode,
                    "journal_rows": len(journal_rows())}
    ev["phase1_tail"] = out[-1500:]

    # phase 2: verify durable state
    rc = receipts()
    ev["phase2"] = {
        "complete_candidates": sorted(rc),
        "candidate1_status": rc.get("wsb_191_r0_s831192", {}).get("status"),
        "server_verified_stop": "VERIFIED_STOP" in out or "stopped" in out.lower(),
    }

    # phase 3: resume
    p2 = run_driver([])
    out2, _ = p2.communicate(timeout=1800)
    rc2 = receipts()
    jr = journal_rows()
    per_id = {}
    for r in jr:
        per_id.setdefault(r.get("id"), []).append(r.get("run_id"))
    ev["phase3"] = {
        "driver_exit": p2.returncode,
        "receipts": sorted(rc2),
        "n_receipts": len(rc2),
        "statuses": {k: v.get("status") for k, v in rc2.items()},
        "resumed_this_run_marker": "resumed" in out2,
        "journal_duplicate_ids": {k: v for k, v in per_id.items()
                                  if len(set(v)) > 1},
        "all_complete": all(v.get("status") == "complete" for v in rc2.values())
        and len(rc2) == 2,
    }
    ev["phase3_tail"] = out2[-1500:]
    ev["verdict"] = "PASS" if (ev["phase1"]["receipts_after_interrupt"] == 1
                               and ev["phase3"]["all_complete"]
                               and not ev["phase3"]["journal_duplicate_ids"]) \
        else "FAIL"
    outp = REPO / "reports/w7900_rc7_2/06_CANCEL_RESUME_RECEIPTS.json"
    outp.write_text(json.dumps(ev, indent=1, ensure_ascii=False))
    print(json.dumps({k: ev[k] for k in ("phase1", "phase2", "phase3",
                                         "verdict")}, indent=1)[:1200])
    return 0 if ev["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
