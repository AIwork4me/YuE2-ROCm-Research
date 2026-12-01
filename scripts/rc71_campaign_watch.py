#!/usr/bin/env python3
"""RC7.1 — campaign completion watcher: launches the M8 evaluation chain
automatically when the formal campaign reaches 384/384 with zero unresolved
failures. Idempotent; exits if the eval already ran."""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
CAMPAIGN = Path("/data/yue2/rc71/runs/rc7_1_wsb_full_20261201T023021Z")
EVAL = Path("/data/yue2/rc71/eval_full")
MARK = EVAL / ".launched"
LOG = "/data/yue2/rc71/logs/m8_eval_chain.log"


def main() -> int:
    while True:
        s = CAMPAIGN / "campaign_summary.json"
        if not s.is_file():
            time.sleep(120)
            continue
        d = json.loads(s.read_text())
        if d.get("fresh_generated", 0) + d.get("resumed_this_run", 0) == 384 \
                and d.get("failed", 0) == 0 and d.get("pending", 0) == 0:
            if MARK.is_file():
                print("eval already launched")
                return 0
            EVAL.mkdir(parents=True, exist_ok=True)
            MARK.write_text(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
            steps = [
                ("inputs", [sys.executable, str(REPO / "scripts/rc71_build_eval_inputs.py"),
                            "--campaign", str(CAMPAIGN), "--out", str(EVAL),
                            "--expected", "384"]),
                ("per", ["/data/yue2/environments/per-asr-vllm/bin/python",
                         str(REPO / "scripts/rc71_run_per.py"),
                         "--campaign", str(CAMPAIGN), "--out", str(EVAL),
                         "--repeats", "4", "--expected", "384"]),
                ("select", [sys.executable, str(REPO / "scripts/rc71_select_192.py"),
                            "--campaign", str(CAMPAIGN), "--out", str(EVAL),
                            "--expected", "384"]),
                ("metrics", ["/data/yue2/benchmark/WildSongBench/evaluation/wsb_metrics/.venvs/metrics/bin/python",
                             str(REPO / "scripts/rc71_run_metrics.py"),
                             "--campaign", str(CAMPAIGN), "--out", str(EVAL)]),
                ("q3o", ["/data/yue2/benchmark/WildSongBench/evaluation/wsb_metrics/.venvs/metrics/bin/python",
                         str(REPO / "scripts/rc71_run_q3o.py"),
                         "--campaign", str(CAMPAIGN), "--out", str(EVAL)]),
            ]
            ok = True
            for name, cmd in steps:
                print(f"[watch:{name}] launching", flush=True)
                with open(LOG, "a") as logf:
                    r = subprocess.run([str(c) for c in cmd], stdout=logf,
                                       stderr=subprocess.STDOUT)
                if r.returncode != 0:
                    print(f"[watch:{name}] FAILED rc={r.returncode}", flush=True)
                    with open(LOG, "a") as logf:
                        logf.write(f"\n[watch] step {name} FAILED rc={r.returncode}\n")
                    ok = False
                    break
            print("[watch] eval chain " + ("COMPLETE" if ok else "INCOMPLETE"),
                  flush=True)
            return 0 if ok else 1
        time.sleep(180)


if __name__ == "__main__":
    sys.exit(main())
