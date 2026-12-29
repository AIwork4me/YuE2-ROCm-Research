#!/usr/bin/env python3
"""Windows memory watchdog (mission §7) — SIBLING process of the GPU worker. Samples the worker's private bytes /
RSS, system available memory and the WDDM GPU committed bytes (PDH) every --interval seconds; writes
WATCHDOG_TIMELINE.csv and LAST_SAMPLE.json; terminates ONLY the worker it was given (--pid) when
  * system available memory < --min-available-gib for --consecutive samples, or
  * WDDM GPU total committed > --max-committed-gib for --consecutive samples, or
  * worker private bytes > --max-private-gib, or
  * wall time > --wall-min,
then writes WATCHDOG_TRIP.json. It never touches any other process."""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pid", type=int, required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--interval", type=float, default=1.0)
    ap.add_argument("--min-available-gib", type=float, default=10.0)
    ap.add_argument("--max-committed-gib", type=float, default=70.0)
    ap.add_argument("--max-private-gib", type=float, default=110.0)
    ap.add_argument("--wall-min", type=float, default=600.0)
    ap.add_argument("--consecutive", type=int, default=4)
    a = ap.parse_args()
    import psutil
    import q3o_win_worker as W
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    pdh = None; pdh_error = None
    try:
        pdh = W.GpuCounters()
    except Exception as exc:  # noqa: BLE001
        pdh_error = repr(exc)
    try:
        proc = psutil.Process(a.pid)
    except psutil.NoSuchProcess:
        (out / "WATCHDOG_TRIP.json").write_text(json.dumps({"reason": "worker pid not found at start", "pid": a.pid}), encoding="utf-8"); return 1
    t0 = time.time(); low = 0; high = 0; n = 0; peak = {"private": 0, "rss": 0, "committed": 0, "shared": 0, "sys_avail_min": 1e18}
    trip = None
    with open(out / "WATCHDOG_TIMELINE.csv", "w", newline="", encoding="utf-8") as f:
        w = None
        while True:
            try:
                mi = proc.memory_info(); vm = psutil.virtual_memory()
                g = pdh.sample() if pdh else {}
                rec = {"ts": W.utcnow(), "elapsed_s": round(time.time() - t0, 1), "worker_private_gib": round(int(getattr(mi, "private", 0) or mi.vms) / 2**30, 2),
                       "worker_rss_gib": round(mi.rss / 2**30, 2), "worker_page_faults": int(getattr(mi, "num_page_faults", 0)),
                       "sys_available_gib": round(vm.available / 2**30, 2), "sys_percent": vm.percent,
                       "gpu_dedicated_gib": round(g.get("gpu_dedicated_bytes", 0) / 2**30, 2), "gpu_shared_gib": round(g.get("gpu_shared_bytes", 0) / 2**30, 2),
                       "gpu_total_committed_gib": round(g.get("gpu_total_committed_bytes", 0) / 2**30, 2)}
            except psutil.NoSuchProcess:
                trip = "worker exited"; break
            if w is None:
                w = csv.DictWriter(f, fieldnames=list(rec.keys())); w.writeheader()
            w.writerow(rec); f.flush()
            (out / "LAST_SAMPLE.json").write_text(json.dumps(rec), encoding="utf-8")
            n += 1
            peak["private"] = max(peak["private"], rec["worker_private_gib"]); peak["rss"] = max(peak["rss"], rec["worker_rss_gib"])
            peak["committed"] = max(peak["committed"], rec["gpu_total_committed_gib"]); peak["shared"] = max(peak["shared"], rec["gpu_shared_gib"])
            peak["sys_avail_min"] = min(peak["sys_avail_min"], rec["sys_available_gib"])
            low = low + 1 if rec["sys_available_gib"] < a.min_available_gib else 0
            high = high + 1 if rec["gpu_total_committed_gib"] > a.max_committed_gib else 0
            if low >= a.consecutive:
                trip = f"system available {rec['sys_available_gib']} GiB < {a.min_available_gib} for {a.consecutive} samples"; 
            elif high >= a.consecutive:
                trip = f"GPU committed {rec['gpu_total_committed_gib']} GiB > {a.max_committed_gib} for {a.consecutive} samples"
            elif rec["worker_private_gib"] > a.max_private_gib:
                trip = f"worker private bytes {rec['worker_private_gib']} GiB > {a.max_private_gib}"
            elif time.time() - t0 > a.wall_min * 60:
                trip = f"wall time > {a.wall_min} min"
            if trip:
                try:
                    proc.kill()
                except Exception as exc:  # noqa: BLE001
                    trip += f" (kill failed: {exc!r})"
                break
            time.sleep(a.interval)
    doc = {"schema": "yue2-r3-windows-watchdog/1", "pid": a.pid, "trip": trip, "samples": n, "elapsed_s": round(time.time() - t0, 1), "peak": peak,
           "thresholds": {"min_available_gib": a.min_available_gib, "max_committed_gib": a.max_committed_gib, "max_private_gib": a.max_private_gib, "wall_min": a.wall_min},
           "pdh_error": pdh_error}
    (out / "WATCHDOG_TRIP.json").write_text(json.dumps(doc, indent=1), encoding="utf-8")
    print(json.dumps(doc), flush=True)
    return 0 if trip == "worker exited" else 2


if __name__ == "__main__":
    raise SystemExit(main())
