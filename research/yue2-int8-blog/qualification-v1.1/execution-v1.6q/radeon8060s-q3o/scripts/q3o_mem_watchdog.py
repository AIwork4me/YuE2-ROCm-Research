#!/usr/bin/env python3
"""Independent memory sampler + watchdog for the Q3O audio-tower probe (observation + protection).

Runs as a SEPARATE PROCESS from the GPU worker (sibling, own session), so a worker that is blocked
inside a GPU/MIOpen call cannot stall the sampler (the in-process MemoryTimeline thread can).

  * samples every --interval-s: worker /proc/<pid>/status (VmRSS, RssAnon, VmSwap, VmHWM), WSL
    /proc/meminfo (MemAvailable, SwapFree), and the worker's own GPU counters that the worker
    publishes in the stage file (torch allocated/reserved are host-side counters, no sync needed)
  * follows the worker's stage file (STAGES.jsonl, fsync'ed by the worker on every operator
    enter/exit) and stamps every sample with the operator that is currently OPEN
  * continuously rewrites LAST_OPEN_OPERATOR.json (fsync) so the last entered-but-not-exited
    operator is on disk even if the worker is SIGKILLed
  * watchdog: SIGTERM (+SIGKILL after --kill-grace-s) the worker's process group when
      - MemAvailable < --min-avail-mib for --trip-samples consecutive samples, or
      - worker VmSwap > --max-swap-gib, or
      - worker RssAnon > --max-rss-anon-gib, or
      - wall time > --max-wall-s (stall protection)
    and records WATCHDOG_TRIP.json with the reason and the open operator.

Never touches computation. Written for WSL2 (procfs)."""
from __future__ import annotations

import argparse
import csv
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path


def utcnow():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def read_status(pid: int) -> dict:
    out = {}
    try:
        with open(f"/proc/{pid}/status") as f:
            for line in f:
                k = line.split(":", 1)[0]
                if k in ("VmRSS", "VmHWM", "VmSwap", "RssAnon", "RssFile", "RssShmem", "Threads", "State"):
                    v = line.split(":", 1)[1].split()
                    out[k] = int(v[0]) if v and v[0].isdigit() else (v[0] if v else None)
    except OSError:
        out["State"] = "gone"
    return out


def read_meminfo() -> dict:
    out = {}
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith(("MemTotal", "MemFree", "MemAvailable", "SwapTotal", "SwapFree", "Cached", "Shmem")):
                    k, v = line.split(":", 1)
                    out["wsl_" + k + "_kB"] = int(v.split()[0])
    except OSError:
        pass
    return out


def read_last_stage(stage_file: Path, offset: int, stack: list | None = None, last: dict | None = None):
    """Incrementally follow the worker's stage journal. `stack` (open operators) and `last` (last event)
    are PERSISTENT across calls: an operator that was entered earlier stays open until its exit event
    arrives, even if no new event is written for a long time. Returns (new_offset, stack, last)."""
    stack = [] if stack is None else stack
    try:
        with open(stage_file, "rb") as f:
            f.seek(offset)
            for raw in f:
                if not raw.endswith(b"\n"):
                    break  # partial line (writer mid-write): re-read it next time
                offset += len(raw)
                raw = raw.strip()
                if not raw:
                    continue
                try:
                    ev = json.loads(raw)
                except ValueError:
                    continue
                last = ev
                if ev.get("ev") == "enter":
                    stack.append(ev)
                elif ev.get("ev") == "exit" and stack:
                    stack.pop()
    except OSError:
        pass
    return offset, stack, last


def _pick(*srcs, key):
    for s in srcs:
        if isinstance(s, dict) and key in s:
            return s[key]
    return None


def build_rec(open_op: dict | None, last: dict | None, st: dict, mi: dict, t0: float, now: float | None = None) -> dict:
    """One external sampler row (pure). Never raises on missing operators/events."""
    now = time.time() if now is None else now
    return {"ts": utcnow(), "elapsed_s": round(now - t0, 2), "worker_state": st.get("State"),
            "open_operator": open_op.get("op") if open_op else None,
            "open_operator_enter_s": open_op.get("elapsed_s") if open_op else None,
            "open_operator_age_s": (round(now - t0 - float(open_op.get("elapsed_s") or 0), 2) if open_op else None),
            "gpu_allocated_bytes": _pick(open_op, last, key="alloc"),
            "gpu_reserved_bytes": _pick(open_op, last, key="reserved"),
            "last_event": last.get("op") if last else None,
            **{k + "_kB": v for k, v in st.items() if k != "State" and isinstance(v, int)},
            **mi}


def write_json_atomic(path: Path, obj):
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=str)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pid", type=int, required=True, help="worker pid (its process group is signalled)")
    ap.add_argument("--stages", required=True, help="worker STAGES.jsonl")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--interval-s", type=float, default=0.5)
    ap.add_argument("--min-avail-mib", type=float, default=1500.0)
    ap.add_argument("--trip-samples", type=int, default=4)
    ap.add_argument("--max-swap-gib", type=float, default=6.0)
    ap.add_argument("--max-rss-anon-gib", type=float, default=40.0)
    ap.add_argument("--max-wall-s", type=float, default=3600.0)
    ap.add_argument("--kill-grace-s", type=float, default=15.0)
    ap.add_argument("--tag", default="", help="run tag; CSV is per-run when given")
    a = ap.parse_args()
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    stages = Path(a.stages)
    suffix = ("_" + a.tag) if a.tag else ""
    csv_path = out / f"EXTERNAL_MEMORY_TIMELINE{suffix}.csv"
    t0 = time.time()
    offset, low_streak, tripped = 0, 0, None
    stack, last = [], None
    peak = {"VmRSS_kB": 0, "RssAnon_kB": 0, "VmSwap_kB": 0, "gpu_allocated_bytes": 0, "gpu_reserved_bytes": 0}
    min_avail = None
    w = None
    with open(csv_path, "a", newline="") as f:
        while True:
            st = read_status(a.pid)
            mi = read_meminfo()
            offset, stack, last = read_last_stage(stages, offset, stack, last)
            open_op = stack[-1] if stack else None
            rec = build_rec(open_op, last, st, mi, t0)
            if w is None:
                w = csv.DictWriter(f, fieldnames=list(rec.keys())); w.writeheader()
            w.writerow(rec); f.flush()
            avail_mib = mi.get("wsl_MemAvailable_kB", 10**9) / 1024
            min_avail = avail_mib if min_avail is None else min(min_avail, avail_mib)
            for k in peak:
                if rec.get(k, 0) and rec[k] > peak[k]:
                    peak[k] = rec[k]
            # persist the open operator immediately (survives SIGKILL of the worker)
            write_json_atomic(out / f"LAST_OPEN_OPERATOR{suffix}.json", {"ts": utcnow(), "open_operator": open_op, "open_stack_depth": len(stack),
                                                                 "worker": st, "min_avail_mib_so_far": round(min_avail, 1)})
            # watchdog
            reason = None
            if st.get("State") == "gone":
                reason = "worker_gone"
            else:
                if avail_mib < a.min_avail_mib:
                    low_streak += 1
                    if low_streak >= a.trip_samples:
                        reason = f"MemAvailable {avail_mib:.0f} MiB < {a.min_avail_mib:.0f} MiB for {low_streak} samples"
                else:
                    low_streak = 0
                if reason is None and st.get("VmSwap", 0) / 2**20 > a.max_swap_gib:
                    reason = f"worker VmSwap {st['VmSwap']/2**20:.2f} GiB > {a.max_swap_gib} GiB"
                if reason is None and st.get("RssAnon", 0) / 2**30 > a.max_rss_anon_gib:
                    reason = f"worker RssAnon {st['RssAnon']/2**30:.2f} GiB > {a.max_rss_anon_gib} GiB"
                if reason is None and (time.time() - t0) > a.max_wall_s:
                    reason = f"wall {time.time()-t0:.0f}s > {a.max_wall_s:.0f}s (stall protection)"
            if reason and st.get("State") != "gone":
                tripped = reason
                write_json_atomic(out / f"WATCHDOG_TRIP{suffix}.json", {"ts": utcnow(), "reason": reason, "open_operator": open_op,
                                                                "worker": st, "wsl": mi, "elapsed_s": round(time.time() - t0, 1)})
                try:
                    os.killpg(os.getpgid(a.pid), signal.SIGTERM)
                except (ProcessLookupError, PermissionError):
                    try: os.kill(a.pid, signal.SIGTERM)
                    except ProcessLookupError: pass
                time.sleep(a.kill_grace_s)
                try:
                    os.killpg(os.getpgid(a.pid), signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    try: os.kill(a.pid, signal.SIGKILL)
                    except ProcessLookupError: pass
                break
            if st.get("State") == "gone":
                break
            time.sleep(a.interval_s)
    summary = {"schema": "yue2-v16q-external-memory-watchdog/1", "recorded_utc": utcnow(), "worker_pid": a.pid,
               "watchdog_tripped": tripped, "wall_seconds": round(time.time() - t0, 1),
               "peak": {k: (round(v / 2**20, 3) if k.endswith("_kB") else v) for k, v in peak.items()},
               "min_wsl_MemAvailable_mib": round(min_avail, 1) if min_avail is not None else None,
               "thresholds": {"min_avail_mib": a.min_avail_mib, "trip_samples": a.trip_samples, "max_swap_gib": a.max_swap_gib,
                              "max_rss_anon_gib": a.max_rss_anon_gib, "max_wall_s": a.max_wall_s},
               "note": "gpu counters are the worker's published torch.cuda memory_allocated/reserved at the last stage event"}
    write_json_atomic(out / f"EXTERNAL_MEMORY_SUMMARY{suffix}.json", summary)
    print(json.dumps(summary), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
