#!/usr/bin/env python3
"""Summarize a rocprofv3 kernel_trace.csv file (counts, duration, timeline)."""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
from pathlib import Path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out-summary", required=True)
    ap.add_argument("--out-timeline", required=True)
    ap.add_argument("--max-rows", type=int, default=3000)
    args = ap.parse_args()
    path = Path(args.csv)
    with path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    counts = collections.Counter()
    totals = collections.Counter()
    events = []
    t0 = None
    for r in rows:
        name = r.get("Kernel_Name", "")
        try:
            start = int(float(r.get("Start_Timestamp", 0)))
            end = int(float(r.get("End_Timestamp", 0)))
        except Exception:
            start = end = 0
        dur = max(0, end - start)
        t0 = start if t0 is None else min(t0, start)
        counts[name] += 1
        totals[name] += dur
        events.append({"name": name, "start": start, "end": end, "dur_ns": dur,
                       "stream": r.get("Stream_Id", ""), "grid": r.get("Grid_Size_X", "")})
    events.sort(key=lambda x: x["start"])
    total = sum(totals.values()) or 1
    def count_sub(s):
        return sum(v for k, v in counts.items() if s in k)
    top = [{"kernel": k, "count": counts[k], "total_ns": totals[k],
            "avg_ns": round(totals[k] / counts[k], 2),
            "share": round(totals[k] / total, 6)}
           for k in sorted(totals, key=lambda x: totals[x], reverse=True)[:20]]
    summary = {
        "schema": 1,
        "tool": "rocprofv3 1.4.1 --kernel-trace",
        "raw_csv": path.name,
        "raw_csv_bytes": path.stat().st_size,
        "raw_csv_sha256": sha256_file(path),
        "kernel_dispatch_count": len(rows),
        "unique_kernel_names": len(counts),
        "gemv_int8_block_kernel_launches": count_sub("gemv_int8_block_kernel"),
        "quantize_act_h128_kernel_launches": count_sub("quantize_act_h128_kernel"),
        "gemv_bf16_kernel_launches": count_sub("gemv_bf16_kernel"),
        "top_kernels": top,
    }
    out_s, out_t = Path(args.out_summary), Path(args.out_timeline)
    out_s.parent.mkdir(parents=True, exist_ok=True)
    out_t.parent.mkdir(parents=True, exist_ok=True)
    out_s.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with out_t.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["index", "relative_start_ms", "duration_us", "stream", "grid_x", "kernel"])
        for i, e in enumerate(events[: args.max_rows]):
            w.writerow([i, round((e["start"] - (t0 or 0)) / 1e6, 6), round(e["dur_ns"] / 1000.0, 3),
                        e["stream"], e["grid"], e["name"]])
    print(json.dumps({k: summary[k] for k in (
        "kernel_dispatch_count", "gemv_int8_block_kernel_launches",
        "quantize_act_h128_kernel_launches", "gemv_bf16_kernel_launches")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
