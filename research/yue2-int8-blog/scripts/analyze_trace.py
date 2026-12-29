#!/usr/bin/env python3
"""Summarize a torch.profiler chrome trace: GPU kernel counts and timeline."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", required=True)
    ap.add_argument("--out-summary", required=True)
    ap.add_argument("--out-timeline", required=True)
    ap.add_argument("--max-timeline-rows", type=int, default=2000)
    args = ap.parse_args()
    trace_path = Path(args.trace)
    raw = json.loads(trace_path.read_text(encoding="utf-8"))
    events = raw if isinstance(raw, list) else raw.get("traceEvents", [])
    kernels = []
    for e in events:
        if e.get("ph") != "X":
            continue
        cat = str(e.get("cat", "")).lower()
        name = str(e.get("name", ""))
        if cat in ("kernel", "hipkernel") or "_kernel" in name or "gemv" in name.lower():
            dur = float(e.get("dur", 0.0))
            if dur <= 0:
                continue
            kernels.append({
                "name": name,
                "cat": e.get("cat", ""),
                "ts": float(e.get("ts", 0.0)),
                "dur_us": dur,
                "stream": (e.get("args") or {}).get("stream", ""),
            })
    kernels.sort(key=lambda x: x["ts"])
    t0 = kernels[0]["ts"] if kernels else 0.0
    stats = defaultdict(lambda: {"count": 0, "total_us": 0.0})
    for k in kernels:
        # normalize template suffix / parameter variations loosely by full name
        key = k["name"]
        stats[key]["count"] += 1
        stats[key]["total_us"] += k["dur_us"]
    rows = []
    for name, v in sorted(stats.items(), key=lambda kv: kv[1]["total_us"], reverse=True):
        rows.append({
            "kernel": name,
            "count": v["count"],
            "total_us": round(v["total_us"], 3),
            "avg_us": round(v["total_us"] / v["count"], 3),
            "share_of_kernel_time": round(v["total_us"] / max(sum(x["dur_us"] for x in kernels), 1e-9), 6),
        })
    def count_contains(sub):
        return sum(1 for k in kernels if sub in k["name"])
    summary = {
        "schema": 1,
        "trace_file": trace_path.name,
        "trace_bytes": trace_path.stat().st_size,
        "trace_sha256": sha256_file(trace_path),
        "kernel_event_count": len(kernels),
        "kernel_total_us": round(sum(x["dur_us"] for x in kernels), 3),
        "kernel_unique_names": len(stats),
        "int8_gemv_launches": count_contains("gemv_int8_block_kernel"),
        "int8_quant_launches": count_contains("quantize_act_h128_kernel"),
        "bf16_gemv_launches": count_contains("gemv_bf16_kernel"),
        "top_kernels": rows[:40],
    }
    out_summary = Path(args.out_summary)
    out_timeline = Path(args.out_timeline)
    out_summary.parent.mkdir(parents=True, exist_ok=True)
    out_timeline.parent.mkdir(parents=True, exist_ok=True)
    out_summary.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    with out_timeline.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["index", "relative_start_ms", "duration_us", "stream", "kernel"])
        for idx, k in enumerate(kernels[: args.max_timeline_rows]):
            w.writerow([idx, round((k["ts"] - t0) / 1000.0, 6), round(k["dur_us"], 3),
                        k["stream"], k["name"]])
    print(json.dumps({k: summary[k] for k in (
        "kernel_event_count", "kernel_total_us", "int8_gemv_launches",
        "int8_quant_launches", "bf16_gemv_launches")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
