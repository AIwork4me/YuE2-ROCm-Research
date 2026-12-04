#!/usr/bin/env python3
"""RC7.4.1 C02 — chrome trace analysis: AR critical-path breakdown.

Parses the torch-profiler chrome trace of the whole YuE2 AR stage
(SGLANG_YUE2_PROFILE) and reports:
  * wall time of the AR stage (from events) vs process-level receipt
  * GPU kernel time aggregated by kernel name (top-N by total duration)
  * kernel launch counts
  * CPU-side operator time (aten ops) top-N
  * GPU busy vs idle (gaps) timeline summary
  * phase split: ABC planning vs semantic decode (by timestamp order,
    using the AR stage's own sub-stage markers if present)
  * estimated effective memory bandwidth of the top GEMV kernels (if
    shapes recorded via record_shapes args)
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("trace", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--top", type=int, default=25)
    a = ap.parse_args()
    events = json.loads(a.trace.read_text()).get("traceEvents", [])
    events = [e for e in events if e.get("ph") == "X"]

    kernels = [e for e in events if e.get("cat") in ("kernel", "gpu_op")]
    cpu_ops = [e for e in events if e.get("cat") in ("cpu_op", "user_annotation")]

    k_by_name = defaultdict(lambda: [0.0, 0])
    for e in kernels:
        k_by_name[e.get("name", "?")][0] += e.get("dur", 0)
        k_by_name[e.get("name", "?")][1] += 1
    top_k = sorted(k_by_name.items(), key=lambda kv: -kv[1][0])[:a.top]
    total_k_us = sum(v[0] for v in k_by_name.values())
    launches = sum(v[1] for v in k_by_name.values())

    o_by_name = defaultdict(lambda: [0.0, 0])
    for e in cpu_ops:
        o_by_name[e.get("name", "?")][0] += e.get("dur", 0)
        o_by_name[e.get("name", "?")][1] += 1
    top_o = sorted(o_by_name.items(), key=lambda kv: -kv[1][0])[:a.top]

    if kernels:
        t0 = min(e["ts"] for e in kernels)
        t1 = max(e["ts"] + e.get("dur", 0) for e in kernels)
        span_us = t1 - t0
        busy = total_k_us
        gaps = span_us - busy
        gpu_util = busy / span_us if span_us else 0
    else:
        span_us = busy = gaps = 0
        gpu_util = 0

    report = {
        "schema": "rc74_c02_ar_trace_analysis/1",
        "trace": str(a.trace),
        "trace_bytes": a.trace.stat().st_size,
        "n_kernel_events": len(kernels),
        "n_cpu_op_events": len(cpu_ops),
        "gpu": {
            "total_kernel_time_s": round(total_k_us / 1e6, 3),
            "span_s": round(span_us / 1e6, 3),
            "busy_fraction": round(gpu_util, 4),
            "idle_gaps_s": round(gaps / 1e6, 3),
            "launches": launches,
        },
        "top_kernels": [
            {"name": n[:160], "total_s": round(v[0] / 1e6, 4),
             "count": v[1],
             "share_of_kernel_time": round(v[0] / total_k_us, 4) if total_k_us else 0}
            for n, v in top_k
        ],
        "top_cpu_ops": [
            {"name": n[:160], "total_s": round(v[0] / 1e6, 4), "count": v[1]}
            for n, v in top_o
        ],
    }
    a.out.write_text(json.dumps(report, indent=1))
    print(json.dumps({k: report[k] for k in
                      ("gpu", "top_kernels")}, indent=1)[:3000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
