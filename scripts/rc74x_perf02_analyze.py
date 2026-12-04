#!/usr/bin/env python3
"""RC7.4-X PERF-01/02 — rocprofv3 trace analyzer.

Consumes the rocprofv3 JSON results from the profiled B3 server session,
resolves kernel symbols, identifies the request (decode) window, and emits:
  * TOP kernel ranking by total GPU time (name, count, mean, p50, max)
  * dispatch-gap statistics and GPU busy fraction inside the request window
  * memory-copy stats
  * AR roofline inputs (per-token weight bytes from the real model config)
"""
from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

TRACE_DIR = Path(sys.argv[1] if len(sys.argv) > 1 else '/data/yue2/overnight/rc74-x/perf01_trace/trace_out')
TIMELINE = TRACE_DIR.parent / 'timeline.json'


def load_results():
    files = sorted(TRACE_DIR.rglob('*_results.json'))
    if not files:
        sys.exit(f'no results json under {TRACE_DIR}')
    path = files[-1]
    print(f'[analyze] loading {path} ({path.stat().st_size/1e6:.0f} MB)', flush=True)
    data = json.loads(path.read_text())
    return path, data['rocprofiler-sdk-tool'][0]


def kernel_name_map(tool):
    """kernel_id -> demangled kernel name (kernel_symbols carries names)."""
    import subprocess
    kmap = {}
    raw = []
    for ks in tool.get('kernel_symbols', []):
        kid = ks.get('kernel_id')
        name = ks.get('kernel_name') or f'kernel_{kid}'
        kmap[kid] = name
        raw.append(name)
    # demangle in one batch via c++filt
    try:
        p = subprocess.run(['c++filt'], input='\n'.join(raw), capture_output=True, text=True, timeout=120)
        dem = p.stdout.splitlines()
        if len(dem) == len(raw):
            kmap = {k: v for k, v in zip(kmap.keys(), dem)}
    except Exception:
        pass
    return kmap


def main():
    path, tool = load_results()
    kmap = kernel_name_map(tool)
    br = tool.get('buffer_records', {})
    disp = br.get('kernel_dispatch', [])
    copies = br.get('memory_copy', [])
    meta = tool.get('metadata', {})
    print(f'[analyze] kernel dispatches: {len(disp)}, memory copies: {len(copies)}', flush=True)
    print(f'[analyze] kernel symbols resolved: {len(kmap)}', flush=True)

    # timeline mapping: trace clock [init_time, fini_time] <-> wall
    # [server_launch, server_exit]; server_exit anchored at the last dispatch.
    tl = json.loads(TIMELINE.read_text())
    init_time = int(meta.get('init_time', 0))
    fini_time = int(meta.get('fini_time', 0))
    last_disp = max((r.get('end_timestamp', 0) for r in disp), default=fini_time)
    server_exit_wall = tl['server_launch'] + (fini_time - init_time) / 1e9  # trace span is the server life
    total_wall = server_exit_wall - tl['server_launch']
    def wall_to_trace(t):
        frac = (t - tl['server_launch']) / total_wall
        return init_time + int((fini_time - init_time) * frac)
    req_lo = wall_to_trace(tl['request_start'])
    req_hi = wall_to_trace(tl['request_end'])
    print(f'[analyze] request window estimate: [{req_lo}, {req_hi}] '
          f'({(req_hi-req_lo)/1e9:.0f}s of {(fini_time-init_time)/1e9:.0f}s trace span)', flush=True)

    req_disp = [r for r in disp if req_lo <= r.get('start_timestamp', 0) <= req_hi]
    print(f'[analyze] dispatches inside request window: {len(req_disp)}', flush=True)

    agg = defaultdict(lambda: [0, 0.0, 0.0, []])  # name -> [count, total, max, durs]
    for r in req_disp:
        di = r.get('dispatch_info', {})
        kid = di.get('kernel_id')
        name = kmap.get(kid, f'kernel_{kid}')
        d = (r.get('end_timestamp', 0) - r.get('start_timestamp', 0)) / 1e3  # µs
        a = agg[name]
        a[0] += 1
        a[1] += d
        a[2] = max(a[2], d)
        if len(a[3]) < 200000:
            a[3].append(d)

    ranking = sorted(agg.items(), key=lambda kv: -kv[1][1])
    total_gpu_us = sum(v[1] for v in agg.values())
    window_us = (req_hi - req_lo) / 1e3
    print(f'[analyze] total in-window GPU kernel time: {total_gpu_us/1e6:.1f}s '
          f'of {window_us/1e6:.1f}s window ({100*total_gpu_us/window_us:.1f}% busy)', flush=True)

    # dispatch gaps: sort by start; gap = start[i+1] - max(end[...]) (single queue)
    req_disp.sort(key=lambda r: r.get('start_timestamp', 0))
    busy = 0.0
    gaps = []
    cursor = None
    for r in req_disp:
        s, e = r.get('start_timestamp', 0), r.get('end_timestamp', 0)
        if cursor is not None and s > cursor:
            gaps.append((s - cursor) / 1e3)
        cursor = max(cursor or 0, e)
    if gaps:
        gaps.sort()
        print(f'[analyze] inter-kernel gaps (µs): mean {sum(gaps)/len(gaps):.0f}, '
              f'p50 {gaps[len(gaps)//2]:.0f}, p95 {gaps[int(len(gaps)*0.95)]:.0f}, '
              f'total {sum(gaps)/1e6:.1f}s over {len(gaps)} gaps', flush=True)

    # per-token stats
    abc_tokens, sem_tokens = 1499, 4861  # from the traced request's plan.json
    steps = abc_tokens + sem_tokens

    rows = []
    for name, (count, total, mx, durs) in ranking[:40]:
        durs.sort()
        rows.append({
            'kernel': name, 'count': count,
            'total_gpu_ms': round(total / 1e3, 1),
            'share_pct': round(100 * total / total_gpu_us, 2),
            'per_token_us': round(total / steps, 1),
            'mean_us': round(total / count, 1),
            'p50_us': round(durs[len(durs) // 2], 1),
            'max_us': round(mx, 1),
        })
    print('\n=== TOP-20 kernels by GPU time (in-window) ===')
    for r in rows[:20]:
        print(f"{r['total_gpu_ms']:>10.1f}ms {r['share_pct']:>5.1f}% n={r['count']:<8d} "
              f"mean={r['mean_us']:>7.1f}µs p50={r['p50_us']:>7.1f}µs "
              f"per-token={r['per_token_us']:>7.1f}µs  {r['kernel'][:80]}")

    out = {
        'schema': 'rc74x-perf02-kernel-ranking/1',
        'trace_file': str(path),
        'trace_bytes': path.stat().st_size,
        'dispatches_total': len(disp),
        'dispatches_in_window': len(req_disp),
        'window_trace_ns': [req_lo, req_hi],
        'total_gpu_seconds_in_window': total_gpu_us / 1e6,
        'window_seconds': window_us / 1e6,
        'gpu_busy_fraction': total_gpu_us / window_us if window_us else None,
        'gap_stats_us': {'mean': sum(gaps) / len(gaps) if gaps else None,
                         'p50': gaps[len(gaps) // 2] if gaps else None,
                         'p95': gaps[int(len(gaps) * 0.95)] if gaps else None,
                         'total_seconds': sum(gaps) / 1e6 if gaps else 0},
        'steps': steps, 'abc_tokens': abc_tokens, 'semantic_tokens': sem_tokens,
        'top_kernels': rows,
    }
    (TRACE_DIR / 'KERNEL_RANKING.json').write_text(
        json.dumps(out, indent=1))
    print('\n[analyze] wrote KERNEL_RANKING.json', flush=True)


if __name__ == '__main__':
    main()
