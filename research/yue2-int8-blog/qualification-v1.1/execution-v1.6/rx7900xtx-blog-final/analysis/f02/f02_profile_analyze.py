#!/usr/bin/env python3
"""Analyze the F02 DeepSelect torch.profiler chrome trace (graph replay kernels)."""
from __future__ import annotations
import argparse
import json
from pathlib import Path

F02 = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--trace', default=str(F02 / 'state' / 'instrumented' / 'profile_f02_trace_01.json'))
    ap.add_argument('--ar-replays', type=int, default=None)
    ap.add_argument('--out', default=str(F02 / 'raw' / 'topk_trace_analysis.json'))
    a = ap.parse_args()
    p = Path(a.trace)
    if not p.is_file():
        print('missing trace', p)
        return 1
    d = json.loads(p.read_text())
    ev = d.get('traceEvents', []) if isinstance(d, dict) else d
    cats = {}
    for e in ev:
        c = str(e.get('cat'))
        cats[c] = cats.get(c, 0) + 1
    kern = [e for e in ev if e.get('ph') == 'X' and ('kernel' in str(e.get('cat', '')).lower())]
    topk = [e for e in kern if 'topk' in str(e.get('name', '')).lower()]
    names = {}
    for e in topk:
        nm = str(e.get('name'))
        names[nm] = names.get(nm, 0) + 1
    allnames = {}
    for e in kern:
        nm = str(e.get('name'))
        allnames[nm] = allnames.get(nm, 0) + 1
    top = sorted(allnames.items(), key=lambda kv: -kv[1])[:25]
    out = {
        'trace': str(p), 'trace_bytes': p.stat().st_size,
        'trace_events_total': len(ev), 'cats': cats,
        'kernel_events_total': len(kern),
        'topk_kernel_events': len(topk),
        'topk_kernel_names': names,
        'ar_replays_expected': a.ar_replays,
        'topk_kernel_per_replay': (round(len(topk) / a.ar_replays, 4) if a.ar_replays else None),
        'top_kernels': top,
        'topk_event_sample': [{k: e.get(k) for k in ('name', 'ts', 'dur')} for e in topk[:5]],
        'gpu_kernel_events_recorded': len(kern) > 0,
        'note': ('torch.profiler CPU+CUDA trace recorded CPU ops only on this ROCm build (cats: %s); '
                 'no HIP/CUPTI kernel events were captured, so kernel-level topk counting is NOT '
                 'established by this trace. DeepSelect evidence relies on the topk_call audit hook '
                 'in the real sampler path and capture-body accounting.' % sorted(cats)),
    }
    Path(a.out).write_text(json.dumps(out, indent=1) + '\n')
    print(json.dumps({k: out[k] for k in ('trace_bytes', 'trace_events_total', 'cats',
                                          'kernel_events_total', 'topk_kernel_events',
                                          'topk_kernel_names', 'ar_replays_expected',
                                          'topk_kernel_per_replay')}, indent=1)[:3000])
    print('top kernels:', json.dumps(top[:12])[:2000])
    return 0


if __name__ == '__main__':
    raise SystemExit(main())