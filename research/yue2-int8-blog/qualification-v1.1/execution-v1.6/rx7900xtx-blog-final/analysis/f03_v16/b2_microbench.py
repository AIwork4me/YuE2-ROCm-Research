#!/usr/bin/env python3
"""F03 B2: CUDA-event microbenchmark of quantize_act_h128: B0 vs B1 clean vs B2 clean.

Representative captured activations for K=2048 (16 blocks) and K=6144 (48 blocks).
Reports per-launch CUDA-event latency across repeated back-to-back launch batches.
"""
from __future__ import annotations
import hashlib, importlib.util, json, time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import torch

ROOT = Path('/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final/analysis/f03_v16')
F = ROOT.parents[1]
F01 = F / 'analysis' / 'f01_v16'


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def load_so(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def pct(xs, p):
    return float(np.percentile(np.asarray(xs, dtype=np.float64), p))


def main():
    t0 = time.time()
    man = json.loads((ROOT / 'B2_BUILD_MANIFEST.json').read_text())
    builds = {b['kind']: b for b in man['builds']}
    b2 = load_so(builds['clean']['name'], builds['clean']['shared_library'])
    b1man = json.loads((F01 / 'B1_BUILD_MANIFEST.json').read_text())
    b1b = {b['kind']: b for b in b1man['builds']}
    b1 = load_so(b1b['clean']['name'], b1b['clean']['shared_library'])
    from sglang.srt.models.yue2 import int8_h128 as m
    b0 = m._module()
    hc = m._H128_COEFF

    u = np.load(F / 'analysis/f04/captured_x_u16.npy').astype(np.uint16).reshape(-1)
    rows = [json.loads(l) for l in (F / 'analysis/f04/per_activation2.jsonl').open()]
    reps = 20
    batch = 100
    warm = 100
    result = {'schema': 'yue2-v16-f03-b2-quant-microbench/1',
              'created_utc': datetime.now(timezone.utc).isoformat(),
              'torch': torch.__version__, 'device': torch.cuda.get_device_name(0),
              'arch': torch.cuda.get_device_properties(0).gcnArchName,
              'method': {'warmup_launches': warm, 'batches': reps, 'launches_per_batch': batch,
                         'measure': 'torch.cuda.Event elapsed_time / batch (us per launch); median over batches',
                         'stream': 'current CUDA stream; default stream, sequential launches'},
              'modules': {'B0': str(Path(b0.__file__).resolve()),
                          'B1': b1b['clean']['shared_library'], 'B2': builds['clean']['shared_library']},
              'per_k': {}}
    for kt in (2048, 6144):
        r = next(x for x in rows if int(x['K']) == kt)
        off = int(r['offset'])
        x = torch.from_numpy(u[off:off + kt].view(np.int16)).view(torch.bfloat16).reshape(1, kt).cuda()
        q = torch.empty((1, kt), dtype=torch.int8, device='cuda')
        s = torch.empty((kt // 128,), dtype=torch.float32, device='cuda')
        outs = {}
        for name, mod in [('B0', b0), ('B1', b1), ('B2', b2)]:
            outs[name] = None
            for _ in range(warm):
                mod.quantize_act_h128(x, q, s, hc)
            torch.cuda.synchronize()
            qa = q.cpu().numpy().copy(); sa = s.cpu().numpy().copy()
            outs[name] = (qa, sa)
            times = []
            for _ in range(reps):
                e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
                e0.record()
                for _ in range(batch):
                    mod.quantize_act_h128(x, q, s, hc)
                e1.record(); torch.cuda.synchronize()
                times.append(e0.elapsed_time(e1) * 1000.0 / batch)  # us
            # full host wall per call (sync after every call) for a small sample
            walls = []
            for _ in range(30):
                torch.cuda.synchronize(); ts = time.perf_counter()
                mod.quantize_act_h128(x, q, s, hc); torch.cuda.synchronize()
                walls.append((time.perf_counter() - ts) * 1e6)
            result['per_k'].setdefault(str(kt), {})[name] = {
                'cuda_event_us_per_launch_median': float(np.median(times)),
                'cuda_event_us_mean': float(np.mean(times)),
                'cuda_event_us_p10': pct(times, 10), 'cuda_event_us_p90': pct(times, 90),
                'cuda_event_us_min': float(min(times)), 'cuda_event_us_max': float(max(times)),
                'host_wall_us_per_call_median': float(np.median(walls)),
                'batches_us': [round(t, 4) for t in times],
            }
        # cross-output consistency
        eq = {}
        for a, b in [('B1', 'B2'), ('B0', 'B1'), ('B0', 'B2')]:
            eq[f'{a}_vs_{b}'] = {'code_mismatch': int((outs[a][0] != outs[b][0]).sum()),
                                 'scale_max_abs_diff': float(np.abs(outs[a][1] - outs[b][1]).max())}
        result['per_k'][str(kt)]['_input'] = {'row_seq': int(r.get('seq', -1)),
                                               'key': r.get('key'), 'phase': r.get('phase'),
                                               'offset': off}
        result['per_k'][str(kt)]['_output_consistency'] = eq
        print('K', kt, 'done', round(time.time() - t0, 1), flush=True)
        for name in ('B0', 'B1', 'B2'):
            v = result['per_k'][str(kt)][name]
            print(name, 'event_us_median', v['cuda_event_us_per_launch_median'],
                  'host_us_median', v['host_wall_us_per_call_median'], flush=True)

    result['elapsed_s'] = round(time.time() - t0, 2)
    (ROOT / 'B2_MICROBENCH.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: {kk: {k2: v2 for k2, v2 in vv.items() if k2 != 'batches_us'}
                           for kk, vv in v.items()} for k, v in result['per_k'].items()}, indent=2)[:8000])


if __name__ == '__main__':
    main()