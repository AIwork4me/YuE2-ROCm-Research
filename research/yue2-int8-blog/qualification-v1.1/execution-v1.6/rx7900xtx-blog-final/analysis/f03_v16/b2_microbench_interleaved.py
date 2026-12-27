#!/usr/bin/env python3
"""F03 B2: randomized interleaved CUDA-event microbenchmark B0 vs B1 vs B2 quant kernel.

Same measurement as B2_MICROBENCH but each round launches the three kernels in a
fresh random order (and alternates) to cancel clock/order bias, for K=2048/6144.
"""
from __future__ import annotations
import hashlib, importlib.util, json, random, time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import torch

ROOT = Path('/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final/analysis/f03_v16')
F = ROOT.parents[1]
F01 = F / 'analysis' / 'f01_v16'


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
    mods = {'B0': b0, 'B1': b1, 'B2': b2}
    names = list(mods)
    rng = random.Random(20261227)

    u = np.load(F / 'analysis/f04/captured_x_u16.npy').astype(np.uint16).reshape(-1)
    rows = [json.loads(l) for l in (F / 'analysis/f04/per_activation2.jsonl').open()]
    out = {'schema': 'yue2-v16-f03-b2-quant-microbench-interleaved/1',
           'created_utc': datetime.now(timezone.utc).isoformat(),
           'torch': torch.__version__, 'device': torch.cuda.get_device_name(0),
           'arch': torch.cuda.get_device_properties(0).gcnArchName,
           'method': 'randomized interleaved order per round; CUDA events around fixed batches; median over rounds',
           'rounds': 45, 'batch': 100, 'per_k': {}}
    for kt in (2048, 6144):
        r = next(x for x in rows if int(x['K']) == kt)
        off = int(r['offset'])
        x = torch.from_numpy(u[off:off + kt].view(np.int16)).view(torch.bfloat16).reshape(1, kt).cuda()
        q = torch.empty((1, kt), dtype=torch.int8, device='cuda')
        s = torch.empty((kt // 128,), dtype=torch.float32, device='cuda')
        for name in names:
            for _ in range(200):
                mods[name].quantize_act_h128(x, q, s, hc)
        torch.cuda.synchronize()
        samples = {n: [] for n in names}
        for rd in range(out['rounds']):
            order = names[:]
            rng.shuffle(order)
            for name in order:
                e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
                e0.record()
                for _ in range(out['batch']):
                    mods[name].quantize_act_h128(x, q, s, hc)
                e1.record(); torch.cuda.synchronize()
                samples[name].append(e0.elapsed_time(e1) * 1000.0 / out['batch'])
        rec = {}
        for n in names:
            a = np.asarray(samples[n]); rec[n] = {
                'median_us': float(np.median(a)), 'mean_us': float(a.mean()),
                'p10_us': pct(a, 10), 'p90_us': pct(a, 90),
                'min_us': float(a.min()), 'max_us': float(a.max()), 'samples_us': [round(v, 4) for v in a]}
        med = {n: rec[n]['median_us'] for n in names}
        rec['ratios_vs_B1'] = {n: med[n] / med['B1'] for n in names}
        rec['ratios_vs_B0'] = {n: med[n] / med['B0'] for n in names}
        rec['input'] = {'row_seq': int(r['seq']), 'key': r['key'], 'phase': r['phase'], 'offset': off}
        out['per_k'][str(kt)] = rec
        print('K', kt, {n: round(med[n], 3) for n in names}, 'vs B1', {n: round(rec['ratios_vs_B1'][n], 3) for n in names}, flush=True)
    out['elapsed_s'] = round(time.time() - t0, 2)
    (ROOT / 'B2_MICROBENCH_INTERLEAVED.json').write_text(json.dumps(out, indent=2) + '\n')
    print(json.dumps({k: {n: {kk: vv for kk, vv in rec[n].items() if kk != 'samples_us'} for n in ('B0', 'B1', 'B2')} | {'ratios_vs_B1': rec['ratios_vs_B1']} for k, rec in out['per_k'].items()}, indent=2))


if __name__ == '__main__':
    main()
