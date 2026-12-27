#!/usr/bin/env python3
"""Compare directly captured B0/B1 activation-quant outputs against R_oracle (2310 calls)."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np

F = Path('/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final')
E = Path('/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.5/rx7900xtx-final-qualification')
OUT = F / 'analysis' / 'f01_ref_v16' / 'results'
sys.path.insert(0, str(F / 'analysis' / 'f01_ref_v16'))
from r_oracle import oracle_quantize_blocks
from checks import compare_quant_pair, evaluate_thresholds, load_thresholds


def main():
    z = np.load(OUT / 'b0_b1_quant_2310.npz')
    cap = np.load(E / 'analysis' / 'f04' / 'captured_x_u16.npy')
    rows = [json.loads(l) for l in open(E / 'analysis' / 'f04' / 'per_activation2.jsonl')]
    Ks = np.array([r['K'] for r in rows], dtype=np.int64)
    bc = Ks // 128
    tol, _ = load_thresholds()
    o = oracle_quantize_blocks(cap.reshape(-1, 128))
    oc = o['codes'].reshape(-1); osc = o['scale']
    pairs = {}
    for tag, qcol, scol in (('B0', 'codes_b0', 'scale_b0'), ('B1', 'codes_b1', 'scale_b1')):
        q = z[qcol].reshape(-1); s = z[scol].reshape(-1)
        m = compare_quant_pair(oc, osc, q, s, bc)
        m['thresholds'] = evaluate_thresholds(m, tol)
        pairs[f'R_oracle vs {tag}'] = m
    m = compare_quant_pair(z['codes_b0'].reshape(-1), z['scale_b0'].reshape(-1),
                           z['codes_b1'].reshape(-1), z['scale_b1'].reshape(-1), bc)
    m['thresholds'] = evaluate_thresholds(m, tol)
    pairs['B0 vs B1'] = m
    # consistency of our captured B0 with the recorded block-level kernel scale sf
    bl = np.load(E / 'analysis' / 'f04' / 'block_level.npz')
    consistency = {'b0_scale_equals_recorded_sf': bool(np.array_equal(z['scale_b0'], bl['sf'])),
                   'b0_scale_vs_sf_ne': int((z['scale_b0'] != bl['sf']).sum())}
    # mismatch details oracle vs B1
    mm = np.flatnonzero(oc != z['codes_b1'].reshape(-1))
    offs = np.concatenate([[0], np.cumsum(Ks)])
    det = []
    for i in mm[:100]:
        i = int(i); ci = int(np.searchsorted(offs[1:], i, side='right'))
        r = rows[ci]
        det.append({'seq': ci, 'key': r['key'], 'layer': r['layer'], 'alias': r['alias'], 'phase': r['phase'],
                    'flat_index': i, 'block': i // 128, 'oracle_code': int(oc[i]), 'b1_code': int(z['codes_b1'][i]),
                    'oracle_scale': float(osc[i // 128]), 'b1_scale': float(z['scale_b1'][i // 128])})
    out = {'schema': 'yue2-v16-f01-oracle-vs-b0-b1/1', 'calls': len(rows), 'codes': int(oc.size),
           'pairs': pairs, 'consistency': consistency, 'oracle_vs_b1_mismatch_details': det}
    json.dump(out, open(OUT / 'oracle_vs_b0_b1.json', 'w'), indent=2)
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != 'thresholds'} for k, v in pairs.items()}, indent=1))
    print('consistency', consistency)
    print('oracle_vs_b1 mismatch details n=', len(det))


if __name__ == '__main__':
    main()
