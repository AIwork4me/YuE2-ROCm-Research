#!/usr/bin/env python3
"""F01: full per-call and per-element detail for R_oracle vs R_exact (torch as implemented)."""
from __future__ import annotations
import json, math, sys, hashlib
from pathlib import Path
import numpy as np
import torch

F = Path('/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final')
E = Path('/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.5/rx7900xtx-final-qualification')
OUT = F / 'analysis' / 'f01_ref_v16' / 'results'
sys.path.insert(0, str(F / 'analysis' / 'f01_ref_v16'))
import r_oracle as ro

TOL = json.loads(Path('/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.4/rx7900xtx-wsl2-int8-only/environment/kernel_tolerance.json').read_text())['thresholds']


def hadamard_bf16_torch():
    h = torch.ones((1, 1), dtype=torch.float32)
    while h.shape[0] < 128:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return (h / math.sqrt(128)).to(torch.bfloat16)


def main():
    cap = np.load(E / 'analysis' / 'f04' / 'captured_x_u16.npy')
    rows = [json.loads(l) for l in open(E / 'analysis' / 'f04' / 'per_activation2.jsonl')]
    Ks = np.array([r['K'] for r in rows], dtype=np.int64)
    nb = int(Ks.sum()) // 128
    xb = cap.reshape(-1, 128)
    o = ro.oracle_quantize_blocks(xb)
    oc, osc, oam, orot, oq = o['codes'], o['scale'], o['amax'], o['rot_u16'], o['quot_f32']
    n, p = o['n'], o['p']

    h = hadamard_bf16_torch()
    x = torch.from_numpy(cap.copy()).view(torch.bfloat16).reshape(-1, 128)
    rot64 = x.to(torch.float64) @ h.to(torch.float64)
    rot_ex = rot64.to(torch.bfloat16).view(torch.int16).numpy().view(np.uint16).reshape(-1, 128)
    rb = torch.from_numpy(rot_ex.view(np.int16)).view(torch.bfloat16).float().reshape(-1, 128)
    amax_ex = rb.abs().amax(dim=1)
    sc_ex = (amax_ex.clamp_min(1e-8).to(torch.float64) / 127.0).float().numpy()
    q_ex = torch.round(rb / torch.from_numpy(sc_ex).repeat_interleave(128).reshape(-1, 128)).clamp(-127, 127).to(torch.int8).numpy()

    # per-call rows
    offs = np.concatenate([[0], np.cumsum(Ks)])
    block_offs = np.concatenate([[0], np.cumsum(Ks // 128)])
    percall = []
    worst = None
    for i, r in enumerate(rows):
        a, b = int(block_offs[i]), int(block_offs[i + 1])
        qa = oc[a:b]; qe = q_ex[a:b]; sa = osc[a:b]; se = sc_ex[a:b]
        mm = int((qa != qe).sum())
        md = int(np.abs(qa.astype(np.int16) - qe.astype(np.int16)).max()) if qa.size else 0
        sr = float((np.abs(sa - se) / np.maximum(sa, np.float32(1e-30))).max())
        dqa = qa.astype(np.float32) * np.repeat(sa, 128).reshape(-1, 128)
        dqe = qe.astype(np.float32) * np.repeat(se, 128).reshape(-1, 128)
        dl2 = float(np.linalg.norm((dqa - dqe).astype(np.float64)) / max(np.linalg.norm(dqa.astype(np.float64)), 1e-30))
        rec = {'seq': i, 'key': r['key'], 'layer': r['layer'], 'alias': r['alias'], 'phase': r['phase'],
               'K': int(r['K']), 'codes': int(qa.size), 'code_mismatch': mm, 'code_max_abs_diff': md,
               'scale_max_rel_diff': sr, 'dequant_relative_l2': dl2}
        percall.append(rec)
        if mm and (worst is None or dl2 > worst['dequant_relative_l2']):
            worst = rec
    with open(OUT / 'oracle_vs_exact_2310_percall.jsonl', 'w') as fh:
        for rec in percall: fh.write(json.dumps(rec) + '\n')

    # 25 element details
    diffs = np.argwhere(oc != q_ex)
    details = []
    for bi, j in diffs:
        bi = int(bi); j = int(j)
        ci = int(np.searchsorted(block_offs[1:], bi, side='right'))
        r = rows[ci]
        ex_frac = None
        # exact value from oracle integers
        val = float(np.ldexp(np.float64(int(n[bi, j])), -int(p[bi]))) if abs(int(n[bi, j])) < (1 << 53) else None
        details.append({
            'seq': ci, 'key': r['key'], 'layer': r['layer'], 'alias': r['alias'], 'phase': r['phase'],
            'K': int(r['K']), 'flat_index': int(j), 'block': bi, 'block_in_call': int(bi - block_offs[ci]),
            'oracle_code': int(oc[bi, j]), 'exact_code': int(q_ex[bi, j]),
            'oracle_rot_u16': int(orot[bi, j]), 'exact_rot_u16': int(rot_ex[bi, j]),
            'oracle_rot_f32': float(ro.bf16_u16_to_f32(np.uint16(orot[bi, j]))),
            'exact_rot_f32': float(ro.bf16_u16_to_f32(np.uint16(rot_ex[bi, j]))),
            'fp64_value': float(rot64[bi, j]), 'exact_rot_f64_from_integer': val,
            'oracle_scale': float(osc[bi]), 'exact_scale': float(sc_ex[bi]),
            'scale_equal': bool(osc[bi] == sc_ex[bi]),
            'oracle_quot_f32': float(oq[bi, j]),
            'exact_quot_f32': float(np.float32(float(ro.bf16_u16_to_f32(np.uint16(rot_ex[bi, j]))) / float(sc_ex[bi]))),
        })
    json.dump(details, open(OUT / 'oracle_vs_exact_25_details.json', 'w'), indent=2)

    # per affected block summary
    bset = sorted(set(int(a) for a, _ in diffs))
    bsum = []
    for bi in bset:
        ci = int(np.searchsorted(block_offs[1:], bi, side='right'))
        r = rows[ci]
        js = [int(j) for a, j in diffs if int(a) == bi]
        bsum.append({'block': bi, 'seq': ci, 'key': r['key'], 'layer': r['layer'], 'alias': r['alias'],
                     'phase': r['phase'], 'K': int(r['K']), 'block_in_call': int(bi - block_offs[ci]),
                     'cols': js, 'code_mismatch': len(js),
                     'rot_u16_diff_cols': [int(j) for j in np.flatnonzero(orot[bi] != rot_ex[bi])],
                     'scale_equal': bool(osc[bi] == sc_ex[bi]),
                     'oracle_scale': float(osc[bi]), 'exact_scale': float(sc_ex[bi]),
                     'oracle_amax': float(oam[bi]), 'exact_amax': float(amax_ex[bi])})
    json.dump(bsum, open(OUT / 'oracle_vs_exact_10blocks.json', 'w'), indent=2)

    # aggregate thresholds (reference = R_oracle; candidate = R_exact as implemented)
    total = len(percall)
    tc = sum(r['codes'] for r in percall)
    tm = sum(r['code_mismatch'] for r in percall)
    agg = {
        'schema': 'yue2-v16-f01-oracle-vs-exact-2310-full/1',
        'note': 'reference=R_oracle true-single-RNE; candidate=R_exact v1.5 as implemented (torch fp64->bf16 via float32)',
        'calls': total, 'codes': tc, 'code_mismatch': tm,
        'code_agreement': 1.0 - tm / tc,
        'code_max_abs_diff': int(max(r['code_max_abs_diff'] for r in percall)),
        'scale_max_rel_diff': float(max(r['scale_max_rel_diff'] for r in percall)),
        'dequant_relative_l2_max': float(max(r['dequant_relative_l2'] for r in percall)),
        'affected_calls': [r['seq'] for r in percall if r['code_mismatch']],
        'affected_blocks': bset,
        'worst_call': worst,
        'diff_elements': len(details),
        'rot_u16_diff_elements': int((orot != rot_ex).sum()),
        'scale_diff_blocks': int((osc != sc_ex).sum()),
    }
    t = TOL
    agg['threshold_check'] = {
        'scale_relative_diff_ok': agg['scale_max_rel_diff'] <= t['scale_relative_diff_max'],
        'quant_code_exact_agreement_ok': agg['code_agreement'] >= t['quant_code_exact_agreement_min'],
        'quant_code_max_abs_diff_ok': agg['code_max_abs_diff'] <= t['quant_code_max_abs_diff'],
        'dequant_relative_l2_ok': agg['dequant_relative_l2_max'] <= t['dequant_relative_l2_max'],
        'gemv_bf16_output_exact_agreement_ok': 'UNMEASURED (needs kernel outputs)',
        'gemv_relative_l2_ok': 'UNMEASURED (needs kernel outputs)',
    }
    json.dump(agg, open(OUT / 'oracle_vs_exact_2310_full_summary.json', 'w'), indent=2)
    print(json.dumps(agg, indent=1)[:5000])


if __name__ == '__main__':
    main()
