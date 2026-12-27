#!/usr/bin/env python3
"""F02: compare step-728 late capture (graph prefix + eager tail) R vs B0 and verify == primary."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np

F = Path('/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final')
D = F / 'analysis' / 'f02_v16' / 'diag_step27'
PRIM = {'R': F / 'analysis/f04/forced_replay/R/logits.npy', 'B0': F / 'analysis/f04/forced_replay/B/logits.npy'}

def main():
    mR = json.loads((D / 'out728_R' / 'meta.json').read_text()); mB = json.loads((D / 'out728_B0' / 'meta.json').read_text())
    idxs = mR['logit_indices_captured']  # [726..730]
    nlast = max(idxs) + 1
    out = {'schema': 'yue2-v16-f02-diag-728-compare/1', 'logit_indices_captured': idxs, 'steps_compared': nlast}
    lg = {a: np.load(D / f'out728_{a}' / 'logits.npy', mmap_mode='r') for a in ('R', 'B0')}
    # 1) diag728 logits == primary for 0..730
    eq = {}
    for a in ('R', 'B0'):
        p = np.asarray(np.load(PRIM[a], mmap_mode='r')[:nlast], dtype=np.float32)
        x = np.asarray(lg[a], dtype=np.float32)
        d = np.abs(x - p)
        eq[a] = {'exact_equal': bool(np.array_equal(x, p)), 'max_abs_diff': float(d.max()),
                 'first_diff_step': next((i for i in range(nlast) if d[i].max() > 0), None)}
        print('728 diag vs primary', a, eq[a])
    out['diag_logits_vs_primary'] = eq

    # 2) top1 at 720..730 from the captured logits
    top = {}; strict_mis = []
    for i in range(720, nlast):
        a = np.asarray(lg['R'][i], dtype=np.float32); b = np.asarray(lg['B0'][i], dtype=np.float32)
        ia = int(np.argmax(a)); ib = int(np.argmax(b))
        pa = np.partition(a, -2)[-2:]; pb = np.partition(b, -2)[-2:]
        top[i] = {'R_top1': ia, 'R_top1_val': float(a[ia]), 'R_margin': float(pa.max()-pa.min()),
                  'B0_top1': ib, 'B0_top1_val': float(b[ib]), 'B0_margin': float(pb.max()-pb.min()),
                  'strict_match': bool(ia == ib), 'top1_val_equal': bool(a[ia] == b[ib]),
                  'max_abs_diff': float(np.abs(a-b).max())}
        if ia != ib: strict_mis.append(i)
    out['top1_720_730'] = top
    out['strict_mismatches_0_730'] = strict_mis
    print('strict mismatches 0..730:', strict_mis)
    for i in range(724, nlast): print(i, top[i])

    # 3) caps comparison over the 5 captured steps
    cr = np.load(D / 'out728_R' / 'caps.npz'); cb = np.load(D / 'out728_B0' / 'caps.npz')
    cap = {}
    for nm in cr.files:
        neq = cr[nm] != cb[nm]
        cap[nm] = {'by_c': [int(neq[c].sum()) for c in range(len(idxs))],
                   'layers_diff_c0': [int(x) for x in np.nonzero(neq[0].any(axis=1))[0]],
                   'layers_diff_c2_728': [int(x) for x in np.nonzero(neq[2].any(axis=1))[0]],
                   'cnt_c2_728': int(neq[2].sum())}
        print('cap', nm, cap[nm]['by_c'], 'c2 layers', len(cap[nm]['layers_diff_c2_728']))
    out['caps_R_vs_B0'] = cap

    # 4) quant compare count per captured step
    qr = np.load(D / 'out728_R' / 'quant.npz'); qb = np.load(D / 'out728_B0' / 'quant.npz')
    q = {'calls': int(len(qr['qstep'])), 'calls_per_c': [int((qr['qstep'] == c).sum()) for c in range(len(idxs))],
         'code_diff_by_c': [], 'scale_diff_by_c': []}
    co = qr['call_offsets']; so = qr['scale_offsets']
    for c in range(len(idxs)):
        sel = np.nonzero(qr['qstep'] == c)[0]
        cd = 0; sd = 0
        for ci in sel:
            cd += int((qr['qq'][co[ci]:co[ci+1]] != qb['qq'][co[ci]:co[ci+1]]).sum())
            sd += int((qr['qs'][so[ci]:so[ci+1]] != qb['qs'][so[ci]:so[ci+1]]).sum())
        q['code_diff_by_c'].append(cd); q['scale_diff_by_c'].append(sd)
    out['quant_R_vs_B0'] = q
    print('quant', q)

    (D / 'diag_compare_728.json').write_text(json.dumps(out, indent=2) + '\n')
    print('wrote diag_compare_728.json')

if __name__ == '__main__':
    main()
