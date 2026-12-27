#!/usr/bin/env python3
"""F01 R_oracle validation on the 2310-call captured activation set (CPU only)."""
from __future__ import annotations
import json, math, time, hashlib
from pathlib import Path
import numpy as np
import torch

F = Path('/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final')
E = Path('/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.5/rx7900xtx-final-qualification')
OUT = F / 'analysis' / 'f01_ref_v16' / 'results'
OUT.mkdir(parents=True, exist_ok=True)

import sys
sys.path.insert(0, str(F / 'analysis' / 'f01_ref_v16'))
from r_oracle import oracle_quantize_calls, oracle_quantize_blocks, bf16_u16_to_f32


def hadamard_bf16_torch():
    h = torch.ones((1, 1), dtype=torch.float32)
    while h.shape[0] < 128:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return (h / math.sqrt(128)).to(torch.bfloat16)


def main():
    t0 = time.time()
    cap = np.load(E / 'analysis' / 'f04' / 'captured_x_u16.npy')
    rows = [json.loads(l) for l in open(E / 'analysis' / 'f04' / 'per_activation2.jsonl')]
    Ks = np.array([r['K'] for r in rows], dtype=np.int64)
    bl = np.load(E / 'analysis' / 'f04' / 'block_level.npz')
    print('loaded', cap.shape, len(rows), 't=%.2f' % (time.time() - t0), flush=True)
    assert int(Ks.sum()) == cap.size

    t1 = time.time()
    r = oracle_quantize_calls(cap, Ks)
    print('oracle done t=%.2f' % (time.time() - t1), flush=True)
    oc = r['codes'].reshape(-1, 128)
    osc = r['scale']
    orot = r['rot_u16'].reshape(-1, 128)
    oamax = r['amax']

    # ---- block-level cross-check against v1.5 recorded intermediates ----
    amax_ex = bl['amax_ex'].astype(np.float32)
    sp = bl['sp'].astype(np.float32)
    print('oracle amax vs block_level amax_ex: ne =', int((oamax != amax_ex).sum()), '/', oamax.size)
    print('oracle scale vs block_level sp  : ne =', int((osc != sp).sum()), '/', osc.size)
    print('amax max abs diff:', float(np.abs(oamax - amax_ex).max()), 'scale max rel diff:',
          float((np.abs(osc - sp) / np.maximum(sp, 1e-30)).max()))

    # ---- R_exact v1.5 implementation emulated on CPU (same torch ops) ----
    t2 = time.time()
    h = hadamard_bf16_torch()
    h64 = h.to(torch.float64)
    u16_t = torch.from_numpy(cap.copy()).view(torch.bfloat16).reshape(-1, 128)
    rot64 = (u16_t.to(torch.float64) @ h64)
    rot_t = rot64.to(torch.bfloat16)
    rot_u16_ex = rot_t.view(torch.int16).numpy().view(np.uint16).reshape(-1, 128)
    print('r_exact rotation done t=%.2f' % (time.time() - t2), flush=True)
    print('R_exact rot_u16 vs oracle rot_u16: ne =', int((rot_u16_ex != orot).sum()), '/', orot.size)
    if int((rot_u16_ex != orot).sum()):
        ii = np.argwhere(rot_u16_ex != orot)[:30]
        for a, b in ii:
            print('  idx', int(a), int(b), 'exact-torch', hex(int(rot_u16_ex[a, b])),
                  'oracle', hex(int(orot[a, b])), 'fp64=', end=' ')
            print(repr(float(rot64[a, b])))

    rb = rot_t.float().reshape(-1, 128)
    amax_ex2 = rb.abs().amax(dim=1).to(torch.float32)
    amax_c = amax_ex2.clamp_min(1e-8)
    scale_ex = (amax_c.to(torch.float64) / 127.0).float()
    print('R_exact amax vs recorded amax_ex ne =', int((amax_ex2.numpy() != amax_ex).sum()))
    print('R_exact scale vs recorded sp ne =', int((scale_ex.numpy() != sp).sum()))
    print('R_exact scale vs oracle scale ne =', int((scale_ex.numpy() != osc).sum()))
    q_ex = torch.round(rb / scale_ex.repeat_interleave(128).reshape(-1, 128))
    q_ex = q_ex.clamp(-127, 127).to(torch.int8).numpy()
    ne = int((q_ex != oc).sum())
    print('R_exact codes vs oracle codes: ne =', ne, '/', oc.size)
    diff_blocks = np.unique(np.nonzero(q_ex != oc)[0]) if ne else []
    print('  blocks:', len(diff_blocks))
    if ne:
        for b in diff_blocks[:20]:
            j = np.nonzero(q_ex[b] != oc[b])[0]
            print('  block', int(b), 'idx', j.tolist(), 'exact', q_ex[b, j].tolist(), 'oracle', oc[b, j].tolist(),
                  'rot eq', bool((rot_u16_ex[b] == orot[b]).all()), 'scale', float(scale_ex[b]), float(osc[b]))

    # dequant rel l2 max per call for the (potential) differences
    if ne:
        d1 = q_ex.astype(np.float32) * np.repeat(scale_ex.numpy(), 128).reshape(-1, 128)
        d2 = oc.astype(np.float32) * np.repeat(osc, 128).reshape(-1, 128)
        for b in diff_blocks[:20]:
            num = np.linalg.norm((d1[b] - d2[b]).astype(np.float64))
            den = np.linalg.norm(d1[b].astype(np.float64))
            print('   block', int(b), 'deq rel l2', num / den)

    out = {
        'schema': 'yue2-v16-f01-oracle-vs-exact-2310/1',
        'n_calls': len(rows), 'n_blocks': int(oc.shape[0]), 'n_codes': int(oc.size),
        'oracle_amax_vs_recorded_amax_ex_ne': int((oamax != amax_ex).sum()),
        'oracle_scale_vs_recorded_sp_ne': int((osc != sp).sum()),
        'r_exact_rot_vs_oracle_rot_ne': int((rot_u16_ex != orot).sum()),
        'r_exact_scale_vs_oracle_scale_ne': int((scale_ex.numpy() != osc).sum()),
        'r_exact_codes_vs_oracle_codes_ne': ne,
        'r_exact_codes_vs_oracle_code_agreement': 1.0 - ne / oc.size,
        'oracle_amax_max_abs_diff': float(np.abs(oamax - amax_ex).max()),
        'oracle_scale_max_rel_diff': float((np.abs(osc - sp) / np.maximum(sp, 1e-30)).max()),
    }
    with open(OUT / 'oracle_vs_exact_2310.json', 'w') as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps(out, indent=1))
    print('total elapsed %.1f s' % (time.time() - t0))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
