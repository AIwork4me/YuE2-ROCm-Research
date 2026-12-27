#!/usr/bin/env python3
"""Minimal self-contained reproducer: R_oracle (true single-RNE) vs R_exact (torch, double-rounds via float32).

Run:  /home/rocm/yue2-int8-blog-1.4/runtime-rocm101/venv/bin/python3 repro_oracle_vs_exact_double_rounding.py
CPU only. No HIP kernel is called.
"""
from __future__ import annotations
import json, math, sys
from pathlib import Path
from fractions import Fraction
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
import r_oracle as ro


def hadamard_bf16():
    h = torch.ones((1, 1), dtype=torch.float32)
    while h.shape[0] < 128:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return (h / math.sqrt(128)).to(torch.bfloat16)


def main():
    h = hadamard_bf16()
    for case_file in ('case_block10676_single_code_flip.json', 'case_block31765_scale_cascade.json'):
        d = json.loads((HERE / case_file).read_text())
        u = np.array(d['x_u16'], dtype=np.uint16).reshape(1, 128)
        o = ro.oracle_quantize_blocks(u)
        x = torch.from_numpy(u.copy()).view(torch.bfloat16)
        rot64 = x.to(torch.float64) @ h.to(torch.float64)
        rot_ex = rot64.to(torch.bfloat16).reshape(-1)
        rb = rot_ex.float().reshape(-1)
        amax_ex = rb.abs().max()
        sc_ex = (amax_ex.to(torch.float64) / 127.0).float()
        q_ex = torch.round(rb / sc_ex).clamp(-127, 127).to(torch.int8).numpy()
        print('===', case_file, 'block', d['block'], '===')
        print('oracle amax %.17g scale %.17g' % (float(o['amax'][0]), float(o['scale'][0])))
        print('exact  amax %.17g scale %.17g' % (float(amax_ex), float(sc_ex)))
        for j in np.flatnonzero(ro.bf16_u16_to_f32(o['rot_u16'][0]) != rb.numpy())[:3]:
            j = int(j)
            exact = Fraction(int(o['n'][0, j]), 1 << int(o['p'][0]))
            mid = (float(ro.bf16_u16_to_f32(np.uint16(o['rot_u16'][0, j]))) +
                   float(ro.bf16_u16_to_f32(np.uint16(rot_ex[j].view(torch.int16).item() & 0xffff)))) / 2
            print(' col', j, 'oracle_rot', hex(int(o['rot_u16'][0, j])), float(ro.bf16_u16_to_f32(np.uint16(o['rot_u16'][0, j]))),
                  '| torch_rot', hex(int(rot_ex[j].view(torch.int16).item()) & 0xffff), float(rb[j]))
            print('   exact rational=', exact, '=', float(exact))
            print('   bf16 midpoint =', mid, '; exact - mid =', float(exact - Fraction(mid)))
            print('   float32(exact) =', repr(float(np.float32(float(exact)))), ' == midpoint?', float(np.float32(float(exact))) == mid)
            print('   => torch f64->bf16 goes via f32: tie is broken to even (the wrong side); true single RNE takes the other side')
        mm = int((o['codes'][0] != q_ex).sum())
        print('code mismatch (oracle vs exact, this block):', mm, '| oracle codes[cols]',
              o['codes'][0][o['codes'][0] != q_ex][:20].tolist(), 'exact', q_ex[o['codes'][0] != q_ex][:20].tolist())
        print()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
