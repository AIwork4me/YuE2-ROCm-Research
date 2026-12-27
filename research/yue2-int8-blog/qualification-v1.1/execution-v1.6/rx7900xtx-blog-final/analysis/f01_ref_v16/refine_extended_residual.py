#!/usr/bin/env python3
"""F01.3: kernel-butterfly emulation for the located extended R_exact-vs-B0 residual."""
from __future__ import annotations
import json, sys
from fractions import Fraction
from pathlib import Path
import numpy as np
import torch

F = Path('/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final')
OUT = F / 'analysis' / 'f01_ref_v16'
RES = OUT / 'results'
sys.path.insert(0, str(OUT))
import r_oracle as ro


def f32_to_bf16_u16(a):
    t = torch.from_numpy(np.asarray(a, dtype=np.float32).reshape(-1))
    return t.to(torch.bfloat16).view(torch.int16).numpy().view(np.uint16)


def kernel_butterfly_u16(block_u16):
    """Exact emulation of quantize_act_h128_kernel butterfly (float32 add/sub, stride 1..64) + hcoeff + bf16."""
    x = ro.bf16_u16_to_f32(np.asarray(block_u16, dtype=np.uint16)).astype(np.float32).reshape(-1).copy()
    idx = np.arange(128)
    buf = x
    stride = 1
    while stride < 128:
        partner = buf[idx ^ stride]
        buf = np.where((idx & stride) != 0, partner - buf, buf + partner).astype(np.float32)
        stride <<= 1
    pre = (buf * np.float32(0.08837890625)).astype(np.float32)
    return pre, f32_to_bf16_u16(pre).reshape(-1)


def main():
    d = json.loads((RES / 'extended_capture_results.json').read_text())
    e = d['residual_R_exact_vs_B0']['element_0']
    block = np.load(OUT / 'repro' / 'extended_residual_block_u16.npy').astype(np.uint16).reshape(-1)
    assert block.size == 128
    ch = int(e['channel_in_block'])
    blk2 = block.reshape(1, 128)
    o = ro.oracle_quantize_blocks(blk2)
    orot = o['rot_u16'].reshape(-1)
    n, p, emin = ro.exact_rotated_dyadic(blk2)
    n = n.reshape(-1); p = int(p[0])
    pre, krot = kernel_butterfly_u16(block)
    kf = ro.bf16_u16_to_f32(krot).reshape(-1)
    kpre = float(pre[ch]); krot_val = float(kf[ch])
    orot_val = float(ro.bf16_u16_to_f32(np.uint16(orot[ch])))
    exact_val = Fraction(int(n[ch]), 1 << p)
    exact_f = float(exact_val)
    # bf16 neighbours around the exact value: the two candidates around it
    bits = int(orot[ch])
    if exact_f > orot_val:
        lo_u = bits; hi_u = bits + 1 if bits > 0 else bits + 2
    else:
        hi_u = bits; lo_u = bits - 1
    # robust: take unsigned neighbor by value order for positive value
    cand = sorted([(float(ro.bf16_u16_to_f32(np.uint16(max(0, bits - 1)))), bits - 1),
                   (orot_val, bits),
                   (float(ro.bf16_u16_to_f32(np.uint16(bits + 1))), bits + 1)], key=lambda z: z[0])
    mid = (cand[1][0] + cand[2][0]) / 2.0 if exact_f >= cand[1][0] else (cand[0][0] + cand[1][0]) / 2.0
    scale = float(o['scale'][0])
    # kernel-code reproduction for the whole block from emulated kernel rotation + B0 scale
    qz = np.load(RES / 'extended_quant_B_p031_c0.npz')
    seq = int(e['slot_seq']); K = int(e['K'])
    a = int(np.sum(np.load(OUT / 'extended_captured_B_p031_c0.npz')['K'][:seq]))
    q0blk = qz['q_b0'][a + int(e['call_flat_index']) // 128 * 128: a + int(e['call_flat_index']) // 128 * 128 + 128]
    qk = np.clip(np.rint(kf / np.float32(scale)), -127, 127).astype(np.int8)
    rot_diff = np.flatnonzero(krot != orot)
    out = {
      'schema': 'yue2-v16-f01-extended-residual-kernel-rotation/1',
      'element': {k: e[k] for k in ('slot', 'label', 'slot_seq', 'step', 'phase', 'key', 'layer', 'alias', 'K',
                                     'call_flat_index', 'block', 'block_in_call', 'channel_in_block',
                                     'ref_code_R_exact', 'actual_code_B0', 'code_B1', 'oracle_code')},
      'kernel_butterfly_emulation_validated_on_block': bool(np.array_equal(qk, q0blk)),
      'kernel_code_emulated': int(qk[ch]), 'B0_code_recorded': int(q0blk[ch]),
      'rot_u16_kernel': int(krot[ch]), 'rot_u16_oracle_R_exact': int(orot[ch]),
      'rot_f32_kernel_pre_bf16': kpre, 'rot_bf16_kernel_value': krot_val,
      'rot_bf16_oracle_value': orot_val, 'exact_rot_rational': str(exact_val), 'exact_rot_float': exact_f,
      'bf16_upper_neighbour': cand[2][0], 'bf16_lower_neighbour': cand[1][0],
      'exact_bf16_midpoint': mid, 'exact_minus_midpoint': float(exact_val - Fraction(mid)),
      'exact_within_midpoint_side': 'below' if exact_f < mid else 'above',
      'kernel_quotient': float(kpre / np.float32(scale)) if False else float(krot_val / scale),
      'exact_quotient': float(exact_f / scale), 'R_exact_quotient_bf16': float(orot_val / scale),
      'scale': scale, 'amax': float(o['amax'][0]),
      'rot_diffs_kernel_vs_oracle_in_block': int(rot_diff.size), 'rot_diff_cols': [int(v) for v in rot_diff],
      'kernel_rot_matches_oracle_all_other_cols': bool(rot_diff.size == 1 and int(rot_diff[0]) == ch),
    }
    json.dump(out, open(RES / 'extended_residual_kernel_rotation.json', 'w'), indent=2)
    print(json.dumps(out, indent=1)[:8000])
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
