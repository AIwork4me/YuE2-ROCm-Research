#!/usr/bin/env python3
"""F01.3 extended: root-cause check of the 143 R_oracle-vs-R_exact diffs (double rounding) and kernel butterfly counts."""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np
import torch

F = Path('/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final')
OUT = F / 'analysis' / 'f01_ref_v16'
RES = OUT / 'results'
sys.path.insert(0, str(OUT))
import r_oracle as ro
from reference_impls import hadamard_bf16_torch

SLOTS = ['B_p031_c0', 'B_p022_c0', 'B_p120_c0', 'B_p101_c0']


def f32_to_bf16_u16(a):
    t = torch.from_numpy(np.asarray(a, dtype=np.float32).reshape(-1))
    return t.to(torch.bfloat16).view(torch.int16).numpy().view(np.uint16)


def main():
    t0 = time.time()
    x = np.concatenate([np.load(OUT / f'extended_captured_{s}.npz')['x_u16'] for s in SLOTS]).astype(np.uint16)
    K = np.concatenate([np.load(OUT / f'extended_captured_{s}.npz')['K'].astype(np.int64) for s in SLOTS])
    orz = np.load(RES / 'extended_oracle_reference.npz')
    rot_or = orz['rot_u16'].reshape(-1); s_or = orz['scale']; q_or = orz['codes'].reshape(-1)
    qz = [np.load(RES / f'extended_quant_{s}.npz') for s in SLOTS]
    qe = np.concatenate([z['q_exact'] for z in qz]).astype(np.int8)
    se = np.concatenate([z['s_exact'] for z in qz]).astype(np.float32)
    q0 = np.concatenate([z['q_b0'] for z in qz]).astype(np.int8)
    s0 = np.concatenate([z['s_b0'] for z in qz]).astype(np.float32)
    q1 = np.concatenate([z['q_b1'] for z in qz]).astype(np.int8)
    s1 = np.concatenate([z['s_b1'] for z in qz]).astype(np.float32)
    a = 0; bounds = []
    for s in SLOTS:
        n = int(np.load(OUT / f'extended_captured_{s}.npz')['x_u16'].size); bounds.append(a); a += n
    bounds.append(a)
    
    print('torch exact rotation', flush=True)
    xt = torch.from_numpy(x.view(np.int16)).view(torch.bfloat16).reshape(-1, 128)
    h = hadamard_bf16_torch(); h64 = h.to(torch.float64)
    rot64 = xt.to(torch.float64) @ h64
    rot_ex = rot64.to(torch.bfloat16).view(torch.int16).numpy().view(np.uint16).reshape(-1)
    diffrot = rot_ex != rot_or
    print('rot_ex vs oracle diffs', int(diffrot.sum()), [int(diffrot[bounds[i]:bounds[i+1]].sum()) for i in range(4)], flush=True)
    rb = rot_ex.reshape(-1, 128).view(np.uint16)
    rbf = torch.from_numpy(rb.view(np.int16).reshape(-1, 128)).view(torch.bfloat16).float()
    amax = rbf.abs().amax(dim=1)
    sc_ex2 = (amax.clamp_min(1e-8).to(torch.float64) / 127.0).float().numpy().astype(np.float32)
    print('recomputed exact scale == captured s_exact ne:', int((sc_ex2 != se).sum()), flush=True)
    print('scale diff oracle vs exact blocks:', int((s_or != se).sum()), flush=True)
    rel = np.abs(s_or.astype(np.float64) - se.astype(np.float64)) / np.maximum(s_or.astype(np.float64), 1e-30)
    jb = int(np.argmax(rel)); print('worst scale block', jb, float(rel[jb]), float(s_or[jb]), float(se[jb]), flush=True)
    
    # kernel butterfly emulation over all blocks (float32 butterfly, same as quantize_act_h128_kernel)
    print('kernel butterfly emulation over 192,640 blocks', flush=True)
    xi = ro.bf16_u16_to_f32(x).astype(np.float32).reshape(-1, 128)
    idx = np.arange(128)
    buf = xi.copy(); stride = 1
    while stride < 128:
        partner = buf[:, idx ^ stride]
        buf = np.where((idx & stride)[None, :] != 0, partner - buf, buf + partner).astype(np.float32)
        stride <<= 1
    pre = (buf * np.float32(0.08837890625)).astype(np.float32)
    rot_k = f32_to_bf16_u16(pre).reshape(-1)
    print('kernel rot vs oracle rot diffs', int((rot_k != rot_or).sum()), [int((rot_k[bounds[i]:bounds[i+1]] != rot_or[bounds[i]:bounds[i+1]]).sum()) for i in range(4)], flush=True)
    print('kernel rot vs exact rot diffs', int((rot_k != rot_ex).sum()), flush=True)
    # validate emulation: kernel codes from emulated rot + recorded s_b0 == captured B0 codes
    kf = ro.bf16_u16_to_f32(rot_k).reshape(-1, 128)
    qk = np.clip(np.rint(kf / np.repeat(s0.astype(np.float32), 128).reshape(-1, 128)), -127, 127).astype(np.int8).reshape(-1)
    print('emulated kernel codes == captured B0 codes ne:', int((qk != q0).sum()), flush=True)
    
    # blocks of the 143 oracle-vs-exact code diffs; blocks of kernel-vs-exact code diffs
    mm_ox = np.flatnonzero(q_or != qe); mm_kx = np.flatnonzero(qk != qe); mm_kor = np.flatnonzero(qk != q_or)
    print('oracle-vs-exact code diffs', mm_ox.size, 'in blocks', int(np.unique(mm_ox // 128).size))
    print('kernel-vs-exact code diffs', mm_kx.size, 'in blocks', int(np.unique(mm_kx // 128).size))
    print('kernel-vs-oracle code diffs', mm_kor.size, 'in blocks', int(np.unique(mm_kor // 128).size))
    out = {
      'schema': 'yue2-v16-f01-extended-rootcause/1',
      'rotation_diff_oracle_vs_torch_exact': int(diffrot.sum()),
      'rotation_diff_per_slot': [int(diffrot[bounds[i]:bounds[i+1]].sum()) for i in range(4)],
      'scale_diff_blocks_oracle_vs_exact': int((s_or != se).sum()),
      'scale_max_rel_diff': float(rel.max()),
      'worst_scale_block': jb,
      'recomputed_exact_scale_ne_captured': int((sc_ex2 != se).sum()),
      'kernel_butterfly_rot_diff_oracle': int((rot_k != rot_or).sum()),
      'kernel_butterfly_rot_diff_per_slot': [int((rot_k[bounds[i]:bounds[i+1]] != rot_or[bounds[i]:bounds[i+1]]).sum()) for i in range(4)],
      'kernel_butterfly_rot_diff_exact': int((rot_k != rot_ex).sum()),
      'emulated_kernel_codes_ne_captured_b0': int((qk != q0).sum()),
      'oracle_vs_exact_code_diffs': int(mm_ox.size), 'oracle_vs_exact_code_blocks': int(np.unique(mm_ox // 128).size),
      'kernel_vs_exact_code_diffs': int(mm_kx.size), 'kernel_vs_exact_code_blocks': int(np.unique(mm_kx // 128).size),
      'kernel_vs_oracle_code_diffs': int(mm_kor.size),
    }
    json.dump(out, open(RES / 'extended_rootcause.json', 'w'), indent=2)
    print(json.dumps(out, indent=1))
    print('elapsed', round(time.time() - t0, 1))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
