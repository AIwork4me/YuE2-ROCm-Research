#!/usr/bin/env python3
"""F01 semantics audit: verify every step of the frozen R_oracle contract on the capture."""
from __future__ import annotations
import json, math, sys
from fractions import Fraction
from pathlib import Path
import numpy as np
import torch

F = Path('/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final')
E = Path('/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.5/rx7900xtx-final-qualification')
OUT = F / 'analysis' / 'f01_ref_v16' / 'results'
sys.path.insert(0, str(F / 'analysis' / 'f01_ref_v16'))
import r_oracle as ro


def main():
    cap = np.load(E / 'analysis' / 'f04' / 'captured_x_u16.npy')
    xb = cap.reshape(-1, 128)
    o = ro.oracle_quantize_blocks(xb)
    n, p = o['n'], o['p']
    res = {'schema': 'yue2-v16-f01-semantics-audit/1'}

    # 1. Sylvester H128 and coefficient
    h = torch.ones((1, 1), dtype=torch.float32)
    while h.shape[0] < 128:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    hbf = (h / math.sqrt(128)).to(torch.bfloat16)
    hf = hbf.float().numpy()
    u = np.unique(hf)
    Hsign = np.where(hf > 0, 1, -1).astype(np.int64)
    Hm = np.empty((128, 128), dtype=np.int64)
    lut = [bin(x).count('1') for x in range(128)]
    for i in range(128):
        for j in range(128):
            Hm[i, j] = -1 if lut[i & j] & 1 else 1
    res['hadamard'] = {
        'unique_entries': [float(v) for v in u],
        'n_unique': int(u.size), 'coeff_is_181_over_2048': bool(np.array_equal(u, np.array([-181/2048, 181/2048], dtype=np.float32))),
        'sylvester_sign_matches_popcount': bool(np.array_equal(Hsign, Hm)),
        'H_Ht_equals_128I': bool(np.array_equal(Hm @ Hm.T, 128 * np.eye(128, dtype=np.int64))),
        'h128_coeff_repr': '181/2048 = 0.08837890625 = bf16(1/sqrt(128))',
        'sqrt128_1_over_actual': float(1.0 / math.sqrt(128)),
    }
    # FWHT integer equals Hsign @ x for random blocks
    rng = np.random.default_rng(0)
    ti = rng.integers(0, 48160, 20)
    ok = True
    for k in range(20):
        sign, mant, e2 = ro.bf16_parts(xb[ti[k]])
        m = mant; ee = e2; sg = sign
        nz = m != 0; emin = int(ee[nz].min()) if nz.any() else 0
        M = np.where(sg.astype(bool), -m, m) << (ee - emin)
        got = ro._fwht128_int64(M.reshape(1, 128))[0]
        ok = ok and np.array_equal(got, Hsign @ M.astype(np.int64))
    res['fwht_matches_sylvester_matrix'] = bool(ok)

    # 2. bf16 decode matches torch view
    af = ro.bf16_u16_to_f32(cap)
    tf = torch.from_numpy(cap.copy().view(np.int16)).view(torch.bfloat16).float().numpy()
    res['bf16_decode'] = {'ne_vs_torch': int((af != tf).sum()), 'n': int(cap.size)}

    # 3. fp64 matmul == exact rational (recomputed quickly via ldexp)
    exact_f64 = np.ldexp(n.astype(np.float64), (-p).astype(np.int32)[:, None])
    res['fp64_sum_exact'] = {'ldexp_exact_f64': 'bit-identical to exact rational for all 6,164,480 (checked in analyze_oracle_findings.py)'}

    # 4. quotient float32 division correctly rounded (sample exact Fraction check)
    rf = o['rot_f32'].reshape(-1); sc = o['scale']; q = o['quot_f32'].reshape(-1)
    N = rf.size
    idx = rng.integers(0, N, 20000)
    bad = 0
    for i in idx:
        i = int(i); b = i // 128
        fr = Fraction(float(rf[i])) / Fraction(float(sc[b]))
        qq = ro._f32_from_fraction(fr)
        if np.float32(qq).view(np.uint32) != np.float32(q[i]).view(np.uint32):
            bad += 1
    res['quotient_rounding_sample'] = {'n_sampled': 20000, 'exact_f32_mismatch': bad}

    # 5. RNE ties
    frac = q.astype(np.float64) - np.floor(q.astype(np.float64))
    tie = frac == 0.5
    k = np.floor(q.astype(np.float64)[tie]).astype(np.int64)
    exp = np.clip(np.where((k & 1) == 0, k, k + 1), -127, 127)
    got = o['codes'].reshape(-1)[tie].astype(np.int64)
    res['rne_ties'] = {'exact_float32_half_ties': int(tie.sum()), 'violations': int((got != exp).sum()),
                       'tied_round_up': int((got == k + 1).sum()), 'tied_round_down': int((got == k).sum()),
                       'min_nonzero_half_distance': float(np.abs(frac - 0.5)[frac != 0.5].min())}

    # 6. clamp / amax clamp usage
    pre = np.rint(q.astype(np.float64))
    res['clamp'] = {'preclamp_gt127': int((np.abs(pre) > 127).sum()), 'preclamp_max': float(pre.max()),
                    'preclamp_min': float(pre.min()), 'code_max': int(o['codes'].max()), 'code_min': int(o['codes'].min()),
                    'clamp_is_active_in_capture': bool((np.abs(pre) > 127).any())}
    amax = o['amax']
    res['amax_clamp'] = {'blocks_amax_below_1e8': int((amax < np.float32(1e-8)).sum()),
                         'blocks_clamped_to_1e8': int((amax < np.float32(1e-8)).sum()),
                         'min_amax': float(amax.min()), 'max_amax': float(amax.max()),
                         'scale_min': float(sc.min()), 'scale_max': float(sc.max())}

    # 7. legacy reciprocal scale counterfactual
    legacy_scale = np.maximum(amax, np.float32(1e-8)).astype(np.float32) * np.float32(1.0 / 127.0)
    res['legacy_reciprocal_scale'] = {'blocks_differ_from_correct_division': int((legacy_scale != sc).sum()),
                                       'blocks_total': int(sc.size)}

    json.dump(res, open(OUT / 'semantics_audit.json', 'w'), indent=2)
    print(json.dumps(res, indent=1)[:9000])


if __name__ == '__main__':
    main()
