#!/usr/bin/env python3
"""F01.3 deterministic numeric matrix: fixed-seed synthetic stress cases.

Every tensor is a fixed function of an explicit seed (numpy default_rng) and is
reproducible bit-for-bit.  Cases are uint16 bf16 bit patterns so no dtype
ambiguity is possible.  Categories:
  structural        zeros, ones, alternating, sparse, ramps, uniform
  tiny_clamp        subnormals, near-min, 1e-8 clamp threshold
  extremes          +-100, +-1e4, +-1e30, alternating, wide dynamic range
  quant_boundary    linspace, near-integer rounding boundary, +-127 boundary
  rounding_tie      exact float32 .5 ties (round-half-to-even stress) + near ties
  random_stress     fixed-seed randn/uniform at many scales and seeds
"""
from __future__ import annotations
import numpy as np

from r_oracle import _f64_magnitude_to_bf16_u16, oracle_quantize_blocks

BLOCK = 128
TIE_SEED = 20261228


def f32_to_bf16_u16(a):
    """Deterministic correct-RNE float32 -> bf16 bit pattern (single rounding)."""
    a = np.asarray(a, dtype=np.float32).reshape(-1)
    bits = _f64_magnitude_to_bf16_u16(np.abs(a).astype(np.float64))
    bits |= ((a < 0).astype(np.uint16) << 15)
    return bits


def _case(name, category, x, note=''):
    u = np.asarray(x, dtype=np.uint16).reshape(-1)
    assert u.size % BLOCK == 0, name
    return {'name': name, 'category': category, 'K': int(u.size), 'x_u16': u, 'note': note}


def _randn_u16(rng, K, scale):
    return f32_to_bf16_u16(rng.standard_normal(K).astype(np.float32) * np.float32(scale))


def _uniform_u16(rng, K, lo, hi):
    return f32_to_bf16_u16(rng.uniform(lo, hi, K).astype(np.float32))


def build_cases():
    cases = []
    add = cases.append
    # ---------------- structural ----------------
    for K in (2048, 6144):
        add(_case(f'zeros_{K}', 'structural', np.zeros(K, np.uint16)))
        add(_case(f'ones_{K}', 'structural', f32_to_bf16_u16(np.ones(K, np.float32))))
        add(_case(f'neg_ones_{K}', 'structural', f32_to_bf16_u16(-np.ones(K, np.float32))))
        alt = np.where(np.arange(K) % 2 == 0, 1.0, -1.0).astype(np.float32)
        add(_case(f'alternating_pm1_{K}', 'structural', f32_to_bf16_u16(alt)))
        sp = np.zeros(K, np.float32); sp[0] = 1.0
        add(_case(f'sparse_one_{K}', 'structural', f32_to_bf16_u16(sp)))
        add(_case(f'ramp_0_1_{K}', 'structural', f32_to_bf16_u16(np.linspace(0, 1, K, dtype=np.float32))))
        add(_case(f'linspace_neg0p2_0p2_{K}', 'structural', f32_to_bf16_u16(np.linspace(-0.2, 0.2, K, dtype=np.float32))))
    rng = np.random.default_rng(1001)
    add(_case('uniform_pos_2048', 'structural', _uniform_u16(rng, 2048, 0.0, 1.0)))
    add(_case('uniform_pos_6144', 'structural', _uniform_u16(rng, 6144, 0.0, 1.0)))
    add(_case('uniform_sym_2048', 'structural', _uniform_u16(rng, 2048, -1.0, 1.0)))
    imp = np.zeros(2048, np.float32); imp[1024] = 1.0
    add(_case('impulse_center_2048', 'structural', f32_to_bf16_u16(imp)))

    # ---------------- tiny / clamp zone ----------------
    for K in (2048, 6144):
        add(_case(f'subnormal_min_{K}', 'tiny_clamp', np.full(K, 0x0001, np.uint16)))
        add(_case(f'min_normal_{K}', 'tiny_clamp', np.full(K, 0x0080, np.uint16)))
        add(_case(f'nearzero_1e-12_{K}', 'tiny_clamp', f32_to_bf16_u16(np.full(K, 1e-12, np.float32))))
        add(_case(f'threshold_below_0.99e-8_{K}', 'tiny_clamp', f32_to_bf16_u16(np.full(K, 1e-8 * 0.99, np.float32))))
        add(_case(f'threshold_above_1.01e-8_{K}', 'tiny_clamp', f32_to_bf16_u16(np.full(K, 1e-8 * 1.01, np.float32))))
    sub = np.tile(np.arange(0, 128, dtype=np.uint16), 16)
    add(_case('subnormal_mask_2048', 'tiny_clamp', sub))
    rng = np.random.default_rng(1002)
    add(_case('tiny_randn_1e-9_2048', 'tiny_clamp', _randn_u16(rng, 2048, 1e-9)))
    add(_case('tiny_randn_1e-9_6144', 'tiny_clamp', _randn_u16(rng, 6144, 1e-9)))
    # amax just below / just above the 1e-8 clamp (all values equal so amax=128*v*c)
    c = 181.0 / 2048.0
    for label, mult in (('below', 0.999), ('above', 1.001)):
        v = 1e-8 * mult / (128.0 * c)
        add(_case(f'amax_clamp_{label}_2048', 'tiny_clamp', f32_to_bf16_u16(np.full(2048, v, np.float32))))
    add(_case('tiny_mixed_2048', 'tiny_clamp', f32_to_bf16_u16(np.where(np.arange(2048) % 3 == 0, 1e-7, 1e-9).astype(np.float32))))

    # ---------------- extremes ----------------
    for K in (2048, 6144):
        for v, tag in ((100.0, '100'), (1e4, '1e4')):
            add(_case(f'pos_extreme_{tag}_{K}', 'extremes', f32_to_bf16_u16(np.full(K, v, np.float32))))
            add(_case(f'neg_extreme_{tag}_{K}', 'extremes', f32_to_bf16_u16(np.full(K, -v, np.float32))))
            alt = np.where(np.arange(K) % 2 == 0, v, -v).astype(np.float32)
            add(_case(f'alt_pm{tag}_{K}', 'extremes', f32_to_bf16_u16(alt)))
    add(_case('pos_extreme_1e30_2048', 'extremes', f32_to_bf16_u16(np.full(2048, 1e30, np.float32))))
    rng = np.random.default_rng(1003)
    x = _randn_u16(rng, 2048, 1.0).copy(); x[7] = f32_to_bf16_u16(np.array([1e4], np.float32))[0]
    add(_case('outlier_1e4_with_randn_2048', 'extremes', x))
    # wide dynamic range: exponent spread ~50 (still int64 path) and ~200 (python fallback path)
    rng = np.random.default_rng(1004)
    a = rng.standard_normal(2048).astype(np.float32)
    ex = rng.integers(-25, 25, 2048).astype(np.int32)
    add(_case('wide_range_expspread50_2048', 'extremes', f32_to_bf16_u16((a * np.exp2(ex)).astype(np.float32))))
    b = np.zeros(2048, np.float32); b[0] = 1e30; b[1:] = f32_to_bf16_u16(np.full(2047, 1e-30, np.float32)).view(np.float32) if False else 1e-30
    add(_case('wide_range_sparse_1e30_1e-30_2048', 'extremes', f32_to_bf16_u16(b)))

    # ---------------- quant boundary ----------------
    for K in (2048, 6144):
        lin = np.linspace(-1.0, 1.0, K, dtype=np.float32)
        add(_case(f'linspace_neg1_1_{K}', 'quant_boundary', f32_to_bf16_u16(lin)))
        add(_case(f'linspace_tiny_neg1e-6_1e-6_{K}', 'quant_boundary', f32_to_bf16_u16(lin * 1e-6)))
    # values chosen around a +-127 quotient boundary: all-equal blocks give quotient +-127 at the max
    add(_case('boundary_amax_127_2048', 'quant_boundary', f32_to_bf16_u16(np.full(2048, 3.0, np.float32))))
    add(_case('boundary_amax_neg127_2048', 'quant_boundary', f32_to_bf16_u16(np.full(2048, -3.0, np.float32))))
    # near-integer (not half) boundary from a search over deterministic random blocks
    boundary, ties, near = _rounding_search()
    for nm, u, note in boundary:
        add(_case(nm, 'quant_boundary', u, note))
    for nm, u, note in ties:
        add(_case(nm, 'rounding_tie', u, note))
    for nm, u, note in near:
        add(_case(nm, 'rounding_tie', u, note))

    # ---------------- fixed-seed random stresses ----------------
    for si, s in enumerate([1e-3, 1e-2, 1e-1, 1.0, 5.0, 50.0, 500.0]):
        rng = np.random.default_rng(2000 + si)
        for K in (2048, 6144):
            add(_case(f'randn_{K}_s{s:g}', 'random_stress', _randn_u16(rng, K, s), f'default_rng({2000 + si})'))
    for i in range(12):
        rng = np.random.default_rng(3000 + i)
        for K in (2048, 6144):
            add(_case(f'randn_{K}_seed{i}', 'random_stress', _randn_u16(rng, K, 1.0), f'default_rng({3000 + i})'))
    for i in range(4):
        rng = np.random.default_rng(4000 + i)
        add(_case(f'uniform_sym_2048_seed{i}', 'random_stress', _uniform_u16(rng, 2048, -1.0, 1.0)))
        add(_case(f'uniform_sym_6144_seed{i}', 'random_stress', _uniform_u16(rng, 6144, -1.0, 1.0)))
    for i in range(4):
        rng = np.random.default_rng(5000 + i)
        add(_case(f'lognormal_2048_seed{i}', 'random_stress', f32_to_bf16_u16(np.exp(rng.standard_normal(2048)).astype(np.float32) * 0.1)))
    return cases


def _rounding_search():
    """Deterministic search for exact .5 ties and near-tie blocks (seed TIE_SEED).

    Returns three lists of (name, x_u16, note)."""
    rng = np.random.default_rng(TIE_SEED)
    tie_blocks = []      # (tie_count, block u16, scale, min_dist)
    near_blocks = []     # (min_dist, block u16, scale)
    boundary_blocks = []  # (min dist to integer boundary, block, scale)
    for ti, s in enumerate([0.01, 0.1, 1.0, 5.0, 20.0, 100.0]):
        nb = 400
        u = _randn_u16(rng, nb * BLOCK, s).reshape(nb, BLOCK)
        r = oracle_quantize_blocks(u)
        q = r['quot_f32'].reshape(nb, BLOCK)
        frac = q - np.floor(q)
        dhalf = np.abs(frac - 0.5)
        tie_cnt = (dhalf == 0).sum(axis=1)
        for bi in np.flatnonzero(tie_cnt > 0):
            nz = dhalf[bi][dhalf[bi] > 0]
            tie_blocks.append((int(tie_cnt[bi]), u[bi].copy(), float(r['scale'][bi]),
                               float(nz.min()) if nz.size else 0.0, s, ti))
        md = dhalf.copy()
        md[md == 0] = 1.0
        bm = md.min(axis=1)
        for bi in np.argsort(bm)[:20]:
            near_blocks.append((float(bm[bi]), u[bi].copy(), float(r['scale'][bi]), s, ti))
        di = np.abs(frac)
        di = np.minimum(di, 1.0 - di)
        di[di < 1e-12] = 1.0
        bd = di.min(axis=1)
        for bi in np.argsort(bd)[:5]:
            boundary_blocks.append((float(bd[bi]), u[bi].copy(), float(r['scale'][bi]), s, ti))
    tie_blocks.sort(key=lambda z: (-z[0], z[3]))
    near_blocks.sort(key=lambda z: z[0])
    boundary_blocks.sort(key=lambda z: z[0])
    ties = []
    for k, (cnt, u, sc, nz, s, ti) in enumerate(tie_blocks[:8]):
        ties.append((f'tie_block{k}_n{cnt}_s{s:g}', u,
                     f'exact float32 .5 ties={cnt}; scale={sc:.17g}; nearest nonzero half-distance={nz:.3g}'))
    near = []
    for k, (d, u, sc, s, ti) in enumerate(near_blocks[:8]):
        near.append((f'near_tie_block{k}_d{d:.3g}_s{s:g}', u, f'min nonzero |frac-0.5|={d:.3g}; scale={sc:.17g}'))
    bnd = []
    for k, (d, u, sc, s, ti) in enumerate(boundary_blocks[:4]):
        bnd.append((f'near_integer_block{k}_d{d:.3g}_s{s:g}', u, f'min |frac| or 1-|frac|={d:.3g}; scale={sc:.17g}'))
    return bnd, ties, near


if __name__ == '__main__':
    cs = build_cases()
    from collections import Counter
    print('n cases', len(cs), 'total codes', sum(c['K'] for c in cs))
    print(Counter(c['category'] for c in cs))
    print('K', Counter(c['K'] for c in cs))
