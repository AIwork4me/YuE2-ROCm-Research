#!/usr/bin/env python3
"""Brute-force Fraction self-test for r_oracle.py (F01)."""
from __future__ import annotations
import math
from fractions import Fraction
import numpy as np

from r_oracle import (
    BLOCK, HCOEFF_NUM, HCOEFF_SHIFT, bf16_parts, bf16_u16_to_f32,
    oracle_quantize_blocks, _f32_from_fraction, round_dyadic_to_bf16_u16,
)


def frac_of_u16(u):
    sign = (int(u) >> 15) & 1
    ex = (int(u) >> 7) & 0xFF
    frac = int(u) & 0x7F
    if ex == 0:
        m, e = frac, -133
    else:
        m, e = 128 + frac, ex - 134
    v = Fraction(m) * (Fraction(2) ** e)
    return -v if sign else v


def rne_frac_to_bf16(fr: Fraction) -> int:
    """Independent Fraction -> bf16 RNE bit pattern (only the bits)."""
    if fr == 0:
        return 0
    neg = fr < 0
    fr = abs(fr)
    # E = floor(log2(fr))
    e = fr.numerator.bit_length() - fr.denominator.bit_length()
    if e >= 0:
        if fr < Fraction(2) ** e:
            e -= 1
    else:
        if (fr * Fraction(2) ** (-e)) < 1:
            e -= 1
    if e >= -126:
        # m = round(fr / 2**(e-7))
        m = fr / (Fraction(2) ** (e - 7))
        q = int(m)
        r = m - q
        if r > Fraction(1, 2) or (r == Fraction(1, 2) and (q & 1)):
            q += 1
        if q == 256:
            q = 128; e += 1
        if e > 127:
            bits = 0x7F80
        else:
            bits = ((e + 127) << 7) | (q - 128)
    else:
        m = fr / (Fraction(2) ** -133)
        q = int(m)
        r = m - q
        if r > Fraction(1, 2) or (r == Fraction(1, 2) and (q & 1)):
            q += 1
        if q >= 128:
            bits = (1 << 7) | (q - 128)
        else:
            bits = q
    if neg:
        bits |= 0x8000
    return bits


def brute_block(u16_block):
    xs = [frac_of_u16(int(u)) for u in u16_block]
    nb = BLOCK
    rot = []
    for j in range(nb):
        s = Fraction(0)
        for i in range(nb):
            s += xs[i] if ((i & j).bit_count() & 1) == 0 else -xs[i]
        rot.append(s * Fraction(HCOEFF_NUM, 1 << HCOEFF_SHIFT))
    rot_u16 = [rne_frac_to_bf16(v) for v in rot]
    rf = [float(bf16_u16_to_f32(np.uint16(v))) for v in rot_u16]
    amax = max(abs(v) for v in rf) if rf else 0.0
    ac = max(amax, float(np.float32(1e-8)))
    scale = np.float32(float(_f32_from_fraction(Fraction(ac) / 127)))
    sc = float(scale)
    codes = []
    for v in rf:
        q = float(np.float32(v / np.float32(sc)))  # float32 division
        qq = int(np.rint(np.float32(q)))
        codes.append(max(-127, min(127, qq)))
    return np.array(rot_u16, dtype=np.uint16), np.array(codes, dtype=np.int8), scale


def main():
    rng = np.random.default_rng(20261227)
    # random blocks drawn from a spread of bf16 exponent ranges
    blocks = []
    for _ in range(3):
        blocks.append(rng.integers(0, 65536, size=BLOCK, dtype=np.uint16))
    for e in (-30, -10, 0, 5):
        z = (rng.standard_normal(BLOCK) * (2.0 ** e)).astype(np.float32)
        blocks.append((z.view(np.uint32) >> 16).astype(np.uint16))
    # special: zeros, subnormals, one-hot, max finite
    blocks.append(np.zeros(BLOCK, dtype=np.uint16))
    blocks.append(np.array([0x0001] * BLOCK, dtype=np.uint16))
    blocks.append(np.full(BLOCK, 0x417F, dtype=np.uint16))  # large finite (~16)
    blocks.append(np.zeros(BLOCK, dtype=np.uint16) + np.uint16(0x3F80))

    xb = np.stack(blocks).astype(np.uint16)
    r = oracle_quantize_blocks(xb)
    bad = 0
    for bi in range(xb.shape[0]):
        bu, bc, bs = brute_block(xb[bi])
        if not np.array_equal(bu, r['rot_u16'][bi]):
            bad += 1
            j = np.flatnonzero(bu != r['rot_u16'][bi])[:5]
            print('block', bi, 'rot mismatch at', j.tolist(), bu[j], r['rot_u16'][bi][j])
        if not np.array_equal(bc, r['codes'][bi]):
            bad += 1
            print('block', bi, 'code mismatch')
        if np.float32(bs) != np.float32(r['scale'][bi]):
            bad += 1
            print('block', bi, 'scale mismatch', bs, r['scale'][bi])
    print('brute blocks', xb.shape[0], 'bad', bad)
    # f32 rounding unit test: compare _f32_from_fraction with direct np.float32(Fraction->float)
    rr = rng.integers(0, 1 << 32, size=20000, dtype=np.uint32)
    vals = rr.view(np.float32)
    vals = vals[np.isfinite(vals)]
    vals = np.abs(vals).astype(np.float32)
    vals = vals[vals > 0]
    dif = 0
    for v in vals[:5000]:
        fr = Fraction(float(v)) / 127
        a = _f32_from_fraction(fr)
        b = np.float32(float(fr))
        if np.float32(a) != b:
            dif += 1
    print('f32 exact vs float-round diff', dif, 'of', min(5000, vals.size))
    # direct RNE check for round_dyadic_to_bf16_u16 against Fraction brute for random n,p
    bad2 = 0
    for _ in range(2000):
        n = int(rng.integers(-10**12, 10**12))
        p = int(rng.integers(0, 60))
        f = Fraction(n) / (1 << p)
        want = rne_frac_to_bf16(f)
        got = int(round_dyadic_to_bf16_u16(np.array([n], dtype=np.int64), np.array([p], dtype=np.int64))[0])
        if want != got:
            bad2 += 1
            print('round mismatch', n, p, hex(want), hex(got))
    print('round dyadic random bad', bad2)
    return 0 if (bad == 0 and bad2 == 0 and dif == 0) else 1


if __name__ == '__main__':
    raise SystemExit(main())
