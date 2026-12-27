#!/usr/bin/env python3
"""R_oracle: F01 independent exact mathematical reference for YuE2 INT8 H128 activation quantisation.

Independence contract
--------------------
* NEVER imports torch, never loads or calls a HIP extension, never imports int8_h128.
* Does NOT reuse the v1.5 R_exact implementation. It recomputes every rotated value
  from the raw bf16 bit patterns with exact integer arithmetic (integer FWHT on
  dyadic bf16 values, exact hcoeff = 181/2048) and only then applies the IEEE-754
  roundings written in the frozen v1.5 contract.

Frozen contract (REFERENCE_CORRECTION_PREREG.md v1.5, section 2)
----------------------------------------------------------------
For every 128-channel block of a bf16 input vector x:
  1. h = Sylvester H_128 * c, with c = bf16(1/sqrt(128)) = 181 / 2048 = 0.08837890625.
  2. rot_j = c * sum_i H[j,i] x_i  -- EXACT here (integer arithmetic; no FMA/order ambiguity).
  3. rot_bf16 = RNE_bf16(rot_j)    -- one true round-to-nearest-even (ties to even).
  4. amax = max_i |rot_bf16[i]|    -- exact bf16 value, held in float32.
  5. scale = float32_round( max(amax, float32(1e-8)) / 127 )  -- correctly rounded RNE.
  6. q = clamp( RNE_int( float32(rot_bf16 / scale) ), -127, 127 )  -> int8.
     (float32 IEEE division, then round-half-to-even to integer, as torch.round does)

The oracle never looks at any kernel result. `oracle_quantize_blocks` returns the
rotated bf16 bits and the scale so a caller can verify every intermediate step.
"""
from __future__ import annotations

from fractions import Fraction
import numpy as np

BLOCK = 128
HCOEFF_NUM = 181          # bf16(1/sqrt(128)) == 181 / 2048 exactly
HCOEFF_SHIFT = 11
SCALE_MIN = np.float32(1e-8)   # 0x322bcc77, the float32 value of the literal 1e-8
SCALE_DEN = 127


def bf16_u16_to_f32(u16):
    """Exact bf16 -> float32 widening (bit shift; no arithmetic)."""
    u = np.asarray(u16, dtype=np.uint16).astype(np.uint32)
    return (u << np.uint32(16)).view(np.float32)


def bf16_parts(u16):
    """Decode uint16 bf16 bit patterns into exact integer (sign, mantissa, exp2).

    value = (-1)**sign * mant * 2**e2  (mant is an integer; e2 = -133 for subnormals).
    """
    u = np.asarray(u16, dtype=np.uint16).astype(np.uint32).reshape(-1)
    sign = ((u >> 15) & 1).astype(np.uint8)
    ex = ((u >> 7) & 0xFF).astype(np.int64)
    frac = (u & 0x7F).astype(np.int64)
    mant = np.where(ex == 0, frac, frac + 128).astype(np.int64)
    e2 = np.where(ex == 0, -133, ex - 134).astype(np.int64)
    return sign, mant, e2


def _fwht128_int64(a):
    """Exact unnormalised Sylvester-Hadamard transform, integer butterflies.

    a: (nb, 128) int64.  Returns H_128 @ a in the same (natural Sylvester) order as
    int8_h128.hadamard() builds: H[i,j] = (-1)**popcount(i & j).
    """
    nb = a.shape[0]
    a = np.ascontiguousarray(a, dtype=np.int64).reshape(nb, BLOCK).copy()
    h = 1
    while h < BLOCK:
        view = a.reshape(nb, BLOCK // (2 * h), 2, h)
        x = view[:, :, 0, :].copy()
        y = view[:, :, 1, :].copy()
        view[:, :, 0, :] = x + y
        view[:, :, 1, :] = x - y
        h *= 2
    return a


def exact_rotated_dyadic(x_u16_blocks):
    """Exact rotation of each 128-block as a dyadic rational.

    Returns (n int64 (nb,128), p int64 (nb,), e_min int64 (nb,)) such that
    rot_value = n * 2**(-p) exactly, with p = HCOEFF_SHIFT - e_min.

    Derivation: write x_i = M_i * 2**e_min with integer M_i (e_min = smallest bf16
    exponent in the block). Then (H x)_j = s_j * 2**e_min where s_j is an integer,
    and rot_j = (181/2048) * s_j * 2**e_min = (181*s_j) * 2**(-(11 - e_min)).
    Every operation is integer; x_i bf16 are dyadic so no approximation enters.
    """
    xb = np.asarray(x_u16_blocks, dtype=np.uint16).reshape(-1, BLOCK)
    nb = xb.shape[0]
    if xb.size == 0:
        z = np.zeros((0, BLOCK), dtype=np.int64)
        return z, np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    sign, mant, e2 = bf16_parts(xb)
    sign = sign.reshape(nb, BLOCK)
    mant = mant.reshape(nb, BLOCK)
    e2 = e2.reshape(nb, BLOCK)
    nz = mant != 0
    big = np.iinfo(np.int64).max
    e_min = np.where(nz, e2, big).min(axis=1).astype(np.int64)
    allzero = ~nz.any(axis=1)
    e_min = np.where(allzero, 0, e_min).astype(np.int64)
    shift = e2 - e_min[:, None]
    shift = np.where(nz, shift, 0)
    maxshift = int(shift.max()) if shift.size else 0
    if maxshift > 60:
        raise OverflowError(
            f'Sparse bf16 exponent spread too large for the int64 oracle ({maxshift}); '
            'use the Python-int fallback or reduce the exponent range.')
    a = (mant.astype(np.int64) << shift)
    a = np.where(sign.astype(bool), -a, a)
    s = _fwht128_int64(a)
    maxabs = int(np.abs(s).max()) if s.size else 0
    # |n| <= 181 * maxabs must stay in int64 and be exactly convertible to float64.
    if maxabs.bit_length() + 8 > 63 or (maxabs * HCOEFF_NUM) >= (1 << 53):
        raise OverflowError(
            f'oracle int64/float64-exact path exceeded: max |s| bitlen={maxabs.bit_length()}')
    n = s * np.int64(HCOEFF_NUM)
    p = (HCOEFF_SHIFT - e_min).astype(np.int64)
    return n, p, e_min


def _f64_magnitude_to_bf16_u16(mag):
    """Round an array of non-negative float64 magnitudes to bfloat16 bits (RNE).

    Direct single rounding from the float64 bit pattern (never goes through float32):
    the top 8 significant bits are kept and the remaining 45 bits decide the round.
    Subnormal bfloat16 and overflow are handled through a scalar fallback.
    """
    mag = np.asarray(mag, dtype=np.float64).reshape(-1)
    b = mag.view(np.uint64)
    be = ((b >> np.uint64(52)) & np.uint64(0x7FF)).astype(np.int64)
    frac = (b & np.uint64((1 << 52) - 1))
    out = np.zeros(mag.size, dtype=np.uint16)

    normal = (be > 0) & (be < 0x7FF)
    E = be - 1023
    sig = frac | np.uint64(1 << 52)
    q = (sig >> np.uint64(45)).astype(np.int64)
    rem = sig & np.uint64((1 << 45) - 1)
    half = np.uint64(1 << 44)
    inc = (rem > half) | ((rem == half) & ((q & 1) == 1))
    q = q + inc.astype(np.int64)
    carry = q == 256
    q = np.where(carry, 128, q)
    E = np.where(carry, E + 1, E)

    ok = normal & (E >= -126) & (E <= 127)
    out[ok] = (((E[ok] + 127) << 7) | (q[ok] - 128)).astype(np.uint16)

    # subnormal-bfloat16 / underflow cases: exact scalar fallback (rare)
    sub = normal & (E < -126)
    for i in np.flatnonzero(sub):
        ei = int(E[i])
        si = int(sig[i])
        # units = value / 2**-133 = sig * 2**(ei+81)
        sh = -(ei + 81)
        if sh <= 0:
            qq = si << (-sh)
        else:
            qq = si >> sh
            rr = si & ((1 << sh) - 1)
            hf = 1 << (sh - 1)
            if rr > hf or (rr == hf and (qq & 1)):
                qq += 1
        if qq >= 128:
            out[i] = np.uint16((1 << 7) | (qq - 128))
        else:
            out[i] = np.uint16(qq)

    inf = normal & (E > 127)
    if inf.any():
        out[inf] = np.uint16(0x7F80)
    posinf = be == 0x7FF
    if posinf.any():
        # only finite inputs are legal for quantisation; flag NaN loudly
        if np.isnan(mag[posinf]).any():
            raise ValueError('NaN in oracle input')
        out[posinf] = np.uint16(0x7F80)
    return out


def round_dyadic_to_bf16_u16(n, p):
    """True RNE bf16 rounding of the exact dyadic value n * 2**(-p) (int64 n)."""
    n = np.asarray(n, dtype=np.int64).reshape(-1)
    p = np.asarray(p, dtype=np.int64).reshape(-1)
    if n.size == 0:
        return np.zeros(0, dtype=np.uint16)
    if p.size != n.size:
        if p.size == 0 or n.size % p.size != 0:
            raise ValueError("n/p broadcast mismatch")
        p = np.repeat(p, n.size // p.size)
    amax = int(np.abs(n).max())
    if amax >= (1 << 53):
        raise OverflowError('|n| >= 2**53: exact float64 staging would round')
    mag = np.ldexp(np.abs(n).astype(np.float64), (-p).astype(np.int32))
    out = _f64_magnitude_to_bf16_u16(mag)
    out = out | ((n < 0).astype(np.uint16) << np.uint16(15))
    return out


def _f32_from_fraction(fr: Fraction) -> np.float32:
    """Correctly-rounded (RNE) float32 of an exact Fraction (finite, non-negative path used)."""
    if fr == 0:
        return np.float32(0.0)
    neg = fr < 0
    if neg:
        fr = -fr
    num = fr.numerator
    den = fr.denominator
    e = num.bit_length() - den.bit_length()
    if e >= 0:
        if num < (den << e):
            e -= 1
    else:
        if (num << (-e)) < den:
            e -= 1
    # now 2**e <= num/den < 2**(e+1)
    shift = e - 23
    if shift >= 0:
        n2 = num
        d2 = den << shift
    else:
        n2 = num << (-shift)
        d2 = den
    q, r = divmod(n2, d2)
    twice = 2 * r
    if twice > d2 or (twice == d2 and (q & 1)):
        q += 1
    if q == (1 << 24):
        q = 1 << 23
        e += 1
    if e > 127:
        return np.float32(-np.inf if neg else np.inf)
    if e >= -126:
        bits = ((e + 127) << 23) | (q - (1 << 23))
    else:
        # subnormal float32: units = round(fr / 2**-149)
        units = fr * (1 << 149)
        uq = int(units.numerator // units.denominator)
        rr = units - uq
        if rr > Fraction(1, 2) or (rr == Fraction(1, 2) and (uq & 1)):
            uq += 1
        if uq == 0:
            return np.float32(-0.0 if neg else 0.0)
        if uq >= (1 << 23):
            bits = 1 << 23
        else:
            bits = uq
    if neg:
        bits |= 0x80000000
    return np.uint32(bits).view(np.float32)


def exact_scale_from_amax(amax_f32):
    """Correctly-rounded float32 scale: float32_round(max(amax,float32(1e-8)) / 127)."""
    a = np.asarray(amax_f32, dtype=np.float32).reshape(-1)
    ac = np.maximum(a, SCALE_MIN)
    out = np.empty(ac.size, dtype=np.float32)
    for i in range(ac.size):
        out[i] = _f32_from_fraction(Fraction(float(ac[i])) / SCALE_DEN)
    return out


def _oracle_quantize_blocks_int64(x_u16_blocks):
    """Run the exact R_oracle on (nb, 128) uint16 bf16 bit patterns.

    Returns dict with:
      codes        int8  (nb,128)      final int8 codes
      scale        f32   (nb,)         correctly-rounded float32 scale
      amax         f32   (nb,)         amax over bf16 rotated values
      rot_u16      u16   (nb,128)      bf16 rotated values (RNE bits)
      rot_f32      f32   (nb,128)      same values as float32
      quot_f32     f32   (nb,128)      float32(rot_f32 / scale) (IEEE RNE)
      n, p         int64 (nb,128)/(nb,) exact dyadic rot = n * 2**-p (diagnostic)
    """
    xb = np.asarray(x_u16_blocks, dtype=np.uint16).reshape(-1, BLOCK)
    nb = xb.shape[0]
    n, p, e_min = exact_rotated_dyadic(xb)
    rot_u16 = round_dyadic_to_bf16_u16(n, p).reshape(nb, BLOCK)
    rot_f32 = bf16_u16_to_f32(rot_u16).reshape(nb, BLOCK)
    amax = np.abs(rot_f32).max(axis=1).astype(np.float32)
    scale = exact_scale_from_amax(amax)
    quot = (rot_f32 / np.repeat(scale, BLOCK).reshape(nb, BLOCK)).astype(np.float32)
    q = np.rint(quot)
    codes = np.clip(q, -127, 127).astype(np.int8)
    return {
        'codes': codes,
        'scale': scale,
        'amax': amax,
        'rot_u16': rot_u16,
        'rot_f32': rot_f32,
        'quot_f32': quot,
        'n': n,
        'p': p,
        'e_min': e_min,
    }



def _block_shift_max(xb):
    nb = xb.shape[0]
    sign, mant, e2 = bf16_parts(xb)
    mant = mant.reshape(nb, BLOCK)
    e2 = e2.reshape(nb, BLOCK)
    nz = mant != 0
    big = np.iinfo(np.int64).max
    e_min = np.where(nz, e2, big).min(axis=1).astype(np.int64)
    e_min = np.where(~nz.any(axis=1), 0, e_min).astype(np.int64)
    shift = np.where(nz, e2 - e_min[:, None], 0)
    return shift.max(axis=1) if shift.size else np.zeros(nb, dtype=np.int64)


def _fraction_to_bf16_u16(fr):
    """Independent Fraction -> bf16 RNE bits (used by the big-int fallback path)."""
    if fr == 0:
        return 0
    neg = fr < 0
    fr = abs(fr)
    e = fr.numerator.bit_length() - fr.denominator.bit_length()
    if e >= 0:
        if fr < Fraction(2) ** e:
            e -= 1
    else:
        if fr * (Fraction(2) ** (-e)) < 1:
            e -= 1
    if e >= -126:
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


def _py_quantize_blocks(xb_sub):
    """Exact big-integer / Fraction fallback for blocks with a huge exponent spread."""
    nb = xb_sub.shape[0]
    rot_u16 = np.zeros((nb, BLOCK), dtype=np.uint16)
    for k in range(nb):
        u = np.asarray(xb_sub[k], dtype=np.uint16)
        sign, mant, e2 = bf16_parts(u)
        nz = mant != 0
        if not nz.any():
            continue
        e_min = int(e2[nz].min())
        s = [0] * BLOCK
        for i in range(BLOCK):
            if mant[i] != 0:
                v = int(mant[i]) << (int(e2[i]) - e_min)
                s[i] = -v if sign[i] else v
        h = 1
        while h < BLOCK:
            for base in range(0, BLOCK, 2 * h):
                for j in range(base, base + h):
                    a = s[j]; b = s[j + h]
                    s[j] = a + b; s[j + h] = a - b
            h *= 2
        p = HCOEFF_SHIFT - e_min
        for j in range(BLOCK):
            nn = s[j] * HCOEFF_NUM
            fr = Fraction(nn, 1 << p) if p >= 0 else Fraction(nn << (-p), 1)
            rot_u16[k, j] = np.uint16(_fraction_to_bf16_u16(fr))
    rot_f32 = bf16_u16_to_f32(rot_u16).reshape(nb, BLOCK)
    amax = np.abs(rot_f32).max(axis=1).astype(np.float32)
    scale = exact_scale_from_amax(amax)
    quot = (rot_f32 / np.repeat(scale, BLOCK).reshape(nb, BLOCK)).astype(np.float32)
    q = np.rint(quot)
    codes = np.clip(q, -127, 127).astype(np.int8)
    return {'codes': codes, 'scale': scale, 'amax': amax,
            'rot_u16': rot_u16, 'rot_f32': rot_f32, 'quot_f32': quot,
            'n': None, 'p': None, 'e_min': None}


def oracle_quantize_blocks(x_u16_blocks):
    """Public entry: exact R_oracle for (nb,128) bf16 bit patterns (int64 + big-int fallback)."""
    xb = np.asarray(x_u16_blocks, dtype=np.uint16).reshape(-1, BLOCK)
    nb = xb.shape[0]
    if nb == 0:
        return {'codes': np.zeros((0, BLOCK), np.int8), 'scale': np.zeros(0, np.float32),
                'amax': np.zeros(0, np.float32), 'rot_u16': np.zeros((0, BLOCK), np.uint16),
                'rot_f32': np.zeros((0, BLOCK), np.float32), 'quot_f32': np.zeros((0, BLOCK), np.float32),
                'n': None, 'p': None, 'e_min': None}
    sm = _block_shift_max(xb)
    fit = sm <= 29
    if fit.all():
        return _oracle_quantize_blocks_int64(xb)
    out = {}
    if fit.any():
        r1 = _oracle_quantize_blocks_int64(xb[fit])
    else:
        r1 = None
    r2 = _py_quantize_blocks(xb[~fit])
    for key, shape in (('codes', (nb, BLOCK)), ('scale', (nb,)), ('amax', (nb,)),
                       ('rot_u16', (nb, BLOCK)), ('rot_f32', (nb, BLOCK)), ('quot_f32', (nb, BLOCK))):
        a = np.empty(shape, dtype=r2[key].dtype)
        if r1 is not None:
            a[fit] = r1[key]
        a[~fit] = r2[key]
        out[key] = a
    out['n'] = None; out['p'] = None; out['e_min'] = None
    return out


def oracle_quantize_calls(x_u16_flat, Ks):
    """Apply R_oracle to a concatenated capture (flat uint16 bf16 bits + per-call K).

    Returns dict of concatenated codes (flat int8), scales (flat), rot_u16 (flat),
    per-call offsets, and block index per call.
    """
    x = np.asarray(x_u16_flat, dtype=np.uint16).reshape(-1)
    Ks = np.asarray(Ks, dtype=np.int64).reshape(-1)
    offsets = np.zeros(Ks.size + 1, dtype=np.int64)
    if Ks.size:
        offsets[1:] = np.cumsum(Ks)
    if int(offsets[-1]) != x.size:
        raise ValueError(f'flat size {x.size} != sum(K) {int(offsets[-1])}')
    blocks = x.reshape(-1, BLOCK)
    r = oracle_quantize_blocks(blocks)
    return {
        'codes': r['codes'].reshape(-1),
        'scale': r['scale'],
        'amax': r['amax'],
        'rot_u16': r['rot_u16'].reshape(-1),
        'rot_f32': r['rot_f32'].reshape(-1),
        'quot_f32': r['quot_f32'].reshape(-1),
        'offsets': offsets,
        'Ks': Ks,
        'nblocks_per_call': (Ks // BLOCK).astype(np.int64),
    }


def dequant_blocks(codes, scale):
    """Dequantised values: int8 code * block float32 scale, as float32 (contract)."""
    q = np.asarray(codes).astype(np.float32)
    s = np.asarray(scale, dtype=np.float32)
    nb = q.size // BLOCK
    return (q.reshape(nb, BLOCK) * s.reshape(nb, 1)[:, None]).reshape(-1).astype(np.float32)


if __name__ == '__main__':
    # one-block smoke test
    rng = np.random.default_rng(0)
    u = rng.integers(0, 65536, size=(1, 128), dtype=np.uint16)
    r = oracle_quantize_blocks(u)
    print('smoke codes shape', r['codes'].shape, 'scale', float(r['scale'][0]),
          'amax', float(r['amax'][0]), 'nonzero', int((r['codes'] != 0).sum()))
