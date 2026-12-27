#!/usr/bin/env python3
"""F01 independent reference formulas: R_exact (contract + as-implemented) and R_legacy.

Three distinct semantics are kept separate on purpose:
  R_oracle        r_oracle.py  : exact integer Hadamard, true single RNE bf16 (mathematical contract)
  R_exact_contract             : the v1.5 prereg formula implemented in numpy float64 + direct single RNE;
                                 equals R_oracle on this data (fp64 matmul is exact for these inputs)
  R_exact_impl                 : what v1.5 actually ran: torch float64 matmul, then .to(torch.bfloat16),
                                 which goes float64 -> float32 -> bf16 (double rounding; 64 values differ)
  R_legacy                     : v1.4 author path: bf16 matmul rotation + scalar amax/127 lowered to
                                 amax * float32(1/127); here the CPU bf16 matmul is an approximation of
                                 the GPU hipBLAS order (recorded GPU numbers are cited separately).
"""
from __future__ import annotations
import math
import numpy as np
import torch

from r_oracle import (
    BLOCK, HCOEFF_NUM, HCOEFF_SHIFT, bf16_u16_to_f32, oracle_quantize_blocks,
    _f64_magnitude_to_bf16_u16, SCALE_MIN,
)

_H_TORCH = None


def hadamard_bf16_torch():
    global _H_TORCH
    if _H_TORCH is None:
        h = torch.ones((1, 1), dtype=torch.float32)
        while h.shape[0] < BLOCK:
            h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
        _H_TORCH = (h / math.sqrt(BLOCK)).to(torch.bfloat16)
    return _H_TORCH


def _u16_to_torch_bf16(x_u16_blocks):
    x = np.asarray(x_u16_blocks, dtype=np.uint16).reshape(-1, BLOCK)
    return torch.from_numpy(x.view(np.int16).copy()).view(torch.bfloat16)


def _torch_bf16_to_u16(t):
    return t.reshape(-1).view(torch.int16).numpy().view(np.uint16).reshape(-1, BLOCK)


def _u16_from_f64_signed(v):
    v = np.asarray(v, dtype=np.float64).reshape(-1)
    out = _f64_magnitude_to_bf16_u16(np.abs(v))
    out |= ((v < 0).astype(np.uint16) << 15)
    return out


def r_exact_contract_numpy(x_u16_blocks):
    """v1.5 prereg formula: fp64 matmul + direct single RNE; independent numpy implementation."""
    xb = np.asarray(x_u16_blocks, dtype=np.uint16).reshape(-1, BLOCK)
    nb = xb.shape[0]
    h = hadamard_bf16_torch().to(torch.float64).numpy()  # +-181/2048 exact in float64
    x64 = bf16_u16_to_f32(xb).astype(np.float64)
    rot64 = x64 @ h
    rot_u16 = _u16_from_f64_signed(rot64).reshape(nb, BLOCK)
    rot_f32 = bf16_u16_to_f32(rot_u16).reshape(nb, BLOCK)
    amax = np.abs(rot_f32).max(axis=1).astype(np.float32)
    ac = np.maximum(amax, SCALE_MIN).astype(np.float64)
    scale = (ac / 127.0).astype(np.float32)
    quot = (rot_f32 / np.repeat(scale, BLOCK).reshape(nb, BLOCK)).astype(np.float32)
    codes = np.clip(np.rint(quot), -127, 127).astype(np.int8)
    return {'codes': codes, 'scale': scale, 'amax': amax, 'rot_u16': rot_u16, 'quot_f32': quot}


def r_exact_impl_torch(x_u16_blocks):
    """v1.5 as-implemented: torch float64 matmul -> .to(torch.bfloat16) [f64->f32->bf16] -> ..."""
    xb = np.asarray(x_u16_blocks, dtype=np.uint16).reshape(-1, BLOCK)
    nb = xb.shape[0]
    t = _u16_to_torch_bf16(xb)
    h = hadamard_bf16_torch()
    rot64 = (t.to(torch.float64) @ h.to(torch.float64))
    rot = rot64.to(torch.bfloat16)
    rot_u16 = _torch_bf16_to_u16(rot)
    rb = rot.float().reshape(-1, BLOCK)
    amax = rb.abs().amax(dim=1).to(torch.float32)
    scale = (amax.clamp_min(1e-8).to(torch.float64) / 127.0).float()
    quot = rb / scale.repeat_interleave(BLOCK).reshape(-1, BLOCK)
    codes = torch.round(quot).clamp(-127, 127).to(torch.int8).numpy()
    return {'codes': codes, 'scale': scale.numpy(), 'amax': amax.numpy(),
            'rot_u16': rot_u16, 'quot_f32': quot.numpy()}


def r_legacy_torch_cpu(x_u16_blocks):
    """v1.4 author path on CPU: bf16 matmul rotation + scalar amax/127 -> reciprocal multiply.

    NOTE: CPU bf16 matmul accumulation order is only an approximation of the GPU hipBLAS
    order; the recorded GPU R_legacy numbers (668 code mismatches vs B0) remain the authority.
    """
    xb = np.asarray(x_u16_blocks, dtype=np.uint16).reshape(-1, BLOCK)
    nb = xb.shape[0]
    t = _u16_to_torch_bf16(xb)
    h = hadamard_bf16_torch()
    rot = (t @ h).to(torch.bfloat16)
    rot_u16 = _torch_bf16_to_u16(rot)
    rb = rot.float().reshape(-1, BLOCK)
    amax = rb.abs().amax(dim=1).to(torch.float32)
    # torch scalar division amax.clamp_min(1e-8)/127 lowers to amax * float32(1/127)
    scale = (amax.clamp_min(1e-8) * torch.tensor(np.float32(1.0 / 127.0))).float()
    quot = rb / scale.repeat_interleave(BLOCK).reshape(-1, BLOCK)
    codes = torch.round(quot).clamp(-127, 127).to(torch.int8).numpy()
    return {'codes': codes, 'scale': scale.numpy(), 'amax': amax.numpy(),
            'rot_u16': rot_u16, 'quot_f32': quot.numpy()}


def r_legacy_scale_only(rot_f32, amax):
    """Counterfactual: oracle rotation, legacy reciprocal scale (no matmul-order ambiguity)."""
    rot_f32 = np.asarray(rot_f32, dtype=np.float32).reshape(-1, BLOCK)
    amax = np.asarray(amax, dtype=np.float32).reshape(-1)
    scale = np.maximum(amax, SCALE_MIN).astype(np.float32) * np.float32(1.0 / 127.0)
    quot = (rot_f32 / np.repeat(scale, BLOCK).reshape(-1, BLOCK)).astype(np.float32)
    codes = np.clip(np.rint(quot), -127, 127).astype(np.int8)
    return {'codes': codes, 'scale': scale.astype(np.float32), 'quot_f32': quot}


def compare_blocks(x_u16_blocks):
    """All pairwise code mismatches for the semantics above on the same blocks (oracle denominator)."""
    xb = np.asarray(x_u16_blocks, dtype=np.uint16).reshape(-1, BLOCK)
    o = oracle_quantize_blocks(xb)
    c = r_exact_contract_numpy(xb)
    e = r_exact_impl_torch(xb)
    ls = r_legacy_scale_only(o['rot_f32'], o['amax'])
    out = {'oracle_vs_contract_mismatch': int((o['codes'] != c['codes']).sum()),
           'oracle_vs_contract_rot_diff': int((o['rot_u16'] != c['rot_u16']).sum()),
           'oracle_vs_exact_impl_mismatch': int((o['codes'] != e['codes']).sum()),
           'oracle_vs_exact_impl_rot_diff': int((o['rot_u16'] != e['rot_u16']).sum()),
           'oracle_vs_legacy_scale_mismatch': int((o['codes'] != ls['codes']).sum())}
    return out


if __name__ == '__main__':
    import sys
    p = sys.argv[1] if len(sys.argv) > 1 else '/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.5/rx7900xtx-final-qualification/analysis/f04/captured_x_u16.npy'
    x = np.load(p).reshape(-1, BLOCK)
    print(compare_blocks(x))
