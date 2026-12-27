#!/usr/bin/env python3
"""F01 R_oracle convenience API for lead B1/B2 comparisons (bf16 uint16 bits in).

Typical use (CPU only, no GPU, no torch needed):
    import sys; sys.path.insert(0, '<F>/analysis/f01_ref_v16')
    from oracle_api import oracle_on_capture, compare_quant_candidate
    res = oracle_on_capture()          # 2310 calls / 6,164,480 codes
    out = compare_quant_candidate(q_candidate_flat_int8, scale_candidate_f32, res)
    print(out['thresholds'])

Or, for arbitrary blocks:
    from r_oracle import oracle_quantize_blocks, oracle_quantize_calls
    out = oracle_quantize_blocks(x_u16.reshape(-1, 128))
    # out: codes int8 (nb,128), scale f32 (nb,), amax, rot_u16, rot_f32, quot_f32

Input x is ALWAYS the raw bf16 bit pattern as uint16 (same as captured_x_u16.npy):
    x_u16 = x_bf16_tensor.detach().cpu().contiguous().view(torch.int16).numpy().view(np.uint16)
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np

from r_oracle import oracle_quantize_blocks, oracle_quantize_calls, bf16_u16_to_f32
from checks import (load_thresholds, compare_quant_pair, evaluate_thresholds,
                    dequant_rel_l2_calls, scale_relative_diff)

F = Path('/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final')
E = Path('/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.5/rx7900xtx-final-qualification')


def torch_bf16_to_u16(t):
    """torch bf16 tensor -> flat uint16 numpy bit pattern (no numeric conversion)."""
    return t.detach().cpu().contiguous().view(torch_int16_dummy()).numpy().view(np.uint16).reshape(-1)


def torch_int16_dummy():
    import torch
    return torch.int16


def load_capture(capture_path=None, per_activation_path=None):
    """Load the v1.5 2310-call capture: flat uint16 bf16 bits + per-call K/offsets metadata."""
    cp = Path(capture_path) if capture_path else E / 'analysis' / 'f04' / 'captured_x_u16.npy'
    pp = Path(per_activation_path) if per_activation_path else E / 'analysis' / 'f04' / 'per_activation2.jsonl'
    x = np.load(cp).astype(np.uint16).reshape(-1)
    rows = [json.loads(l) for l in open(pp)]
    Ks = np.array([int(r['K']) for r in rows], dtype=np.int64)
    return x, Ks, rows


def oracle_on_capture(capture_path=None, per_activation_path=None):
    """R_oracle on the 2310 captured activations -> dict of flat codes/scale/rot + metadata."""
    x, Ks, rows = load_capture(capture_path, per_activation_path)
    r = oracle_quantize_calls(x, Ks)
    r['rows'] = rows
    r['Ks'] = Ks
    return r


def compare_quant_candidate(q_candidate_flat, scale_candidate_flat, oracle_result):
    """Compare candidate activation quantisation to R_oracle with the frozen thresholds.

    q: flat int8 (6,164,480 ordered by per_activation2 offset); scale: f32 (48,160 blocks).
    Returns the 4 activation-level threshold metrics + PASS/FAIL flags.
    """
    Ks = np.asarray(oracle_result['Ks'], dtype=np.int64)
    bc = Ks // 128
    tol, _ = load_thresholds()
    m = compare_quant_pair(oracle_result['codes'].reshape(-1), oracle_result['scale'],
                           np.asarray(q_candidate_flat).reshape(-1),
                           np.asarray(scale_candidate_flat).reshape(-1), bc)
    m['thresholds'] = evaluate_thresholds(m, tol)
    return m


if __name__ == '__main__':
    r = oracle_on_capture()
    print('oracle returned', r['codes'].size, 'codes;', r['scale'].size, 'blocks')
