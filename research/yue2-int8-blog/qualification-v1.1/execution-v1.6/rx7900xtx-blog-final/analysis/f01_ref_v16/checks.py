#!/usr/bin/env python3
"""F01 shared metric definitions and frozen-threshold checks (v1.6).

Thresholds are read verbatim from the inherited v1.4 kernel_tolerance.json (sha256
c5624b49...); they are not redefined here.  All definitions mirror the v1.5
verify_int8_activation_numerics.py conventions so numbers are comparable:
  scale_max_rel_diff      = max_b |s_ref[b]-s_test[b]| / max(s_ref[b], 1e-30)
  code_exact_agreement    = 1 - #(q_ref != q_test) / #codes
  code_max_abs_diff       = max |q_ref - q_test|
  dequant_relative_l2     = ||q_ref*s_ref - q_test*s_test||_2 / max(||q_ref*s_ref||_2, 1e-30)
                            (per activation; the reported max is the maximum over activations)
  gemv_bf16_exact_agreement = fraction of bf16 output elements equal after rounding
  gemv_relative_l2        = ||y_kernel - y_ref||_2 / max(||y_ref||_2, 1e-30) per module
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np

BLOCK = 128
DEFAULT_TOL = ('/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/'
               'qualification-v1.1/execution-v1.4/rx7900xtx-wsl2-int8-only/'
               'environment/kernel_tolerance.json')


def load_thresholds(path=DEFAULT_TOL):
    d = json.loads(Path(path).read_text())
    return d['thresholds'], d


def scale_relative_diff(scale_ref, scale_test):
    s = np.asarray(scale_ref, dtype=np.float32).reshape(-1)
    t = np.asarray(scale_test, dtype=np.float32).reshape(-1)
    den = np.maximum(np.abs(s).astype(np.float64), 1e-30)
    return float((np.abs(s.astype(np.float64) - t.astype(np.float64)) / den).max()) if s.size else 0.0


def dequant_rel_l2_per_block(q_ref, s_ref, q_test, s_test):
    """Per-128-block dequant relative L2 (reference denominator); used for synthetic single-block rows."""
    qr = np.asarray(q_ref).astype(np.float64).reshape(-1)
    qt = np.asarray(q_test).astype(np.float64).reshape(-1)
    sr = np.asarray(s_ref, dtype=np.float64).reshape(-1)
    st = np.asarray(s_test, dtype=np.float64).reshape(-1)
    dr = (qr.reshape(-1, BLOCK) * sr[:, None]).reshape(-1)
    dt = (qt.reshape(-1, BLOCK) * st[:, None]).reshape(-1)
    return float(np.linalg.norm(dr - dt) / max(np.linalg.norm(dr), 1e-30))


def dequant_rel_l2_calls(q_ref, s_ref, q_test, s_test, block_counts):
    """Per-activation dequant relative L2; block_counts = number of 128-blocks per call."""
    qr = np.asarray(q_ref).astype(np.float64).reshape(-1)
    qt = np.asarray(q_test).astype(np.float64).reshape(-1)
    sr = np.asarray(s_ref, dtype=np.float64).reshape(-1)
    st = np.asarray(s_test, dtype=np.float64).reshape(-1)
    bc = np.asarray(block_counts, dtype=np.int64)
    bo = np.concatenate([[0], np.cumsum(bc)])
    out = []
    for i in range(bc.size):
        a, b = int(bo[i]), int(bo[i + 1])
        dr = (qr[a * BLOCK:b * BLOCK].reshape(-1, BLOCK) * sr[a:b, None]).reshape(-1)
        dt = (qt[a * BLOCK:b * BLOCK].reshape(-1, BLOCK) * st[a:b, None]).reshape(-1)
        out.append(float(np.linalg.norm(dr - dt) / max(np.linalg.norm(dr), 1e-30)))
    return np.asarray(out)


def compare_quant_pair(q_ref, s_ref, q_test, s_test, block_counts, n_codes=None):
    """Return the four activation-level threshold metrics (aggregate) for one reference/test pair."""
    qr = np.asarray(q_ref).reshape(-1); qt = np.asarray(q_test).reshape(-1)
    sr = np.asarray(s_ref).reshape(-1); st = np.asarray(s_test).reshape(-1)
    n = int(qr.size if n_codes is None else n_codes)
    mm = int((qr != qt).sum())
    dq = dequant_rel_l2_calls(qr, sr, qt, st, block_counts)
    return {
        'codes': n,
        'code_mismatch': mm,
        'code_exact_agreement': 1.0 - mm / n if n else 1.0,
        'code_max_abs_diff': int(np.abs(qr.astype(np.int16) - qt.astype(np.int16)).max()) if n else 0,
        'scale_max_rel_diff': scale_relative_diff(sr, st),
        'dequant_relative_l2_max': float(dq.max()) if dq.size else 0.0,
    }


def evaluate_thresholds(metrics, thresholds):
    """Map the six activation-level frozen thresholds to PASS/FAIL; missing items -> UNMEASURED."""
    out = {}
    if 'scale_max_rel_diff' in metrics:
        out['scale_relative_diff'] = {'value': metrics['scale_max_rel_diff'],
            'threshold_le': thresholds['scale_relative_diff_max'],
            'pass': bool(metrics['scale_max_rel_diff'] <= thresholds['scale_relative_diff_max'])}
    if 'code_exact_agreement' in metrics:
        out['quant_code_exact_agreement'] = {'value': metrics['code_exact_agreement'],
            'threshold_ge': thresholds['quant_code_exact_agreement_min'],
            'pass': bool(metrics['code_exact_agreement'] >= thresholds['quant_code_exact_agreement_min'])}
    if 'code_max_abs_diff' in metrics:
        out['quant_code_max_abs_diff'] = {'value': metrics['code_max_abs_diff'],
            'threshold_le': thresholds['quant_code_max_abs_diff'],
            'pass': bool(metrics['code_max_abs_diff'] <= thresholds['quant_code_max_abs_diff'])}
    if 'dequant_relative_l2_max' in metrics:
        out['dequant_relative_l2'] = {'value': metrics['dequant_relative_l2_max'],
            'threshold_le': thresholds['dequant_relative_l2_max'],
            'pass': bool(metrics['dequant_relative_l2_max'] <= thresholds['dequant_relative_l2_max'])}
    if 'gemv_bf16_exact_agreement_min' in metrics:
        out['gemv_bf16_output_exact_agreement'] = {'value': metrics['gemv_bf16_exact_agreement_min'],
            'threshold_ge': thresholds['gemv_bf16_output_exact_agreement_min'],
            'pass': bool(metrics['gemv_bf16_exact_agreement_min'] >= thresholds['gemv_bf16_output_exact_agreement_min'])}
    if 'gemv_relative_l2_max' in metrics:
        out['gemv_relative_l2'] = {'value': metrics['gemv_relative_l2_max'],
            'threshold_le': thresholds['gemv_relative_l2_max'],
            'pass': bool(metrics['gemv_relative_l2_max'] <= thresholds['gemv_relative_l2_max'])}
    if 'forced_replay_top1_agreement' in metrics:
        out['forced_replay_top1_agreement'] = {'value': metrics['forced_replay_top1_agreement'],
            'threshold_ge': thresholds['forced_replay_rb_top1_agreement_min'],
            'pass': bool(metrics['forced_replay_top1_agreement'] >= thresholds['forced_replay_rb_top1_agreement_min'])}
    if 'forced_replay_relative_l2_max' in metrics:
        out['forced_replay_relative_l2'] = {'value': metrics['forced_replay_relative_l2_max'],
            'threshold_le': thresholds['forced_replay_rb_relative_l2_max'],
            'pass': bool(metrics['forced_replay_relative_l2_max'] <= thresholds['forced_replay_rb_relative_l2_max'])}
    return out


def gemv_blockwise_reference(xq, xs, wq, ws):
    """Exact same-quantized-input GEMV reference used by the v1.5 verify script.

    xq: int8 (K,) ; xs: f32 (K/128,) ; wq: int8 (N,K) ; ws: f32 (N,).
    Per 128-block exact integer dot, weighted by xs*ws in float64, summed over blocks,
    then bf16 rounded (single RNE from the float64 accumulator).
    Returns (y_bf16_u16 (N,), y_float64 (N,)).
    """
    xq_i = np.asarray(xq, dtype=np.int64).reshape(-1)
    wq_i = np.asarray(wq, dtype=np.int64)
    xs_f = np.asarray(xs, dtype=np.float64)
    ws_f = np.asarray(ws, dtype=np.float64)
    n, k = wq_i.shape
    nb = k // BLOCK
    acc = np.zeros(n, dtype=np.float64)
    for b in range(nb):
        sl = slice(b * BLOCK, (b + 1) * BLOCK)
        dot = (wq_i[:, sl] * xq_i[sl][None, :]).sum(axis=1).astype(np.float64)
        acc += dot * xs_f[b] * ws_f
    return acc


def gemv_metrics(y_kernel_bf16_u16, y_ref_bf16_u16):
    """Compare kernel bf16 output bits to the exact reference (same quantized inputs)."""
    a = np.asarray(y_kernel_bf16_u16, dtype=np.uint16).reshape(-1)
    b = np.asarray(y_ref_bf16_u16, dtype=np.uint16).reshape(-1)
    af = (a.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
    bf = (b.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
    agree = float((a == b).mean()) if a.size else 1.0
    rel = float(np.linalg.norm(af - bf) / max(np.linalg.norm(bf), 1e-30)) if a.size else 0.0
    return {'gemv_bf16_exact_agreement': agree, 'gemv_relative_l2': rel,
            'n_outputs': int(a.size), 'max_abs_diff': float(np.abs(af - bf).max()) if a.size else 0.0}


if __name__ == '__main__':
    tol, raw = load_thresholds()
    print(json.dumps({'thresholds': tol, 'scale_contract': raw.get('scale_contract')}, indent=1))
