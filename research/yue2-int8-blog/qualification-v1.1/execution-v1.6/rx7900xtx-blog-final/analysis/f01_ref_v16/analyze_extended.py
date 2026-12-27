#!/usr/bin/env python3
"""F01.3 extension analysis: R_oracle over 24,657,920 codes + residual localization."""
from __future__ import annotations
import hashlib, json, math, sys, time
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
import numpy as np

F = Path('/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final')
E = Path('/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.5/rx7900xtx-final-qualification')
OUT = F / 'analysis' / 'f01_ref_v16'
RES = OUT / 'results'
sys.path.insert(0, str(OUT))
import r_oracle as ro
import checks
from reference_impls import hadamard_bf16_torch

SLOTS = ['B_p031_c0', 'B_p022_c0', 'B_p120_c0', 'B_p101_c0']
LABELS = {'B_p031_c0': 'zh_short', 'B_p022_c0': 'zh_long',
          'B_p120_c0': 'en_short', 'B_p101_c0': 'en_long'}


def sha_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as fh:
        for b in iter(lambda: fh.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def load_all():
    d = {}
    for slot in SLOTS:
        c = np.load(OUT / f'extended_captured_{slot}.npz')
        q = np.load(RES / f'extended_quant_{slot}.npz')
        d[slot] = {k: c[k] for k in c.files}
        d[slot].update({k: q[k] for k in q.files})
    return d


def main():
    t0 = time.time()
    d = load_all()
    K = np.concatenate([d[s]['K'].astype(np.int64) for s in SLOTS])
    x = np.concatenate([d[s]['x_u16'] for s in SLOTS]).astype(np.uint16)
    slot_idx = np.concatenate([np.full(d[s]['K'].size, i, dtype=np.int8) for i, s in enumerate(SLOTS)])
    slot_seq = np.concatenate([np.arange(d[s]['K'].size, dtype=np.int32) for s in SLOTS])
    step = np.concatenate([d[s]['step'].astype(np.int8) for s in SLOTS])
    phase = np.concatenate([d[s]['phase'] for s in SLOTS])
    key = np.concatenate([d[s]['key'] for s in SLOTS])
    layer = np.array([int(str(k).split('.')[0]) for k in key], dtype=np.int16)
    alias = np.array([str(k).split('.')[1] for k in key])
    N = int(K.sum()); NB = N // 128
    assert N == 24657920 and NB == 192640, (N, NB)
    call_off = np.concatenate([[0], np.cumsum(K)]).astype(np.int64)
    block_off = np.concatenate([[0], np.cumsum(K // 128)]).astype(np.int64)
    bc = (K // 128).astype(np.int64)
    print('loaded', len(K), 'calls', N, 'codes', NB, 'blocks', flush=True)
    with open(RES / 'extended_per_call.jsonl', 'w') as fh:
        for i in range(K.size):
            fh.write(json.dumps({'seq_global': i, 'slot': SLOTS[int(slot_idx[i])], 'label': LABELS[SLOTS[int(slot_idx[i])]],
                                 'slot_seq': int(slot_seq[i]), 'step': int(step[i]), 'phase': str(phase[i]),
                                 'key': str(key[i]), 'layer': int(layer[i]), 'alias': str(alias[i]),
                                 'K': int(K[i]), 'offset_global': int(call_off[i]),
                                 'offset_in_slot': int(call_off[i] - call_off[np.searchsorted(slot_idx, slot_idx[i], side='left')]),
                                 'blocks': int(K[i] // 128)}) + '\n')

    # ---- R_oracle on all 24,657,920 codes (per slot) ----
    q_or = np.empty(N, dtype=np.int8); s_or = np.empty(NB, dtype=np.float32)
    a_or = np.empty(NB, dtype=np.float32); rot_or = np.empty(N, dtype=np.uint16)
    for si, slot in enumerate(SLOTS):
        a = int(call_off[np.searchsorted(slot_idx, si, side='left')])
        b = int(call_off[np.searchsorted(slot_idx, si, side='right')])
        r = ro.oracle_quantize_calls(x[a:b], d[slot]['K'])
        q_or[a:b] = r['codes'].reshape(-1); rot_or[a:b] = r['rot_u16'].reshape(-1)
        ba, bb = int(block_off[np.searchsorted(slot_idx, si, side='left')]), int(block_off[np.searchsorted(slot_idx, si, side='right')])
        s_or[ba:bb] = r['scale']; a_or[ba:bb] = r['amax']
        print('oracle slot', slot, round(time.time() - t0, 1), flush=True)
    np.savez_compressed(RES / 'extended_oracle_reference.npz', codes=q_or, scale=s_or, amax=a_or, rot_u16=rot_or)

    qe = np.concatenate([d[s]['q_exact'] for s in SLOTS]).astype(np.int8)
    se = np.concatenate([d[s]['s_exact'] for s in SLOTS]).astype(np.float32)
    ql = np.concatenate([d[s]['q_legacy'] for s in SLOTS]).astype(np.int8)
    sl = np.concatenate([d[s]['s_legacy'] for s in SLOTS]).astype(np.float32)
    q0 = np.concatenate([d[s]['q_b0'] for s in SLOTS]).astype(np.int8)
    s0 = np.concatenate([d[s]['s_b0'] for s in SLOTS]).astype(np.float32)
    q1 = np.concatenate([d[s]['q_b1'] for s in SLOTS]).astype(np.int8)
    s1 = np.concatenate([d[s]['s_b1'] for s in SLOTS]).astype(np.float32)

    tol, _ = checks.load_thresholds()
    pairs = {
        'R_exact vs B0': (qe, se, q0, s0),
        'R_exact vs B1': (qe, se, q1, s1),
        'B0 vs B1': (q0, s0, q1, s1),
        'R_oracle vs R_exact': (q_or, s_or, qe, se),
        'R_oracle vs B0': (q_or, s_or, q0, s0),
        'R_oracle vs B1': (q_or, s_or, q1, s1),
        'R_legacy vs B0': (ql, sl, q0, s0),
        'R_legacy vs B1': (ql, sl, q1, s1),
    }
    pair_out = {}
    per_call_deq = {}
    for name, (qr, sr, qt, st) in pairs.items():
        m = checks.compare_quant_pair(qr, sr, qt, st, bc)
        m['thresholds'] = checks.evaluate_thresholds(m, tol)
        pair_out[name] = m
        dq = checks.dequant_rel_l2_calls(qr, sr, qt, st, bc)
        per_call_deq[name] = dq
        j = int(np.argmax(dq))
        # scale worst block -> call
        srel = np.abs(sr.astype(np.float64) - st.astype(np.float64)) / np.maximum(sr.astype(np.float64), 1e-30)
        jb = int(np.argmax(srel)); ci = int(np.searchsorted(block_off[1:], jb, side='right'))
        m['worst_call'] = {'seq_global': j, 'slot': str(SLOTS[int(slot_idx[j])]), 'key': str(key[j]), 'phase': str(phase[j]),
                           'layer': int(layer[j]), 'alias': str(alias[j]), 'K': int(K[j]), 'dequant_relative_l2': float(dq[j])}
        m['worst_scale_block'] = {'block': jb, 'seq_global': ci, 'slot': str(SLOTS[int(slot_idx[ci])]),
                                 'key': str(key[ci]), 'phase': str(phase[ci]), 'block_in_call': int(jb - block_off[ci]),
                                 'scale_rel_diff': float(srel[jb]), 'scale_ref': float(sr[jb]), 'scale_test': float(st[jb])}
        print(name, {k: m[k] for k in ('code_mismatch', 'code_exact_agreement', 'code_max_abs_diff',
                                        'scale_max_rel_diff', 'dequant_relative_l2_max')}, flush=True)

    # per-slot mismatch counts for key pairs
    slot_code = np.repeat(slot_idx, K)
    slot_bounds = [int(v) for v in np.searchsorted(slot_code, np.arange(5))]
    per_slot = {}
    for name in ('R_exact vs B0', 'R_exact vs B1', 'B0 vs B1', 'R_oracle vs R_exact', 'R_oracle vs B0', 'R_oracle vs B1'):
        qr, sr, qt, st = pairs[name]
        mm = (qr != qt)
        per_slot[name] = {SLOTS[i]: int(mm[slot_bounds[i]:slot_bounds[i + 1]].sum()) for i in range(4)}
    pair_out['per_slot_mismatch'] = per_slot

    # ---- v1.5 recorded partial check ----
    v15 = json.loads((E / 'analysis' / 'f04' / 'extended_verify_partial_from_log.json').read_text())
    rec = {t['slot']: t for t in v15['trajectories']}
    v15check = {}
    for slot in SLOTS:
        qr = qe[slot_bounds[SLOTS.index(slot)]:slot_bounds[SLOTS.index(slot) + 1]]
        q0s = q0[slot_bounds[SLOTS.index(slot)]:slot_bounds[SLOTS.index(slot) + 1]]
        v15check[slot] = {'recorded_corrected_mismatch': rec[slot]['corrected_code_mismatch'],
                          'our_exact_vs_b0_mismatch': int((qr != q0s).sum()),
                          'recorded_old_mismatch': rec[slot]['old_code_mismatch'],
                          'our_legacy_vs_b0_mismatch': int((ql[slot_bounds[SLOTS.index(slot)]:slot_bounds[SLOTS.index(slot) + 1]] != q0s).sum())}
        v15check[slot]['matches'] = (v15check[slot]['recorded_corrected_mismatch'] == v15check[slot]['our_exact_vs_b0_mismatch']
                                     and v15check[slot]['recorded_old_mismatch'] == v15check[slot]['our_legacy_vs_b0_mismatch'])

    # ---- residual localization: R_exact vs B0 ----
    mm = np.flatnonzero(qe != q0)
    residual = {'mismatch_total': int(mm.size), 'per_slot': per_slot['R_exact vs B0'], 'elements': []}
    if mm.size:
        h = hadamard_bf16_torch()
        for gi in mm[:20]:
            gi = int(gi); ci = int(np.searchsorted(call_off[1:], gi, side='right'))
            bi = gi // 128; ch = gi % 128
            blk = x[bi * 128:(bi + 1) * 128].reshape(1, 128)
            n, p, emin = ro.exact_rotated_dyadic(blk)
            n = n.reshape(-1); p = int(p[0])
            rot_u16_or = int(ro.round_dyadic_to_bf16_u16(n, np.array([p]))[ch])
            # R_exact intermediates (torch fp64 -> bfloat16 as implemented)
            import torch
            xt = torch.from_numpy(blk.copy()).view(torch.bfloat16)
            rot64 = (xt.to(torch.float64) @ h.to(torch.float64)).reshape(-1)
            rot_ex = rot64.to(torch.bfloat16)
            rot_ex_u16 = int(rot_ex.view(torch.int16).numpy().view(np.uint16)[ch])
            rb = rot_ex.float().reshape(-1); amax_ex = float(rb.abs().max())
            scale_ex = float((torch.tensor(amax_ex, dtype=torch.float64) / 127.0).float())
            quot_ex = float((rb[ch] / torch.tensor(scale_ex, dtype=torch.float32)).item())
            exact_val = Fraction(int(n[ch]), 1 << p)
            orot_f = float(ro.bf16_u16_to_f32(np.uint16(rot_u16_or)))
            exrot_f = float(ro.bf16_u16_to_f32(np.uint16(rot_ex_u16)))
            mid = (orot_f + exrot_f) / 2.0
            q_or_block = ro.oracle_quantize_blocks(blk)['codes'].reshape(-1)
            e = {'global_index': gi, 'slot': SLOTS[int(slot_idx[ci])], 'label': LABELS[SLOTS[int(slot_idx[ci])]],
                 'slot_seq': int(slot_seq[ci]), 'step': int(step[ci]), 'phase': str(phase[ci]), 'key': str(key[ci]),
                 'layer': int(layer[ci]), 'alias': str(alias[ci]), 'K': int(K[ci]),
                 'call_flat_index': int(gi - call_off[ci]), 'block': bi, 'block_in_call': int(bi - block_off[ci]),
                 'channel_in_block': ch,
                 'ref_code_R_exact': int(qe[gi]), 'actual_code_B0': int(q0[gi]), 'code_B1': int(q1[gi]),
                 'oracle_code': int(q_or[gi]),
                 'oracle_agrees_with': ('R_exact' if q_or[gi] == qe[gi] else ('B0' if q_or[gi] == q0[gi] else 'neither')),
                 'B1_equals_R_exact': bool(q1[gi] == qe[gi]), 'B1_equals_B0': bool(q1[gi] == q0[gi]),
                 'input_block_u16': [int(v) for v in blk.reshape(-1)],
                 'exact_rot_rational': str(exact_val), 'exact_rot_float': float(exact_val),
                 'rot_bf16_oracle_u16': rot_u16_or, 'rot_bf16_oracle': orot_f,
                 'rot_bf16_R_exact_u16': rot_ex_u16, 'rot_bf16_R_exact': exrot_f,
                 'rot_fp64_value': float(rot64[ch]), 'bf16_midpoint': mid, 'exact_minus_midpoint': float(exact_val - Fraction(mid)),
                 'float32_exact_equals_midpoint': bool(np.float32(float(exact_val)) == np.float32(mid)),
                 'amax_R_exact': amax_ex, 'scale_R_exact': scale_ex, 'quot_R_exact': quot_ex,
                 'scale_B0': float(s0[bi]), 'scale_B1': float(s1[bi]), 'scale_oracle': float(s_or[bi]),
                 'amax_oracle': float(a_or[bi]),
                 'rot_equal_oracle_vs_R_exact': bool(rot_u16_or == rot_ex_u16),
                 'scale_equal_R_exact_vs_B0': bool(se[bi] == s0[bi])}
            residual['elements'].append(e)
        residual['element_0'] = residual['elements'][0] if residual['elements'] else None
        # dump block for repro
        if mm.size:
            np.save(OUT / 'repro' / 'extended_residual_block_u16.npy', x[mm[0] // 128 * 128:(mm[0] // 128 + 1) * 128].reshape(-1))

    # ---- oracle-vs-exact mismatch details (all) ----
    mox = np.flatnonzero(q_or != qe)
    ox = {'total': int(mox.size), 'per_slot': per_slot['R_oracle vs R_exact'], 'elements': []}
    for gi in mox[:400]:
        gi = int(gi); ci = int(np.searchsorted(call_off[1:], gi, side='right'))
        ox['elements'].append({'global_index': gi, 'slot': SLOTS[int(slot_idx[ci])], 'phase': str(phase[ci]),
                               'step': int(step[ci]), 'key': str(key[ci]), 'layer': int(layer[ci]),
                               'alias': str(alias[ci]), 'call_flat_index': int(gi - call_off[ci]),
                               'block': gi // 128, 'channel_in_block': gi % 128,
                               'oracle_code': int(q_or[gi]), 'R_exact_code': int(qe[gi]),
                               'B0_code': int(q0[gi]), 'B1_code': int(q1[gi])})

    out = {
        'schema': 'yue2-v16-f01-extended-capture-results/1',
        'generated_utc': datetime.now(timezone.utc).isoformat(),
        'capture': {'slots': SLOTS, 'labels': LABELS, 'calls': int(K.size), 'codes': N, 'blocks': NB,
                    'phase_counts': {str(p): int((phase == p).sum()) for p in ('abc', 'transition', 'semantic')},
                    'step_counts': [int(v) for v in np.bincount(step, minlength=14)]},
        'v15_partial_validation': v15check,
        'pair_results': pair_out,
        'residual_R_exact_vs_B0': residual,
        'oracle_vs_exact_mismatch': ox,
        'files': {
            'extended_captured_slots': [str(OUT / f'extended_captured_{s}.npz') for s in SLOTS],
            'extended_quant_slots': [str(RES / f'extended_quant_{s}.npz') for s in SLOTS],
            'extended_oracle_reference': str(RES / 'extended_oracle_reference.npz'),
        },
        'hashes': {**{f'extended_captured_{s}.npz': sha_file(OUT / f'extended_captured_{s}.npz') for s in SLOTS}, **{f'extended_quant_{s}.npz': sha_file(RES / f'extended_quant_{s}.npz') for s in SLOTS}, 'extended_oracle_reference.npz': sha_file(RES / 'extended_oracle_reference.npz'), 'extended_capture_gpu_summary.json': sha_file(RES / 'extended_capture_gpu_summary.json')},
        'elapsed_s': round(time.time() - t0, 1),
    }
    json.dump(out, open(RES / 'extended_capture_results.json', 'w'), indent=2)
    print('wrote extended_capture_results.json', flush=True)
    print('residual mismatch total', residual['mismatch_total'], 'per slot', residual['per_slot'])
    if residual['elements']:
        e = residual['elements'][0]
        print(json.dumps({k: e[k] for k in ('slot','phase','step','key','layer','alias','block_in_call','channel_in_block',
                                              'ref_code_R_exact','actual_code_B0','code_B1','oracle_code','oracle_agrees_with',
                                              'B1_equals_R_exact','scale_R_exact','scale_B0','scale_B1')}, indent=1))
    print('oracle vs exact mismatch total', ox['total'], ox['per_slot'])
    print('elapsed', round(time.time() - t0, 1))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
