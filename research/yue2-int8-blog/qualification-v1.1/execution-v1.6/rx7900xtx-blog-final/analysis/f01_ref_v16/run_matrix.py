#!/usr/bin/env python3
"""Run the F01.3 deterministic matrix: R_oracle reference outputs + R_exact/R_legacy comparisons."""
from __future__ import annotations
import hashlib, json, time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

from checks import load_thresholds, evaluate_thresholds, compare_quant_pair, dequant_rel_l2_calls
from matrix_spec import build_cases
from r_oracle import oracle_quantize_blocks
from reference_impls import r_exact_impl_torch, r_legacy_scale_only

F = Path('/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final')
OUT = F / 'analysis' / 'f01_ref_v16' / 'results'
OUT.mkdir(parents=True, exist_ok=True)
TOL_PATH = '/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.4/rx7900xtx-wsl2-int8-only/environment/kernel_tolerance.json'


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha_u16(a):
    return sha_bytes(np.asarray(a, dtype='<u2').tobytes())


def aggregate(rows):
    n = sum(r['codes'] for r in rows)
    mm = sum(r['code_mismatch'] for r in rows)
    return {
        'cases': len(rows), 'codes': n, 'code_mismatch': mm,
        'code_exact_agreement': (1.0 - mm / n) if n else 1.0,
        'code_max_abs_diff': max((r['code_max_abs_diff'] for r in rows), default=0),
        'scale_max_rel_diff': max((r['scale_max_rel_diff'] for r in rows), default=0.0),
        'dequant_relative_l2_max': max((r['dequant_relative_l2_max'] for r in rows), default=0.0),
    }


def main():
    t0 = time.time()
    tol, tolraw = load_thresholds()
    cases = build_cases()
    rows = []
    xs, cs, ss, ams, rots, names, cats, Ks, offsets = [], [], [], [], [], [], [], [], [0]
    tie_total = 0; tie_viol = 0; tie_round_up = 0; tie_round_down = 0
    for c in cases:
        x = c['x_u16']; K = c['K']; nblk = K // 128
        xb = x.reshape(-1, 128)
        o = oracle_quantize_blocks(xb)
        e = r_exact_impl_torch(xb)
        ls = r_legacy_scale_only(o['rot_f32'], o['amax'])
        m = compare_quant_pair(o['codes'].reshape(-1), o['scale'], e['codes'].reshape(-1), e['scale'],
                               np.array([nblk]), n_codes=K)
        flags = evaluate_thresholds(m, tol)
        legacy_mm = int((o['codes'] != ls['codes']).sum())
        q = o['quot_f32'].reshape(-1).astype(np.float64)
        frac = q - np.floor(q)
        tie = frac == 0.5
        tc = int(tie.sum()); tie_total += tc
        # round-half-even check on ties: floor(q)=k; even k -> k, odd k -> k+1
        if tc:
            k = np.floor(q[tie]).astype(np.int64)
            exp = np.where((k & 1) == 0, k, k + 1)
            exp = np.clip(exp, -127, 127)
            got = o['codes'].reshape(-1)[tie].astype(np.int64)
            tie_viol += int((got != exp).sum())
            tie_round_up += int((got == k + 1).sum())
            tie_round_down += int((got == k).sum())
        row = {
            'name': c['name'], 'category': c['category'], 'K': int(K), 'blocks': int(nblk), 'codes': int(K), 'note': c['note'],
            'input_sha256_u16': sha_u16(x),
            'oracle_codes_sha256': sha_bytes(o['codes'].tobytes()),
            'oracle_scale_sha256': sha_bytes(o['scale'].astype('<f4').tobytes()),
            'oracle_rot_u16_sha256': sha_u16(o['rot_u16']),
            'code_mismatch': m['code_mismatch'], 'code_exact_agreement': m['code_exact_agreement'],
            'code_max_abs_diff': m['code_max_abs_diff'], 'scale_max_rel_diff': m['scale_max_rel_diff'],
            'dequant_relative_l2_max': m['dequant_relative_l2_max'],
            'legacy_scale_counterfactual_mismatch': legacy_mm,
            'tie_elements': tc,
            'thresholds': flags,
            'all_measured_thresholds_pass': bool(all(v['pass'] for v in flags.values())),
        }
        rows.append(row)
        xs.append(x); cs.append(o['codes'].reshape(-1)); ss.append(o['scale']); ams.append(o['amax'])
        rots.append(o['rot_u16'].reshape(-1)); names.append(c['name']); cats.append(c['category'])
        Ks.append(K); offsets.append(offsets[-1] + K)

    with open(OUT / 'matrix_cases.jsonl', 'w') as fh:
        for r in rows: fh.write(json.dumps(r) + '\n')
    import csv
    cols = ['name', 'category', 'K', 'blocks', 'code_mismatch', 'code_exact_agreement', 'code_max_abs_diff',
            'scale_max_rel_diff', 'dequant_relative_l2_max', 'legacy_scale_counterfactual_mismatch',
            'tie_elements', 'all_measured_thresholds_pass']
    with open(OUT / 'matrix_cases.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=cols); w.writeheader()
        for r in rows: w.writerow({k: r[k] for k in cols})

    np.savez_compressed(OUT / 'matrix_reference_outputs.npz',
        names=np.array(names), categories=np.array(cats), K=np.array(Ks, dtype=np.int64),
        offsets=np.array(offsets, dtype=np.int64), x_u16=np.concatenate(xs),
        oracle_codes=np.concatenate(cs), oracle_scale=np.concatenate(ss),
        oracle_amax=np.concatenate(ams), oracle_rot_u16=np.concatenate(rots))

    cats_all = sorted(set(r['category'] for r in rows))
    bycat = {c: aggregate([r for r in rows if r['category'] == c]) for c in cats_all}
    agg_all = aggregate(rows)
    p = agg_all['code_mismatch'] / agg_all['codes']
    thr = {
        'scale_relative_diff_ok': agg_all['scale_max_rel_diff'] <= tol['scale_relative_diff_max'],
        'quant_code_exact_agreement_ok': agg_all['code_exact_agreement'] >= tol['quant_code_exact_agreement_min'],
        'quant_code_max_abs_diff_ok': agg_all['code_max_abs_diff'] <= tol['quant_code_max_abs_diff'],
        'dequant_relative_l2_ok': agg_all['dequant_relative_l2_max'] <= tol['dequant_relative_l2_max'],
        'gemv_bf16_output_exact_agreement_ok': 'UNMEASURED (no kernel output in this CPU matrix; needs B1/B0 capture)',
        'gemv_relative_l2_ok': 'UNMEASURED (no kernel output in this CPU matrix; needs B1/B0 capture)',
    }
    out = {
        'schema': 'yue2-v16-f01-reference-matrix/1',
        'generated_utc': datetime.now(timezone.utc).isoformat(),
        'comparison': 'reference=R_oracle (true single-RNE exact); test=R_exact v1.5 as implemented (torch fp64->bf16 via float32)',
        'thresholds_source': TOL_PATH,
        'thresholds_sha256': sha_bytes(Path(TOL_PATH).read_bytes()),
        'thresholds': tol,
        'n_cases': len(rows), 'total_codes': agg_all['codes'], 'total_blocks': int(sum(r['blocks'] for r in rows)),
        'aggregate': agg_all,
        'by_category': bycat,
        'threshold_check': thr,
        'tie_validation': {'exact_float32_half_ties': tie_total, 'round_half_even_violations': tie_viol,
                           'tied_round_up': tie_round_up, 'tied_round_down': tie_round_down},
        'cases_passing_all_measured_thresholds': int(sum(1 for r in rows if r['all_measured_thresholds_pass'])),
        'cases_failing_any_measured_threshold': int(sum(1 for r in rows if not r['all_measured_thresholds_pass'])),
        'legacy_scale_counterfactual_mismatch_total': int(sum(r['legacy_scale_counterfactual_mismatch'] for r in rows)),
        'files': {'matrix_cases_jsonl': str(OUT / 'matrix_cases.jsonl'),
                  'matrix_cases_csv': str(OUT / 'matrix_cases.csv'),
                  'matrix_reference_outputs_npz': str(OUT / 'matrix_reference_outputs.npz')},
        'unmeasured': ['GEMV metrics (needs same-quant-input kernel outputs)',
                       'forced-replay R/B metrics (E v1.5 record only: top1 0.9617382 FAIL, relL2 0.0597326 FAIL)',
                       'extension 4 requests captured inputs (never saved; only aggregate counts recorded)'],
        'elapsed_s': round(time.time() - t0, 1),
    }
    json.dump(out, open(OUT / 'matrix_summary.json', 'w'), indent=2)
    print(json.dumps({k: out[k] for k in ('n_cases', 'total_codes', 'total_blocks', 'aggregate',
                                           'threshold_check', 'tie_validation',
                                           'cases_passing_all_measured_thresholds',
                                           'cases_failing_any_measured_threshold',
                                           'legacy_scale_counterfactual_mismatch_total', 'elapsed_s')}, indent=1))
    print('by_category:')
    for c, v in bycat.items(): print(' ', c, v)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
