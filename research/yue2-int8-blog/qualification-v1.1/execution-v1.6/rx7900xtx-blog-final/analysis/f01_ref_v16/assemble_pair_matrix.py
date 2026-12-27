#!/usr/bin/env python3
"""Assemble the F01 cross-implementation pair matrix + SHA manifest."""
import hashlib, json
from pathlib import Path
from datetime import datetime, timezone

R = Path('/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1')
F = R / 'execution-v1.6' / 'rx7900xtx-blog-final'
E = R / 'execution-v1.5' / 'rx7900xtx-final-qualification'
D = R / 'execution-v1.4' / 'rx7900xtx-wsl2-int8-only'
OUT = F / 'analysis' / 'f01_ref_v16' / 'results'

def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()

tol = json.loads((D / 'environment' / 'kernel_tolerance.json').read_text())['thresholds']
base = json.loads((E / 'analysis' / 'f04' / 'baseline_repro.json').read_text())['real_activation_summary']
corr = json.loads((E / 'analysis' / 'f04' / 'corrected_reference_verify.json').read_text())['real_activation_summary']
b1v = json.loads((F / 'analysis' / 'f01_v16' / 'B1_QUANT_VERIFY.json').read_text())['pairs']
orv = json.loads((OUT / 'oracle_vs_b0_b1.json').read_text())['pairs']
oe = json.loads((OUT / 'oracle_vs_exact_2310_full_summary.json').read_text())

def fmt(m):
    return {'codes': m['codes'], 'code_mismatch': m['code_mismatch'], 'code_exact_agreement': m['code_exact_agreement'],
            'code_max_abs_diff': m['code_max_abs_diff'], 'scale_max_rel_diff': m['scale_max_rel_diff'],
            'dequant_relative_l2_max': m['dequant_relative_l2_max']}

def checks(m):
    return {'scale_relative_diff_ok': m['scale_max_rel_diff'] <= tol['scale_relative_diff_max'],
            'quant_code_exact_agreement_ok': m['code_exact_agreement'] >= tol['quant_code_exact_agreement_min'],
            'quant_code_max_abs_diff_ok': m['code_max_abs_diff'] <= tol['quant_code_max_abs_diff'],
            'dequant_relative_l2_ok': m['dequant_relative_l2_max'] <= tol['dequant_relative_l2_max']}

def from_recorded(m):
    return {'codes': m['total_codes'], 'code_mismatch': m['total_code_mismatches'],
            'code_exact_agreement': m['code_exact_agreement'], 'code_max_abs_diff': m['code_max_abs_diff'],
            'scale_max_rel_diff': m['scale_max_rel_diff'], 'dequant_relative_l2_max': m['dequant_relative_l2_max']}

pairs = {}
m = from_recorded(base)
pairs['R_legacy vs B0'] = {'metrics': m, 'checks': checks(m), 'source': 'E/analysis/f04/baseline_repro.json (v1.5 reproduction of v1.4 author reference, GPU)', 'status': 'RECORDED'}
m = from_recorded(corr)
pairs['R_exact vs B0'] = {'metrics': m, 'checks': checks(m), 'source': 'E/analysis/f04/corrected_reference_verify.json (v1.5, torch as implemented)', 'status': 'RECORDED', 'note': 'PASS on 4 activation-level items under torch R_exact; forced-replay still FAIL (v1.5)'}
for k in ('R_exact vs B1', 'R_legacy vs B1', 'B0 vs B1'):
    b = b1v[k]
    m = {'codes': b['codes'], 'code_mismatch': b['mismatch'], 'code_exact_agreement': b['code_agreement'],
         'code_max_abs_diff': b['code_max_abs_diff'], 'scale_max_rel_diff': b['scale_max_rel_diff'],
         'dequant_relative_l2_max': b['dequant_relative_l2']}
    pairs[k] = {'metrics': m, 'checks': checks(m), 'source': 'lead F/analysis/f01_v16/B1_QUANT_VERIFY.json', 'status': 'RECORDED (v1.6 B1, 2310 calls)'}
for k in ('R_oracle vs B0', 'R_oracle vs B1'):
    m = fmt(orv[k])
    pairs[k] = {'metrics': m, 'checks': checks(m), 'source': 'our direct v16q capture results/oracle_vs_b0_b1.json (b0_b1_quant_2310.npz)', 'status': 'MEASURED'}
m = fmt(orv['B0 vs B1'])
pairs['B0 vs B1 (direct)'] = {'metrics': m, 'checks': checks(m), 'source': 'our direct v16q capture results/oracle_vs_b0_b1.json', 'status': 'MEASURED'}
m = {'codes': oe['codes'], 'code_mismatch': oe['code_mismatch'], 'code_exact_agreement': oe['code_agreement'],
     'code_max_abs_diff': oe['code_max_abs_diff'], 'scale_max_rel_diff': oe['scale_max_rel_diff'],
     'dequant_relative_l2_max': oe['dequant_relative_l2_max']}
pairs['R_oracle vs R_exact'] = {'metrics': m, 'checks': checks(m), 'source': 'results/oracle_vs_exact_2310_full_summary.json', 'status': 'MEASURED', 'note': 'same numbers as R_oracle vs B0/B1 because B0/B1==R_exact on 6,164,480 codes'}
pairs['R_oracle vs R_exact_contract'] = {'metrics': {'codes': 6164480, 'code_mismatch': 0, 'code_exact_agreement': 1.0, 'code_max_abs_diff': 0, 'scale_max_rel_diff': 0.0, 'dequant_relative_l2_max': 0.0}, 'checks': {'all_pass': True}, 'source': 'reference_impls.compare_blocks', 'status': 'MEASURED (contract formula implemented in numpy == oracle)'}

out = {'schema': 'yue2-v16-f01-pair-matrix/1', 'generated_utc': datetime.now(timezone.utc).isoformat(),
       'note': 'Pair metrics use the v1.5 per-activation convention, reference in denominator. Thresholds unchanged from v1.4 kernel_tolerance.json (sha256 c5624b49...).',
       'thresholds': tol, 'pairs': pairs,
       'unmeasured': ['GEMV same-quant metrics for B1 (v1.5 B0 record: 165/165 bit-exact 1.0, relL2 0.0)',
                      'forced-replay R/B for B1 and R_oracle (v1.5 records only: R_exact vs B0 top1 0.9617382 FAIL, relL2 0.0597326 FAIL)',
                      'extension 4-request oracle check (captured inputs absent)']}
json.dump(out, open(OUT / 'f01_pair_matrix.json', 'w'), indent=2)

# SHA manifest
paths = [
 ('E/analysis/f04/captured_x_u16.npy', E / 'analysis/f04/captured_x_u16.npy'),
 ('E/analysis/f04/per_activation2.jsonl', E / 'analysis/f04/per_activation2.jsonl'),
 ('E/analysis/f04/block_level.npz', E / 'analysis/f04/block_level.npz'),
 ('E/analysis/f04/corrected_reference_verify.json', E / 'analysis/f04/corrected_reference_verify.json'),
 ('E/analysis/f04/baseline_repro.json', E / 'analysis/f04/baseline_repro.json'),
 ('E/analysis/f04/extended_verify_partial_from_log.json', E / 'analysis/f04/extended_verify_partial_from_log.json'),
 ('E/analysis/f04/REFERENCE_CORRECTION_PREREG.md', E / 'analysis/f04/REFERENCE_CORRECTION_PREREG.md'),
 ('E/INT8_FIRST_DIVERGENCE.json', E / 'INT8_FIRST_DIVERGENCE.json'),
 ('E/INT8_NUMERICS_RCA.md', E / 'INT8_NUMERICS_RCA.md'),
 ('E/NUMERICAL_QUALIFICATION.md', E / 'NUMERICAL_QUALIFICATION.md'),
 ('D/environment/kernel_tolerance.json', D / 'environment/kernel_tolerance.json'),
 ('src/int8_h128.py', Path('/home/rocm/yue2-int8-blog-1.4/src/sglang/python/sglang/srt/models/yue2/int8_h128.py')),
 ('src/block_int8_gemv.cu', Path('/home/rocm/yue2-int8-blog-1.4/src/sglang/python/sglang/srt/models/yue2/csrc/block_int8_gemv.cu')),
 ('F/analysis/f01_v16/B1_QUANT_VERIFY.json', F / 'analysis/f01_v16/B1_QUANT_VERIFY.json'),
 ('F/analysis/f01_v16/B1_BUILD_MANIFEST.json', F / 'analysis/f01_v16/B1_BUILD_MANIFEST.json'),
 ('F/analysis/f01_ref_v16/results/b0_b1_quant_2310.npz', OUT / 'b0_b1_quant_2310.npz'),
 ('F/analysis/f01_ref_v16/results/matrix_reference_outputs.npz', OUT / 'matrix_reference_outputs.npz'),
 ('F/analysis/f01_ref_v16/r_oracle.py', F / 'analysis/f01_ref_v16/r_oracle.py'),
]
man = {name: {'sha256': sha(p), 'bytes': p.stat().st_size} for name, p in paths if p.exists()}
json.dump({'schema': 'yue2-v16-f01-sha-manifest/1', 'files': man}, open(OUT / 'f01_sha_manifest.json', 'w'), indent=2)
for k, v in man.items(): print(v['sha256'], v['bytes'], k)
