#!/usr/bin/env python3
"""F03 B2: validate true-single-RNE bf16 quant on the 126-case F01 synthetic matrix.

Runs actual B2 GPU outputs (clean + audit), compares to oracle_codes /
oracle_scale / oracle_rot_u16 and reports frozen threshold checks.
"""
from __future__ import annotations
import hashlib, importlib.util, json, sys, time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import torch

ROOT = Path('/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final/analysis/f03_v16')
F = ROOT.parents[1]
F01 = F / 'analysis' / 'f01_v16'
F01REF = F / 'analysis' / 'f01_ref_v16'
sys.path.insert(0, str(F01REF))
from checks import load_thresholds, compare_quant_pair, evaluate_thresholds  # noqa: E402


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def load_so(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run_quant(mod, x, hc):
    q = torch.empty((1, x.shape[1]), dtype=torch.int8, device=x.device)
    s = torch.empty((x.shape[1] // 128,), dtype=torch.float32, device=x.device)
    mod.quantize_act_h128(x.reshape(1, -1), q, s, hc)
    return q, s


def main():
    t0 = time.time()
    man = json.loads((ROOT / 'B2_BUILD_MANIFEST.json').read_text())
    builds = {b['kind']: b for b in man['builds']}
    clean, audit = builds['clean'], builds['audit']
    b2 = load_so(clean['name'], clean['shared_library'])
    b2a = load_so(audit['name'], audit['shared_library'])
    b1man = json.loads((F01 / 'B1_BUILD_MANIFEST.json').read_text())
    b1b = {b['kind']: b for b in b1man['builds']}
    b1 = load_so(b1b['clean']['name'], b1b['clean']['shared_library'])
    from sglang.srt.models.yue2 import int8_h128 as m
    h = m.hadamard(128, device='cuda')
    hc = m._H128_COEFF

    z = np.load(F01REF / 'results/matrix_reference_outputs.npz', allow_pickle=False)
    K = z['K'].astype(int); off = z['offsets'].astype(int); xu = z['x_u16']
    names = z['names'].tolist(); cats = z['categories'].tolist()
    ncase = len(K)
    assert len(names) == ncase == len(cats) == 126 and xu.size == int(off[-1])
    ocodes = z['oracle_codes'].astype(np.int8); oscale = z['oracle_scale'].astype(np.float32)
    orot = z['oracle_rot_u16'].astype(np.uint16)

    tol, _ = load_thresholds()
    qb2 = np.empty(xu.size, dtype=np.int8); sb2 = np.empty(oscale.size, dtype=np.float32)
    rb2 = np.empty(xu.size, dtype=np.uint16)
    qb1 = np.empty(xu.size, dtype=np.int8); sb1 = np.empty(oscale.size, dtype=np.float32)
    qe = np.empty(xu.size, dtype=np.int8); se = np.empty(oscale.size, dtype=np.float32)

    audit_reset = list(b2a.b2_audit_reset())
    assert audit_reset == [0, 0, 0, 0]
    for i in range(ncase):
        k = int(K[i]); a, b = int(off[i]), int(off[i + 1])
        assert b - a == k
        x = torch.from_numpy(xu[a:b].view(np.int16)).view(torch.bfloat16).reshape(1, k).cuda()
        q1, s1 = run_quant(b2, x, hc)
        q2, s2 = run_quant(b2a, x, hc)
        assert torch.equal(q1, q2) and torch.equal(s1, s2), f'clean/audit differ at {names[i]}'
        qb2[a:b] = q1.cpu().numpy().reshape(-1)
        sb2[a // 128:b // 128] = s1.cpu().numpy()
        rot = torch.empty(k, dtype=torch.int16, device='cuda')
        qr = torch.empty((1, k), dtype=torch.int8, device='cuda')
        sr = torch.empty((k // 128,), dtype=torch.float32, device='cuda')
        b2a.b2_quantize_act_h128_rot(x, qr, sr, rot, hc)
        assert torch.equal(qr, q1) and torch.equal(sr, s1)
        rb2[a:b] = rot.cpu().numpy().view(np.uint16)
        qe1, se1 = m._quantize_activation(x, h)
        qe[a:b] = qe1.cpu().numpy().reshape(-1)
        se[a // 128:b // 128] = se1.cpu().numpy()
        qb1a, sb1a = run_quant(b1, x, hc)
        qb1[a:b] = qb1a.cpu().numpy().reshape(-1)
        sb1[a // 128:b // 128] = sb1a.cpu().numpy()
    audit_end = list(b2a.b2_audit_read())
    expected_blocks = int(xu.size // 128)
    audit_ok = audit_end == [expected_blocks, ncase, 0, 0]

    bcs = (K // 128).astype(np.int64)
    pairs = {
        'R_oracle vs B2': compare_quant_pair(ocodes, oscale, qb2, sb2, bcs),
        'R_exact vs B2': compare_quant_pair(qe, se, qb2, sb2, bcs),
        'R_oracle vs B1': compare_quant_pair(ocodes, oscale, qb1, sb1, bcs),
        'B1 vs B2': compare_quant_pair(qb1, sb1, qb2, sb2, bcs),
    }
    thr = evaluate_thresholds(pairs['R_oracle vs B2'], tol)
    thr_exact = evaluate_thresholds(pairs['R_exact vs B2'], tol)

    percase = []
    for i in range(ncase):
        a, b = int(off[i]), int(off[i + 1]); k = int(K[i]); bc = np.array([k // 128], dtype=np.int64)
        mm = compare_quant_pair(ocodes[a:b], oscale[a // 128:b // 128], qb2[a:b], sb2[a // 128:b // 128], bc)
        mx = compare_quant_pair(qe[a:b], se[a // 128:b // 128], qb2[a:b], sb2[a // 128:b // 128], bc)
        rot_ne = int((rb2[a:b] != orot[a:b]).sum())
        percase.append({
            'name': names[i], 'category': cats[i], 'K': k,
            'oracle_vs_b2': mm, 'exact_vs_b2': mx,
            'rot_u16_diff_to_oracle': rot_ne,
            'threshold_pass': all(v['pass'] for v in evaluate_thresholds(mm, tol).values()),
        })
    bycat = {}
    for cat in sorted(set(cats)):
        ii = [i for i, c in enumerate(cats) if c == cat]
        qidx = np.concatenate([np.arange(off[i], off[i + 1]) for i in ii])
        bidx = np.concatenate([np.arange(off[i] // 128, off[i + 1] // 128) for i in ii])
        met = compare_quant_pair(ocodes[qidx], oscale[bidx], qb2[qidx], sb2[bidx],
                                 np.concatenate([bcs[i:i + 1] for i in ii]))
        bycat[cat] = {'cases': len(ii), **met,
                      'rot_u16_diff_to_oracle': int((rb2[qidx] != orot[qidx]).sum())}

    rot_diff = int((rb2 != orot).sum())
    rot_mismatch_cases = [names[i] for i in range(ncase)
                          if (rb2[off[i]:off[i + 1]] != orot[off[i]:off[i + 1]]).any()]
    code_diff = int((qb2 != ocodes).sum())
    scale_diff = int((sb2.view(np.uint32) != oscale.view(np.uint32)).sum())

    out = {
        'schema': 'yue2-v16-f03-b2-synthetic-matrix/1',
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'torch': torch.__version__, 'device': torch.cuda.get_device_name(0),
        'arch': torch.cuda.get_device_properties(0).gcnArchName,
        'preregistration_sha256': sha256_file(ROOT / 'PREREGISTRATION_V16_F03_B2.json'),
        'build_manifest_sha256': sha256_file(ROOT / 'B2_BUILD_MANIFEST.json'),
        'matrix_reference_outputs_sha256': sha256_file(F01REF / 'results/matrix_reference_outputs.npz'),
        'b2_clean_so_sha256': clean['shared_library_sha256'],
        'b2_audit_so_sha256': audit['shared_library_sha256'],
        'cases': ncase, 'codes': int(xu.size), 'blocks': expected_blocks,
        'exact_equality_to_oracle': {
            'code_mismatch': code_diff,
            'scale_bit_mismatch': scale_diff,
            'rot_u16_diff_elements': rot_diff,
            'rot_u16_mismatch_cases': rot_mismatch_cases,
        },
        'pairs': pairs,
        'threshold_check_oracle_vs_b2': thr,
        'threshold_check_exact_vs_b2': thr_exact,
        'by_category': bycat,
        'per_case': percase,
        'cases_passing_all_measured_thresholds': int(sum(1 for p in percase if p['threshold_pass'])),
        'cases_failing_any_measured_threshold': [p['name'] for p in percase if not p['threshold_pass']],
        'audit': {'reset': audit_reset, 'end': audit_end,
                  'expected_quant_blocks': expected_blocks, 'expected_quant_launches': ncase,
                  'exact_dispatch_match': bool(audit_ok)},
        'elapsed_s': round(time.time() - t0, 2),
    }
    (ROOT / 'B2_SYNTHETIC_MATRIX_VERIFY.json').write_text(json.dumps(out, indent=2) + '\n')
    print(json.dumps({
        'cases': ncase, 'codes': int(xu.size), 'blocks': expected_blocks,
        'exact_equality_to_oracle': out['exact_equality_to_oracle'],
        'pairs': pairs, 'threshold_oracle': thr,
        'threshold_exact': thr_exact,
        'cases_passing': out['cases_passing_all_measured_thresholds'],
        'failing': out['cases_failing_any_measured_threshold'],
        'audit': out['audit'], 'elapsed_s': out['elapsed_s'],
    }, indent=2)[:15000], flush=True)


if __name__ == '__main__':
    main()
