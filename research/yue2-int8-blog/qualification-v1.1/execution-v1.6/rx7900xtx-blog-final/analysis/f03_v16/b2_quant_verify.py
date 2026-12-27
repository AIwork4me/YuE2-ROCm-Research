#!/usr/bin/env python3
"""F03 B2: validate true-single-RNE bf16 activation quant on the 2310 captured calls.

Compares actual B2 GPU outputs (clean + audit extension) against
R_oracle (F01 exact independent reference, saved oracle_2310_reference.npz),
R_exact (v1.5 torch fp64 path), B1 and B0; checks rotated bf16 bits exactly.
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
    for b in (clean, audit):
        assert sha256_file(Path(b['shared_library'])) == b['shared_library_sha256'], 'B2 so sha changed'
    b2 = load_so(clean['name'], clean['shared_library'])
    b2a = load_so(audit['name'], audit['shared_library'])
    b1man = json.loads((F01 / 'B1_BUILD_MANIFEST.json').read_text())
    b1b = {b['kind']: b for b in b1man['builds']}
    b1 = load_so(b1b['clean']['name'], b1b['clean']['shared_library'])

    from sglang.srt.models.yue2 import int8_h128 as m
    b0 = m._module()
    h = m.hadamard(128, device='cuda')
    hc = m._H128_COEFF
    assert 'b2' in b2.__name__ and Path(b2.__file__).resolve() == Path(clean['shared_library']).resolve()
    assert Path(b0.__file__).resolve() != Path(b2.__file__).resolve()
    b2_audit_name = b2a.__name__

    u = np.load(F / 'analysis/f04/captured_x_u16.npy').astype(np.uint16).reshape(-1)
    rows = [json.loads(l) for l in (F / 'analysis/f04/per_activation2.jsonl').open()]
    Ks = np.array([int(r['K']) for r in rows], dtype=np.int64)
    bc = Ks // 128
    offsets = np.zeros(len(rows) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(Ks)
    assert int(offsets[-1]) == u.size
    for i, r in enumerate(rows):
        assert int(r['offset']) == int(offsets[i])
    oracle = np.load(F01REF / 'results/oracle_2310_reference.npz', allow_pickle=False)
    assert np.array_equal(oracle['Ks'].astype(np.int64), Ks)
    assert np.array_equal(oracle['offsets'].astype(np.int64), offsets)
    ocodes = oracle['codes'].reshape(-1).astype(np.int8)
    oscale = oracle['scale'].astype(np.float32)
    orot = oracle['rot_u16'].reshape(-1).astype(np.uint16)
    n = int(u.size)
    print('rows', len(rows), 'codes', n, 'blocks', len(oscale), flush=True)

    xall = torch.from_numpy(u.view(np.int16)).view(torch.bfloat16).reshape(-1).cuda()
    qb2 = np.empty(n, dtype=np.int8); sb2 = np.empty(len(oscale), dtype=np.float32)
    qb1 = np.empty(n, dtype=np.int8); sb1 = np.empty(len(oscale), dtype=np.float32)
    qe = np.empty(n, dtype=np.int8); se = np.empty(len(oscale), dtype=np.float32)
    qb0 = np.empty(n, dtype=np.int8); sb0 = np.empty(len(oscale), dtype=np.float32)
    rb2 = np.empty(n, dtype=np.uint16)

    audit_reset = list(b2a.b2_audit_reset())
    assert audit_reset == [0, 0, 0, 0]
    audit_vs_clean_mismatch = 0
    audit_vs_clean_scale = 0.0
    for i, r in enumerate(rows):
        off = int(offsets[i]); K = int(Ks[i])
        x = xall[off:off + K].reshape(1, K).contiguous()
        q1, s1 = run_quant(b2, x, hc)
        q2, s2 = run_quant(b2a, x, hc)
        qb2[off:off + K] = q1.cpu().numpy().reshape(-1)
        sb2[offsets[i] // 128: offsets[i] // 128 + K // 128] = s1.cpu().numpy()
        if not torch.equal(q2, q1) or not torch.equal(s2, s1):
            audit_vs_clean_mismatch += int((q2 != q1).sum())
            audit_vs_clean_scale = max(audit_vs_clean_scale, float((s2 - s1).abs().max()))
        # exact rotated bf16 bits from the audit build (same kernel + rot output)
        rot = torch.empty(K, dtype=torch.int16, device='cuda')
        qr = torch.empty((1, K), dtype=torch.int8, device='cuda')
        sr = torch.empty((K // 128,), dtype=torch.float32, device='cuda')
        b2a.b2_quantize_act_h128_rot(x, qr, sr, rot, hc)
        assert torch.equal(qr, q1) and torch.equal(sr, s1)
        rb2[off:off + K] = rot.cpu().numpy().view(np.uint16)
        # reference paths
        qee, see = m._quantize_activation(x, h)
        qe[off:off + K] = qee.cpu().numpy().reshape(-1)
        se[offsets[i] // 128: offsets[i] // 128 + K // 128] = see.cpu().numpy()
        q1b, s1b = run_quant(b1, x, hc)
        qb1[off:off + K] = q1b.cpu().numpy().reshape(-1)
        sb1[offsets[i] // 128: offsets[i] // 128 + K // 128] = s1b.cpu().numpy()
        q0b, s0b = run_quant(b0, x, hc)
        qb0[off:off + K] = q0b.cpu().numpy().reshape(-1)
        sb0[offsets[i] // 128: offsets[i] // 128 + K // 128] = s0b.cpu().numpy()
        if i % 500 == 0:
            print('row', i, 'elapsed', round(time.time() - t0, 1), flush=True)

    audit_end = list(b2a.b2_audit_read())
    expected_blocks = int(bc.sum())
    audit_ok = (audit_end == [expected_blocks, len(rows), 0, 0])

    arrays = {
        'R_oracle': (ocodes, oscale), 'R_exact': (qe, se), 'B1': (qb1, sb1), 'B0': (qb0, sb0), 'B2': (qb2, sb2),
    }
    pairs = [('R_oracle', 'B2'), ('R_exact', 'B2'), ('R_oracle', 'B1'), ('R_exact', 'B1'),
             ('B1', 'B2'), ('B0', 'B2'), ('R_oracle', 'R_exact'), ('B0', 'B1')]
    tol, _ = load_thresholds()
    metrics = {}
    for a, b in pairs:
        key = f'{a} vs {b}'
        met = compare_quant_pair(arrays[a][0], arrays[a][1], arrays[b][0], arrays[b][1], bc)
        metrics[key] = met
    thr = {}
    for k in ('R_oracle vs B2', 'R_exact vs B2', 'R_oracle vs B1', 'R_exact vs B1'):
        thr[k] = evaluate_thresholds(metrics[k], tol)

    # by phase for the primary (oracle vs B2) and vs exact
    phases = np.array([r.get('phase', '?') for r in rows])
    by_phase = {}
    for ph in ['abc', 'transition', 'semantic']:
        sel = phases == ph
        if not sel.any():
            continue
        bcs = bc[sel]
        d = {}
        for key, (a, b) in {'R_oracle vs B2': ('R_oracle', 'B2'), 'R_exact vs B2': ('R_exact', 'B2')}.items():
            qa = np.concatenate([arrays[a][0][offsets[i]:offsets[i + 1]] for i in np.flatnonzero(sel)])
            qb = np.concatenate([arrays[b][0][offsets[i]:offsets[i + 1]] for i in np.flatnonzero(sel)])
            sa = np.concatenate([arrays[a][1][offsets[i] // 128:offsets[i + 1] // 128] for i in np.flatnonzero(sel)])
            sb = np.concatenate([arrays[b][1][offsets[i] // 128:offsets[i + 1] // 128] for i in np.flatnonzero(sel)])
            d[key] = compare_quant_pair(qa, sa, qb, sb, bcs)
        by_phase[ph] = d

    rot_diff = int((rb2 != orot).sum())
    rot_diff_blocks = int((rb2.reshape(-1, 128) != orot.reshape(-1, 128)).any(axis=1).sum())
    rot_diff_calls = sorted(set(int(i) for i in np.flatnonzero(
        [(rb2[offsets[i]:offsets[i + 1]] != orot[offsets[i]:offsets[i + 1]]).any() for i in range(len(rows))])))
    rot_sample = []
    if rot_diff:
        idx = np.flatnonzero(rb2 != orot)[:50]
        for ii in idx.tolist():
            rot_sample.append({'flat_index': int(ii), 'oracle_rot_u16': int(orot[ii]), 'b2_rot_u16': int(rb2[ii])})

    # mismatch samples for exact vs B2
    ex_mism = np.flatnonzero(qe != qb2)
    ex_detail = []
    for ii in ex_mism[:100].tolist():
        ci = int(np.searchsorted(offsets, ii, side='right') - 1)
        bi = ii // 128
        ex_detail.append({'seq': ci, 'key': rows[ci].get('key'), 'layer': rows[ci].get('layer'),
                          'alias': rows[ci].get('alias'), 'phase': rows[ci].get('phase'),
                          'flat_index': int(ii), 'block': int(bi),
                          'exact_code': int(qe[ii]), 'b2_code': int(qb2[ii]),
                          'exact_scale': float(se[bi]), 'b2_scale': float(sb2[bi])})
    ex_calls = sorted(set(int(np.searchsorted(offsets, int(ii), side='right') - 1) for ii in ex_mism.tolist()))
    ex_blocks = sorted(set(int(ii) // 128 for ii in ex_mism.tolist()))

    out = {
        'schema': 'yue2-v16-f03-b2-quant-verify/1',
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'torch': torch.__version__, 'device': torch.cuda.get_device_name(0),
        'arch': torch.cuda.get_device_properties(0).gcnArchName,
        'preregistration': str(ROOT / 'PREREGISTRATION_V16_F03_B2.json'),
        'preregistration_sha256': sha256_file(ROOT / 'PREREGISTRATION_V16_F03_B2.json'),
        'build_manifest_sha256': sha256_file(ROOT / 'B2_BUILD_MANIFEST.json'),
        'extensions': {
            'b2_clean_name': clean['name'], 'b2_clean_so': clean['shared_library'],
            'b2_clean_so_sha256': clean['shared_library_sha256'], 'b2_clean_source_sha256': clean['source_sha256'],
            'b2_audit_name': audit['name'], 'b2_audit_so': audit['shared_library'],
            'b2_audit_so_sha256': audit['shared_library_sha256'], 'b2_audit_source_sha256': audit['source_sha256'],
            'b1_clean_name': b1b['clean']['name'], 'b1_clean_so_sha256': b1b['clean']['shared_library_sha256'],
            'b0_so': str(Path(b0.__file__).resolve()), 'b0_so_sha256': sha256_file(Path(b0.__file__).resolve()),
        },
        'inputs': {
            'captured_x_u16_sha256': sha256_file(F / 'analysis/f04/captured_x_u16.npy'),
            'per_activation2_sha256': sha256_file(F / 'analysis/f04/per_activation2.jsonl'),
            'oracle_2310_reference_sha256': sha256_file(F01REF / 'results/oracle_2310_reference.npz'),
        },
        'rows': len(rows), 'codes': n, 'blocks': int(bc.sum()),
        'pairs': metrics,
        'threshold_check': thr,
        'by_phase': by_phase,
        'rot_u16_check': {
            'values_checked': n, 'rot_diff_elements': rot_diff,
            'rot_diff_blocks': rot_diff_blocks, 'rot_diff_calls': rot_diff_calls,
            'rot_exact_match': rot_diff == 0, 'sample': rot_sample,
        },
        'b2_vs_r_exact_diff': {
            'code_mismatch': int(ex_mism.size), 'code_mismatch_calls': ex_calls,
            'code_mismatch_blocks': ex_blocks, 'sample': ex_detail,
        },
        'audit': {'reset': audit_reset, 'end': audit_end,
                  'expected_quant_blocks': expected_blocks, 'expected_quant_launches': len(rows),
                  'exact_dispatch_match': bool(audit_ok),
                  'audit_vs_clean_mismatch': audit_vs_clean_mismatch,
                  'audit_vs_clean_max_abs_scale_diff': audit_vs_clean_scale},
        'elapsed_s': round(time.time() - t0, 2),
    }
    (ROOT / 'B2_QUANT_VERIFY.json').write_text(json.dumps(out, indent=2) + '\n')
    print(json.dumps({
        'pairs': metrics,
        'threshold_check': thr,
        'rot': {k: v for k, v in out['rot_u16_check'].items() if k != 'sample'},
        'b2_vs_r_exact_diff': {k: v for k, v in out['b2_vs_r_exact_diff'].items() if k != 'sample'},
        'audit': out['audit'], 'elapsed_s': out['elapsed_s'],
    }, indent=2)[:20000], flush=True)


if __name__ == '__main__':
    main()