#!/usr/bin/env python3
"""F05 v1.6 analysis from frozen prereg + probe results (hashes/counts only; no text)."""
from __future__ import annotations
import csv, json, math, hashlib
from pathlib import Path
import numpy as np

F = Path('/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final')
AN = F / 'analysis' / 'f05_v16'
RES = AN / 'results'
TAB = AN / 'tables'
TAB.mkdir(exist_ok=True)

PR = json.loads((AN / 'PREREGISTRATION_V16_F05.json').read_text())
CS = PR['candidate_sets']
REF = json.loads((AN / 'REFERENCE_D_H_E1.json').read_text())
D = REF['D']; H = REF['H']; E1 = REF['E1_trial1']
FOCUS8 = CS['focus8']; P065_ORIG8 = CS['p065_orig8']; ANOM31 = CS['anomaly31']
FORMAL = CS['formal_anomaly_set_v16']; HOLDOUT8 = CS['holdout8']

EPS = 1e-12


def load(cond):
    p = RES / (cond + '.json')
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())
    except Exception:
        return None


def flat(d):
    out = {}
    for g in d.get('groups', []):
        for r in g['results']:
            out[r['slot_id']] = r
    return out


def valid_by_key(d):
    m = {}
    for c in d.get('calls', []):
        for pr in c.get('per_row', []):
            m['%s|%d' % (pr['slot'], c['repeat'])] = pr
    return m


def slot_metric(d, slot):
    """Collapse a probe result for one slot; verify all four repeats identical."""
    f = flat(d)
    r = f[slot]
    reps = r['repeats']
    base = reps[0]
    rep_ident = all(abs(x['per'] - base['per']) < 1e-15 and x['edits'] == base['edits']
                    and x['hyp_phonemes'] == base['hyp_phonemes']
                    and x['text_sha256'] == base['text_sha256'] for x in reps)
    vb = valid_by_key(d)
    pr0 = vb.get('%s|0' % slot, {})
    m = {'slot': slot, 'per': r['per'], 'edits': r['edits'],
         'reference_phonemes': r['reference_phonemes'],
         'first_pass_per': r.get('first_pass_per'),
         'first_pass_edits': r.get('first_pass_edits'),
         'selected_asr_repeat': r.get('selected_asr_repeat'),
         'hyp_phonemes': base['hyp_phonemes'],
         'gen_scorer': base['scorer_generated_tokens'],
         'valid_tokens': pr0.get('valid_token_count'),
         'tensor_tokens': pr0.get('tensor_token_count'),
         'eos_seen': pr0.get('eos_seen'),
         'text_sha256': base['text_sha256'], 'text_chars': base['text_chars'],
         'language': base.get('language'),
         'truncated_scorer': base.get('truncated_scorer'),
         'finish_reasons': base.get('finish_reasons'),
         'repeats_identical': rep_ident}
    return m


def close(a, b):
    return a is not None and b is not None and abs(float(a) - float(b)) < EPS


def cmp_D(m, slot):
    """Compare a slot metric to the frozen D reference."""
    d = D[slot]
    per = close(m['per'], d['per'])
    edits = m['edits'] == d['edits']
    hyp = m['hyp_phonemes'] == d['hyp_phonemes']
    gen = m['gen_scorer'] == d['generated_tokens']
    text = m['text_sha256'] == d['text_sha256']
    return {'d_per': per, 'd_edits': edits, 'd_hyp': hyp, 'd_gen': gen, 'd_text': text,
            'd_metric_exact': per and edits and hyp and gen,
            'd_transcript_exact': per and edits and hyp and text,
            'd_exact': per and edits and hyp and gen and text}


def cmp_H(m, slot):
    h = H[slot]
    per = close(m['per'], h['per'])
    edits = m['edits'] == h['edits']
    hyp = m['hyp_phonemes'] == h['hyp_phonemes']
    gen = m['gen_scorer'] == h['generated_tokens']
    return {'h_per': per, 'h_edits': edits, 'h_hyp': hyp, 'h_gen': gen,
            'h_metric_exact': per and edits and hyp and gen,
            'h_triple_exact': per and edits and hyp}


def write_csv(path, rows, fields=None):
    rows = list(rows)
    if not rows:
        path.write_text('')
        return
    if fields is None:
        fields = list(rows[0].keys())
    with open(path, 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction='ignore')
        w.writeheader()
        for r in rows:
            w.writerow(r)


def compare_tokens(condA, condB, slots, max_reps=4):
    """First token divergence between condition A and B, per slot/repeat; margins at divergence."""
    za = np.load(RES / (condA + '.npz'))
    zb = np.load(RES / (condB + '.npz'))
    out = []
    for s in slots:
        for rep in range(max_reps):
            key = '%s|%d' % (s, rep)
            ta = za['tokens::' + key] if ('tokens::' + key) in za.files else None
            tb = zb['tokens::' + key] if ('tokens::' + key) in zb.files else None
            if ta is None or tb is None:
                out.append({'condA': condA, 'condB': condB, 'slot': s, 'repeat': rep, 'missing': True})
                continue
            n = min(len(ta), len(tb))
            idx = None
            for i in range(n):
                if int(ta[i]) != int(tb[i]):
                    idx = i
                    break
            length_diff = len(ta) != len(tb)
            if idx is None and length_diff:
                idx = n
            rec = {'condA': condA, 'condB': condB, 'slot': s, 'repeat': rep,
                   'len_A': int(len(ta)), 'len_B': int(len(tb)),
                   'first_div': (int(idx) if idx is not None else None),
                   'diverges': idx is not None,
                   'len_diff': bool(length_diff)}
            if idx is not None:
                rec['token_A'] = int(ta[idx]) if idx < len(ta) else None
                rec['token_B'] = int(tb[idx]) if idx < len(tb) else None
                ma = za['margin::' + key] if ('margin::' + key) in za.files else None
                mb = zb['margin::' + key] if ('margin::' + key) in zb.files else None
                if ma is not None and idx < len(ma):
                    rec['margin_A_at_div'] = float(ma[idx])
                    rec['top1_A_at_div'] = int(za['top1::' + key][idx])
                if mb is not None and idx < len(mb):
                    rec['margin_B_at_div'] = float(mb[idx])
                    rec['top1_B_at_div'] = int(zb['top1::' + key][idx])
                if ma is not None and len(ma) > 0:
                    rec['margin_A_pre_min'] = float(ma[:idx].min()) if idx > 0 else None
                if mb is not None and len(mb) > 0:
                    rec['margin_B_pre_min'] = float(mb[:idx].min()) if idx > 0 else None
            out.append(rec)
    return out


summary = {'schema': 'yue2-v16-f05-analysis-summary/1', 'missing_conditions': []}

# ---------------- Stage R ----------------
R = {}
for cid in ('R_D1', 'R_D2', 'R_E1'):
    d = load(cid)
    if d is None:
        summary['missing_conditions'].append(cid)
        continue
    f = flat(d)
    rows = []
    for s in f:
        m = slot_metric(d, s)
        rows.append({**m, **cmp_D(m, s), **cmp_H(m, s)})
    R[cid] = {'status': d.get('status'), 'n_slots': len(f), 'rows': rows,
              'stamp': {k: d['stamp'].get(k) for k in ['started_utc', 'finished_utc', 'load_seconds',
                                                          'attn_implementation', 'torch_num_threads',
                                                          'wsb_rocm_asr_batch_env', 'rocm_asr_internal_batch']},
              'd_exact_count': sum(r['d_exact'] for r in rows),
              'd_metric_exact_count': sum(r['d_metric_exact'] for r in rows),
              'repeats_identical_all': all(r['repeats_identical'] for r in rows)}
    if cid == 'R_E1':
        e1rows = []
        for r in rows:
            e = E1[r['slot']]
            e1rows.append({'slot': r['slot'],
                           'per_new': r['per'], 'per_E1': e['per'],
                           'match_per': close(r['per'], e['per']),
                           'match_edits': r['edits'] == e['edits'],
                           'match_hyp': r['hyp_phonemes'] == e['hyp_phonemes'],
                           'match_gen': r['gen_scorer'] == e['generated_tokens'],
                           'match_text': r['text_sha256'] == e['text_sha256'],
                           'match_all': (close(r['per'], e['per']) and r['edits'] == e['edits']
                                         and r['hyp_phonemes'] == e['hyp_phonemes']
                                         and r['gen_scorer'] == e['generated_tokens']
                                         and r['text_sha256'] == e['text_sha256'])})
        R['R_E1']['vs_E1'] = e1rows
        R['R_E1']['e1_exact_count'] = sum(x['match_all'] for x in e1rows)
summary['stage_R'] = R
write_csv(TAB / 'stageR_reproduction.csv',
          [{'cond': cid, **{k: v for k, v in r.items() if k not in ('finish_reasons',)}} for cid in R for r in R[cid]['rows']])

# ---------------- Stage B ----------------
B_IDS = ['B1_focus8_i1', 'B2_focus8_i2', 'B4_focus8_i4', 'B8_focus8_i8',
         'OUTER1_INNER8_focus8', 'OUTER4_INNER8_focus8', 'B8_p065_orig8_i8']
B = {}
Brows = []
for cid in B_IDS:
    d = load(cid)
    if d is None:
        summary['missing_conditions'].append(cid)
        continue
    f = flat(d)
    rows = []
    for s in f:
        m = slot_metric(d, s)
        rows.append({**m, **cmp_D(m, s), **cmp_H(m, s)})
    B[cid] = {'status': d.get('status'), 'n_slots': len(f), 'rows': rows,
              'stamp': {k: d['stamp'].get(k) for k in ['started_utc', 'finished_utc', 'load_seconds',
                                                          'attn_implementation', 'torch_num_threads',
                                                          'wsb_rocm_asr_batch_env', 'rocm_asr_internal_batch']},
              'errors': d.get('errors', []),
              'd_exact_count': sum(r['d_exact'] for r in rows),
              'd_metric_exact_count': sum(r['d_metric_exact'] for r in rows),
              'h_metric_exact_count': sum(r['h_metric_exact'] for r in rows),
              'repeats_identical_all': all(r['repeats_identical'] for r in rows)}
    for r in rows:
        Brows.append({'condition': cid, **r})
write_csv(TAB / 'stageB_batch_matrix.csv', Brows)
summary['stage_B'] = {k: {kk: vv for kk, vv in v.items() if kk != 'rows'} for k, v in B.items()}

# batch effect relative to B1 baseline
base = B.get('B1_focus8_i1')
if base:
    bm = {r['slot']: r for r in base['rows']}
    for cid, v in B.items():
        if cid in ('B1_focus8_i1',):
            continue
        changed = 0; changed_per = 0; deltas = []; toward = 0
        for r in v['rows']:
            b = bm.get(r['slot'])
            if not b: continue
            ch = (not close(r['per'], b['per'])) or r['edits'] != b['edits'] or r['hyp_phonemes'] != b['hyp_phonemes']
            changed += bool(ch)
            if not close(r['per'], b['per']):
                changed_per += 1
                deltas.append(100 * (r['per'] - b['per']))
                h = H[r['slot']]
                if abs(r['per'] - h['per']) < abs(b['per'] - h['per']):
                    toward += 1
        summary['stage_B'][cid]['vs_B1'] = {'n_changed_metric': changed, 'n_changed_per': changed_per,
                                               'mean_delta_pp': (sum(deltas) / len(deltas)) if deltas else None,
                                               'max_abs_delta_pp': max([abs(x) for x in deltas]) if deltas else None,
                                               'toward_H_count': toward}

# ---------------- Stage E ----------------
E_IDS = ['E0_probe_p065', 'E_OMP8', 'E_FLASH', 'E_OMP8_FLASH', 'E_HF', 'E_TRITON', 'E_INDUCTOR',
         'E_MIOPEN_FRESH', 'E_CACHEGROUP', 'E_WORKERVARS', 'FULL_NO_OMP', 'FULL_NO_FLASH',
         'FULL_NO_OMP_NO_FLASH', 'FULL_DET', 'PROBE_DET', 'E_OMP8_FLASH_DET']
E = {}
Erows = []
for cid in E_IDS:
    d = load(cid)
    if d is None:
        summary['missing_conditions'].append(cid)
        continue
    f = flat(d)
    s = 'B_p065_c1'
    if s not in f:
        continue
    m = slot_metric(d, s)
    cd = cmp_D(m, s)
    st = d['stamp']
    E[cid] = {'status': d.get('status'), 'metric': m, 'cmpD': cd, 'stamp': {
        'attn_implementation': st.get('attn_implementation'),
        'torch_num_threads': st.get('torch_num_threads'),
        'torch_deterministic_enabled': st.get('torch_deterministic_enabled'),
        'OMP_NUM_THREADS': st.get('env', {}).get('OMP_NUM_THREADS'),
        'FLASH_ATTENTION_TRITON_AMD_ENABLE': st.get('env', {}).get('FLASH_ATTENTION_TRITON_AMD_ENABLE'),
        'HF_HOME': st.get('env', {}).get('HF_HOME'),
        'TRITON_CACHE_DIR': st.get('env', {}).get('TRITON_CACHE_DIR'),
        'TORCHINDUCTOR_CACHE_DIR': st.get('env', {}).get('TORCHINDUCTOR_CACHE_DIR'),
        'MIOPEN_USER_DB_PATH': st.get('env', {}).get('MIOPEN_USER_DB_PATH'),
        'load_seconds': st.get('load_seconds'), 'started_utc': st.get('started_utc')}}
    Erows.append({'condition': cid, 'per': m['per'], 'edits': m['edits'], 'hyp_phonemes': m['hyp_phonemes'],
                  'gen_scorer': m['gen_scorer'], 'valid_tokens': m['valid_tokens'],
                  'text_sha256': m['text_sha256'], 'd_exact': cd['d_exact'], 'd_metric_exact': cd['d_metric_exact'],
                  'delta_pp_vs_D': 100 * (m['per'] - D[s]['per']),
                  **{k: E[cid]['stamp'][k] for k in ('attn_implementation', 'torch_num_threads',
                                                     'torch_deterministic_enabled', 'OMP_NUM_THREADS',
                                                     'FLASH_ATTENTION_TRITON_AMD_ENABLE', 'load_seconds')}})
write_csv(TAB / 'stageE_env_isolation.csv', Erows)

# isolation vs E0: first divergence + margins
if 'E0_probe_p065' in E:
    ediv = []
    for cid in E_IDS:
        if cid == 'E0_probe_p065' or cid not in E:
            continue
        try:
            rec = compare_tokens(cid, 'E0_probe_p065', ['B_p065_c1'], max_reps=4)[0]
            ediv.append({'condition': cid, **rec})
        except Exception as exc:
            ediv.append({'condition': cid, 'error': str(exc)})
    write_csv(TAB / 'stageE_first_divergence_vs_E0.csv', ediv)
    summary['stage_E_first_divergence'] = ediv

summary['stage_E'] = E

# ---------------- Stage A ----------------
A = {}
for cid in ('A_I1_full', 'A_I8_full', 'A_I4_full', 'A_I2_full'):
    d = load(cid)
    if d is None:
        summary['missing_conditions'].append(cid)
        continue
    f = flat(d)
    rows = []
    for s in f:
        m = slot_metric(d, s)
        rows.append({**m, **cmp_D(m, s), **cmp_H(m, s)})
    A[cid] = {'status': d.get('status'), 'n_slots': len(f), 'rows': rows,
              'stamp': {k: d['stamp'].get(k) for k in ['started_utc', 'finished_utc', 'load_seconds',
                                                          'attn_implementation', 'wsb_rocm_asr_batch_env']},
              'errors': d.get('errors', []),
              'repeats_identical_all': all(r['repeats_identical'] for r in rows)}
    if cid == 'A_I1_full':
        arows = A[cid]['rows']
        A[cid]['d_exact_count'] = sum(r['d_exact'] for r in arows)
        A[cid]['d_metric_exact_count'] = sum(r['d_metric_exact'] for r in arows)
    if cid == 'A_I8_full':
        arows = A[cid]['rows']
        amap = {r['slot']: r for r in arows}
        for label, sset in [('anomaly31', set(ANOM31)), ('formal50', set(FORMAL)), ('controls19', set(FORMAL) - set(ANOM31))]:
            sub = [amap[s] for s in sset if s in amap]
            A[cid][label] = {
                'n': len(sub),
                'h_metric_exact': sum(r['h_metric_exact'] for r in sub),
                'h_triple_exact': sum(r['h_triple_exact'] for r in sub),
                'd_metric_exact': sum(r['d_metric_exact'] for r in sub),
                'd_exact': sum(r['d_exact'] for r in sub),
            }
        # move toward H vs D baseline (I1) for anomaly31
        if 'A_I1_full' in A:
            a1 = {r['slot']: r for r in A['A_I1_full']['rows']}
            toward = 0; same_as_d = 0; changed = 0
            for s in ANOM31:
                if s not in amap or s not in a1: continue
                x = amap[s]; b = a1[s]; h = H[s]
                if abs(x['per'] - b['per']) > EPS: changed += 1
                if abs(x['per'] - h['per']) < abs(b['per'] - h['per']): toward += 1
            A[cid]['anomaly31_vs_I1'] = {'changed_per': changed, 'toward_H': toward}
summary['stage_A'] = {k: {kk: vv for kk, vv in v.items() if kk != 'rows'} for k, v in A.items()}
arows = []
for cid, v in A.items():
    for r in v['rows']:
        arows.append({'condition': cid, **r})
write_csv(TAB / 'stageA_anomaly_set.csv', arows)

# ---------------- first divergence for stage B vs baseline ----------------
if 'B1_focus8_i1' in B:
    bdiv = []
    for cid in B_IDS:
        if cid == 'B1_focus8_i1' or cid not in B:
            continue
        slots = FOCUS8 if cid != 'B8_p065_orig8_i8' else P065_ORIG8
        try:
            recs = compare_tokens(cid, 'B1_focus8_i1', slots) if cid != 'B8_p065_orig8_i8' else None
            if recs is not None:
                bdiv.extend(recs)
        except Exception as exc:
            bdiv.append({'condA': cid, 'condB': 'B1_focus8_i1', 'error': str(exc)})
    write_csv(TAB / 'stageB_first_divergence_vs_B1.csv', bdiv)
    summary['stage_B_first_divergence'] = bdiv

if 'A_I8_full' in A and 'A_I1_full' in A:
    try:
        recs = compare_tokens('A_I8_full', 'A_I1_full', FORMAL)
        write_csv(TAB / 'stageA_first_divergence_vs_I1.csv', recs)
        summary['stage_A_first_divergence_summary'] = {
            'n': len(recs), 'diverges': sum(1 for r in recs if r.get('diverges')),
            'median_first_div': (float(np.median([r['first_div'] for r in recs if r.get('diverges')]))
                                 if any(r.get('diverges') for r in recs) else None)}
    except Exception as exc:
        summary['stage_A_first_divergence_error'] = str(exc)

# ---------------- Stage V validation ----------------
V = {}
d = load('V_MIN_holdout8')
if d is None:
    summary['missing_conditions'].append('V_MIN_holdout8')
else:
    f = flat(d)
    vrows = []
    for s in f:
        m = slot_metric(d, s)
        vrows.append({**m, **cmp_D(m, s), **cmp_H(m, s)})
    V = {'status': d.get('status'), 'n_slots': len(f), 'rows': vrows,
         'd_exact_count': sum(r['d_exact'] for r in vrows),
         'd_metric_exact_count': sum(r['d_metric_exact'] for r in vrows),
         'repeats_identical_all': all(r['repeats_identical'] for r in vrows),
         'stamp': {k: d['stamp'].get(k) for k in ['started_utc', 'finished_utc', 'load_seconds',
                                                     'attn_implementation', 'torch_num_threads',
                                                     'wsb_rocm_asr_batch_env', 'rocm_asr_internal_batch']}}
    summary['stage_V'] = {k: v for k, v in V.items() if k != 'rows'}
    write_csv(TAB / 'stageV_validation.csv', vrows)
    summary['stage_V']['holdout8'] = HOLDOUT8

(AN / 'ANALYSIS_SUMMARY.json').write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=str) + '\n')
print('WROTE', AN / 'ANALYSIS_SUMMARY.json')
print('missing:', summary['missing_conditions'])
print('stage R:', {k: (v.get('d_exact_count'), v.get('e1_exact_count')) for k, v in R.items()})
print('stage B:', {k: (v.get('d_metric_exact_count'), v.get('h_metric_exact_count')) for k, v in B.items()})
print('stage E:', {k: (v['cmpD']['d_exact'], round(v['metric']['per'], 4)) for k, v in E.items()})
print('stage A:', {k: (v.get('d_metric_exact_count'), v.get('h_metric_exact_count'), v.get('n_slots')) for k, v in A.items()})
