#!/usr/bin/env python3
"""F05 v16: analysis of the EXPLORATORY_DEVIATION length-ordered robust inner-8 formal-set run."""
import json, csv
from pathlib import Path

F = Path('/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final')
AN = F / 'analysis' / 'f05_v16'
RES = AN / 'results'; TAB = AN / 'tables'
CID = 'A_I8_len_ordered_robust_exploratory'
REF = json.loads((AN / 'REFERENCE_D_H_E1.json').read_text()); D = REF['D']; H = REF['H']
PR = json.loads((AN / 'PREREGISTRATION_V16_F05.json').read_text()); CS = PR['candidate_sets']
formal = CS['formal_anomaly_set_v16']; a31 = set(CS['anomaly31'])
cats = {}
for s in CS['anomaly31']: cats[s] = 'anomaly31'
for s in CS['requirement_extras']: cats[s] = 'required_extra'
for s in CS['same_per_transcript_phoneme_changed']: cats[s] = 'sameper_control'
for s in CS['truncation_controls']: cats[s] = 'trunc_control'
for s in CS['empty_controls']: cats[s] = 'empty_control'
for s in CS['normal_controls']: cats[s] = 'normal_control'


def load(p):
    return json.loads(Path(p).read_text())


def flat(d):
    out = {}
    for g in d.get('groups', []):
        for r in g['results']:
            out[r['slot_id']] = r
    return out


def validmap(d):
    m = {}
    for c in d['calls']:
        for pr in c['per_row']:
            m['%s|%d' % (pr['slot'], c['repeat'])] = pr
    return m


d8 = load(RES / (CID + '.json'))
f8 = flat(d8); v8 = validmap(d8)
d1 = load(RES / 'A_I1_full.json'); f1 = flat(d1)

rows = []
for s in formal:
    r8 = f8[s]; r1 = f1[s]
    rp8 = r8['repeats'][0]; vp = v8.get('%s|0' % s, {})
    per8 = r8['per']; per1 = r1['per']
    m = {'slot': s, 'category': cats[s],
         'per_I1': per1, 'edits_I1': r1['edits'], 'hyp_I1': r1['repeats'][0]['hyp_phonemes'],
         'per_A8': per8, 'edits_A8': r8['edits'], 'hyp_A8': rp8['hyp_phonemes'],
         'valid_tokens_A8': vp.get('valid_token_count'), 'eos_A8': vp.get('eos_seen'),
         'delta_pp_vs_I1': 100 * (per8 - per1),
         'h_per': H[s]['per'], 'h_edits': H[s]['edits'], 'h_hyp': H[s]['hyp_phonemes'],
         'per_eq_H': abs(per8 - H[s]['per']) < 1e-12,
         'edits_eq_H': r8['edits'] == H[s]['edits'],
         'hyp_eq_H': rp8['hyp_phonemes'] == H[s]['hyp_phonemes'],
         'h_metric_exact': (abs(per8 - H[s]['per']) < 1e-12 and r8['edits'] == H[s]['edits']
                            and rp8['hyp_phonemes'] == H[s]['hyp_phonemes']
                            and rp8['scorer_generated_tokens'] == H[s]['generated_tokens']),
         'h_triple_exact': (abs(per8 - H[s]['per']) < 1e-12 and r8['edits'] == H[s]['edits']
                            and rp8['hyp_phonemes'] == H[s]['hyp_phonemes']),
         'changed_vs_I1': not (abs(per8 - per1) < 1e-12 and r8['edits'] == r1['edits']
                               and rp8['hyp_phonemes'] == r1['repeats'][0]['hyp_phonemes']),
         'toward_H': abs(per8 - H[s]['per']) < abs(per1 - H[s]['per']),
         'd_exact_A8': (abs(per8 - D[s]['per']) < 1e-12 and r8['edits'] == D[s]['edits']
                        and rp8['hyp_phonemes'] == D[s]['hyp_phonemes']
                        and rp8['scorer_generated_tokens'] == D[s]['generated_tokens']
                        and rp8['text_sha256'] == D[s]['text_sha256']),
         }
    rows.append(m)

with open(TAB / 'stageA8_exploratory.csv', 'w', newline='', encoding='utf-8') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

summ = {'condition': CID, 'status': d8.get('status'), 'n': len(rows),
        'stamp': {k: d8['stamp'].get(k) for k in ['started_utc', 'finished_utc', 'load_seconds',
                                                    'attn_implementation', 'torch_num_threads',
                                                    'wsb_rocm_asr_batch_env']},
        'all_repeats_identical': all(r['repeats'][0]['per'] == r['repeats'][1]['per'] for r in f8.values()),
        'd_exact_A8': sum(r['d_exact_A8'] for r in rows),
        'h_metric_exact': sum(r['h_metric_exact'] for r in rows),
        'h_triple_exact': sum(r['h_triple_exact'] for r in rows),
        'per_eq_H': sum(r['per_eq_H'] for r in rows),
        'changed_vs_I1': sum(r['changed_vs_I1'] for r in rows),
        'toward_H': sum(r['toward_H'] for r in rows)}
for cat in ['anomaly31', 'required_extra', 'sameper_control', 'trunc_control', 'empty_control', 'normal_control']:
    q = [r for r in rows if r['category'] == cat]
    summ['cat_' + cat] = {'n': len(q), 'h_triple_exact': sum(r['h_triple_exact'] for r in q),
                          'per_eq_H': sum(r['per_eq_H'] for r in q),
                          'changed_vs_I1': sum(r['changed_vs_I1'] for r in q),
                          'toward_H': sum(r['toward_H'] for r in q)}
q31 = [r for r in rows if r['category'] == 'anomaly31']
summ['anomaly31'] = {'n': len(q31), 'h_triple_exact': sum(r['h_triple_exact'] for r in q31),
                     'per_eq_H': sum(r['per_eq_H'] for r in q31),
                     'changed_vs_I1': sum(r['changed_vs_I1'] for r in q31),
                     'toward_H': sum(r['toward_H'] for r in q31)}
summ['examples_changed'] = [{'slot': r['slot'], 'per_I1': round(r['per_I1'] * 100, 3),
                              'per_A8': round(r['per_A8'] * 100, 3), 'H': round(r['h_per'] * 100, 3),
                              'delta_pp': round(r['delta_pp_vs_I1'], 2)} for r in rows if r['changed_vs_I1']][:18]
(AN / 'stageA8_exploratory_summary.json').write_text(json.dumps(summ, indent=1) + '\n')
print(json.dumps(summ, indent=1)[:3000])
