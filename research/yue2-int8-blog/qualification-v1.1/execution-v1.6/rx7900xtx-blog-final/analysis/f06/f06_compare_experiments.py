#!/usr/bin/env python3
"""F06: compare the new RX 7900 XTX experiment outputs against v1.4 (D) and v1.3 (H)."""
import csv, json
from pathlib import Path

Q = Path('/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1')
D = Q / 'execution-v1.4/rx7900xtx-wsl2-int8-only'
H = Q / 'execution-v1.3/rocm101-int8-only'
E = Q / 'execution-v1.5/rx7900xtx-final-qualification'
F06 = E / 'analysis/f06'
EXP = F06 / 'experiments'

def jl(p): return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]

# v1.4 truth (includes transcript text)
ps = [json.loads(l) for l in open('/home/rocm/yue2-int8-blog-1.4/state-v14/wsb/scores/B/per_song.jsonl')]
ps_by = {'B_p%03d_c%d' % (r['prompt_index'], r['candidate_index']): r for r in ps}
# v1.3 truth (no transcript text in public ledger)
aH = jl(H/'asr_repeats_B.jsonl'); mH = {r['slot_id']: r for r in jl(H/'metric_results_B.jsonl') if r['metric']=='PER'}
aH_by = {}
for r in aH:
    if r['repeat_index']==0: aH_by[r['slot_id']]=r

def d_truth(slot):
    r = ps_by[slot]; m = r['metrics']['per']
    return {'per': m['per'], 'edits': m['edits'], 'hyp': len(m['asr_repeats'][0].get('phonemes') or []),
            'tokens': sum(c.get('generated_tokens',0) for c in m['asr_repeats'][0].get('raw_chunks', [])),
            'text': m['asr_repeats'][0].get('text'), 'texts': [x.get('text') for x in m['asr_repeats']],
            'raw_chunks': m['asr_repeats'][0].get('raw_chunks')}

def h_truth(slot):
    r = aH_by[slot]
    return {'per': r['per'], 'edits': r['edits'], 'hyp': r['hyp_phonemes'], 'tokens': r['generated_tokens'],
            'truncated': r['truncated'], 'empty': r['empty']}

exps = []
for pat in ['e1_v14_repro_batch1_trial*.json', 'diag_*.json', 'e2_*.json']:
    for f in sorted(EXP.glob(pat)):
        try:
            _d = json.loads(f.read_text())
        except Exception:
            continue
        if isinstance(_d, dict) and 'stamp' in _d:
            exps.append(f)

rows = []
per_exp = {}
for f in exps:
    d = json.loads(f.read_text())
    stamp = d['stamp']
    for g in d.get('groups', []):
        for res in g.get('results', []):
            slot = res['slot_id']; dt = d_truth(slot); ht = h_truth(slot)
            reps = res['repeats']
            text = reps[0].get('text')
            texts = [x.get('text') for x in reps]
            tokens = reps[0].get('generated_tokens', 0)
            row = {'experiment': stamp['phase'], 'spec': f.name, 'group': g['name'],
                   'WSB_ROCM_ASR_BATCH': stamp.get('WSB_ROCM_ASR_BATCH'), 'asr_internal_batch': stamp.get('rocm_asr_internal_batch'),
                   'slot_id': slot, 'per_new': res['per'], 'edits_new': res['edits'],
                   'hyp_phonemes_new': reps[0]['hyp_phonemes'], 'generated_tokens_new': tokens,
                   'truncated_new': reps[0]['truncated'], 'empty_new': (reps[0]['hyp_phonemes']==0),
                   'per_D': dt['per'], 'edits_D': dt['edits'], 'hyp_phonemes_D': dt['hyp'], 'generated_tokens_D': dt['tokens'],
                   'match_D_per': res['per']==dt['per'], 'match_D_edits': res['edits']==dt['edits'],
                   'match_D_hyp': reps[0]['hyp_phonemes']==dt['hyp'], 'match_D_tokens': tokens==dt['tokens'],
                   'match_D_text': (text==dt['text']),
                   'per_H': ht['per'], 'edits_H': ht['edits'], 'hyp_phonemes_H': ht['hyp'], 'generated_tokens_H': ht['tokens'],
                   'match_H_per': res['per']==ht['per'], 'match_H_edits': res['edits']==ht['edits'],
                   'match_H_hyp': reps[0]['hyp_phonemes']==ht['hyp'], 'match_H_tokens': tokens==ht['tokens']}
            rows.append(row)
            per_exp.setdefault(stamp['phase'], []).append(row)

if rows:
    cols = list(rows[0].keys())
    with (F06/'reproducibility_agreement.csv').open('w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=cols); w.writeheader(); w.writerows(rows)
    print('wrote reproducibility_agreement.csv', len(rows))

for ph, rr in per_exp.items():
    print('==', ph, 'n', len(rr))
    print('  match_D_per', sum(r['match_D_per'] for r in rr), 'match_D_edits', sum(r['match_D_edits'] for r in rr), 'match_D_text', sum(r['match_D_text'] for r in rr))
    print('  match_H_per', sum(r['match_H_per'] for r in rr), 'match_H_edits', sum(r['match_H_edits'] for r in rr))
    for r in rr:
        print('   %-12s D%.4f H%.4f new%.4f  D_eq=%s H_eq=%s  Dtext=%s' % (r['slot_id'], r['per_D']*100, r['per_H']*100, r['per_new']*100, r['match_D_per'], r['match_H_per'], r['match_D_text']))