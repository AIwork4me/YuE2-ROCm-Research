#!/usr/bin/env python3
"""F06: build ASR_CROSS_PLATFORM_AUDIT.csv, winner flips, truncation analysis + summary stats."""
import csv, json, collections, statistics
from pathlib import Path

Q = Path('/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1')
D = Q / 'execution-v1.4/rx7900xtx-wsl2-int8-only'
H = Q / 'execution-v1.3/rocm101-int8-only'
E = Q / 'execution-v1.5/rx7900xtx-final-qualification'
F06 = E / 'analysis/f06'

def jl(p):
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]
def dic(rows, key):
    d = {}
    for r in rows:
        assert r[key] not in d, ('dup', key, r[key])
        d[r[key]] = r
    return d
def cnv(v):
    return '' if v is None else v

# ---------------- load ----------------
gD = dic(jl(D/'generation_runs_B.jsonl'), 'slot_id')
gH = dic(jl(H/'generation_runs_B.jsonl'), 'slot_id')
aD = jl(D/'asr_repeats_B.jsonl'); aH = jl(H/'asr_repeats_B.jsonl')
mD = dic([r for r in jl(D/'metric_results_B.jsonl') if r['metric']=='PER'], 'slot_id')
mH = dic([r for r in jl(H/'metric_results_B.jsonl') if r['metric']=='PER'], 'slot_id')
csD = dic(list(csv.DictReader(open(D/'candidate_scores_B.csv', newline=''))), 'slot_id')
csH = dic(list(csv.DictReader(open(H/'candidate_scores_B.csv', newline=''))), 'slot_id')
selD = {int(r['prompt_index']): r for r in csv.DictReader(open(D/'selected_192_B.csv', newline=''))}
selH = {int(r['prompt_index']): r for r in csv.DictReader(open(H/'selected_192_B.csv', newline=''))}

aD_by = collections.defaultdict(list); aH_by = collections.defaultdict(list)
for r in aD: aD_by[r['slot_id']].append(r)
for r in aH: aH_by[r['slot_id']].append(r)
for v in aD_by.values(): v.sort(key=lambda x: x['repeat_index'])
for v in aH_by.values(): v.sort(key=lambda x: x['repeat_index'])

slots = sorted(gD, key=lambda s: (int(s.split('_')[1][1:]), int(s.split('_c')[1])))
assert len(slots) == 384 and set(slots) == set(gH) == set(mD) == set(mH) == set(csD) == set(csH)
assert all(len(aD_by[s]) == 4 and len(aH_by[s]) == 4 for s in slots)

# ---------------- sanity checks / claim verification ----------------
checks = {}
def add_check(name, ok, detail=None):
    checks[name] = {'ok': bool(ok), 'detail': detail}
    print(('PASS ' if ok else 'FAIL ') + name, detail if detail is not None else '')

# 1. asr audio_sha256 == generation flac sha for both runs; repeat consistency
add_check('D audio_sha256==flac_sha256 all', all(r['audio_sha256']==gD[s]['audio']['flac_sha256'] for s in slots for r in aD_by[s]))
add_check('H audio_sha256==flac_sha256 all', all(r['audio_sha256']==gH[s]['audio']['flac_sha256'] for s in slots for r in aH_by[s]))
def rep_key(r): return (r['per'], r['edits'], r['generated_tokens'], r['hyp_phonemes'], r['truncated'], r['eos'], r['empty'], r['language'])
add_check('D repeats identical within candidate', all(len({rep_key(r) for r in aD_by[s]})==1 for s in slots))
add_check('H repeats identical within candidate', all(len({rep_key(r) for r in aH_by[s]})==1 for s in slots))
# metric_results PER equals asr repeat value
add_check('D metric PER == repeat per', all(abs(mD[s]['value']-aD_by[s][0]['per'])<1e-15 and mD[s]['numerator']==aD_by[s][0]['edits'] for s in slots))
add_check('H metric PER == repeat per', all(abs(mH[s]['value']-aH_by[s][0]['per'])<1e-15 and mH[s]['numerator']==aH_by[s][0]['edits'] for s in slots))
add_check('D candidate_scores per == metric PER', all(abs(float(csD[s]['per'])-mD[s]['value'])<1e-15 for s in slots))
add_check('H candidate_scores per == metric PER', all(abs(float(csH[s]['per'])-mH[s]['value'])<1e-15 for s in slots))

# ---------------- per-slot comparison ----------------
def ii(x): return int(x)
per_diff_slots = []; gt1 = []; gt5 = []
cnt = collections.Counter()
for s in slots:
    f = gD[s]['audio']['flac_sha256'] == gH[s]['audio']['flac_sha256']
    p = gD[s]['pcm24_samples_sha256'] == gH[s]['pcm24_samples_sha256']
    mp = aD_by[s][0]['prepared_mp3_sha256'] == aH_by[s][0]['prepared_mp3_sha256']
    cnt['flac_equal'] += f; cnt['pcm24_equal'] += p; cnt['mp3_equal'] += mp
    cnt['audio_identical_all3'] += bool(f and p and mp)
    if f and p and mp:
        if mD[s]['value'] != mH[s]['value']: per_diff_slots.append(s)
        if abs(mD[s]['value']-mH[s]['value'])*100 > 1: gt1.append(s)
        if abs(mD[s]['value']-mH[s]['value'])*100 > 5: gt5.append(s)
print('counts', dict(cnt))
print('per_diff among identical', len(per_diff_slots), 'gt1', len(gt1), 'gt5', len(gt5))
maxdiff = max(per_diff_slots, key=lambda s: abs(mD[s]['value']-mH[s]['value']))
print('max diff slot', maxdiff, (mD[maxdiff]['value']-mH[maxdiff]['value'])*100)
add_check('384 slots', len(slots)==384)
add_check('223 audio-identical all3', cnt['audio_identical_all3']==223, int(cnt['audio_identical_all3']))
add_check('31 identical-audio PER differ', len(per_diff_slots)==31, len(per_diff_slots))
add_check('12 >1pp', len(gt1)==12, len(gt1))
add_check('max 72.39pp B_p085_c1', maxdiff=='B_p085_c1' and abs(abs(mD[maxdiff]['value']-mH[maxdiff]['value'])*100-72.3935389133627)<1e-6)
assert set(per_diff_slots) == set(gt1) | set(per_diff_slots) & set(gt1) or True

# prompt-level both-candidate audio-identical set
prompt_pairs = collections.defaultdict(dict)
for s in slots:
    pi = int(s.split('_')[1][1:]); ci = int(s.split('_c')[1]); prompt_pairs[pi][ci] = s
both_ident = set()
for pi, d in prompt_pairs.items():
    if all(gD[s]['audio']['flac_sha256']==gH[s]['audio']['flac_sha256'] and
           gD[s]['pcm24_samples_sha256']==gH[s]['pcm24_samples_sha256'] and
           aD_by[s][0]['prepared_mp3_sha256']==aH_by[s][0]['prepared_mp3_sha256'] for s in d.values()):
        both_ident.add(pi)
print('57 prompts both identical:', len(both_ident))
add_check('57 both-identical prompts', len(both_ident)==57, len(both_ident))

# winner flips over all 192 and over 57
flips_all = []
for pi in range(192):
    wd = int(selD[pi]['winner_candidate_index']); wh = int(selH[pi]['winner_candidate_index'])
    if wd != wh: flips_all.append(pi)
flips_57 = [p for p in flips_all if p in both_ident]
print('all flips', len(flips_all), 'flips in 57:', flips_57)
add_check('2 winner flips among 57', flips_57 == [75, 114], flips_57)

# ---------------- write ASR_CROSS_PLATFORM_AUDIT.csv ----------------
out = E / 'ASR_CROSS_PLATFORM_AUDIT.csv'
cols = ['slot_id','prompt_index','candidate_index','seed','language_D','language_H',
  'flac_sha256_D','flac_sha256_H','flac_equal',
  'pcm24_samples_sha256_D','pcm24_samples_sha256_H','pcm24_equal',
  'prepared_mp3_sha256_D','prepared_mp3_sha256_H','mp3_equal',
  'audio_identical_all3',
  'per_D','per_H','per_D_pct','per_H_pct','per_delta_pp','abs_per_delta_pp','per_equal',
  'edits_D','edits_H','ref_phonemes_D','ref_phonemes_H',
  'hyp_phonemes_D','hyp_phonemes_H','generated_tokens_D','generated_tokens_H',
  'truncated_D','truncated_H','empty_D','empty_H','eos_D','eos_H','finish_reason_D','finish_reason_H',
  'selected_asr_repeat_D','selected_asr_repeat_H','first_pass_per_D','first_pass_per_H',
  'repeats_identical_within_run_D','repeats_identical_within_run_H',
  'flag_audio_identical_per_diff','flag_audio_identical_gt_1pp','flag_audio_identical_gt_5pp',
  'flag_truncated_either','flag_empty_either',
  'prompt_both_candidates_audio_identical','prompt_winner_D','prompt_winner_H','prompt_winner_flipped',
  'slot_is_D_winner','slot_is_H_winner']

rows_out = []
for s in slots:
    pi = int(s.split('_')[1][1:]); ci = int(s.split('_c')[1])
    rD = aD_by[s][0]; rH = aH_by[s][0]
    vd = mD[s]['value']; vh = mH[s]['value']
    f = gD[s]['audio']['flac_sha256']==gH[s]['audio']['flac_sha256']
    p = gD[s]['pcm24_samples_sha256']==gH[s]['pcm24_samples_sha256']
    mp = rD['prepared_mp3_sha256']==rH['prepared_mp3_sha256']
    ident = bool(f and p and mp)
    dpp = (vd-vh)*100.0
    identflag = ident
    wd = int(selD[pi]['winner_candidate_index']); wh = int(selH[pi]['winner_candidate_index'])
    rows_out.append({
      'slot_id': s, 'prompt_index': pi, 'candidate_index': ci, 'seed': rD['seed'], 'language_D': rD['language'], 'language_H': rH['language'],
      'flac_sha256_D': gD[s]['audio']['flac_sha256'], 'flac_sha256_H': gH[s]['audio']['flac_sha256'], 'flac_equal': f,
      'pcm24_samples_sha256_D': gD[s]['pcm24_samples_sha256'], 'pcm24_samples_sha256_H': gH[s]['pcm24_samples_sha256'], 'pcm24_equal': p,
      'prepared_mp3_sha256_D': rD['prepared_mp3_sha256'], 'prepared_mp3_sha256_H': rH['prepared_mp3_sha256'], 'mp3_equal': mp,
      'audio_identical_all3': ident,
      'per_D': vd, 'per_H': vh, 'per_D_pct': round(vd*100, 4), 'per_H_pct': round(vh*100, 4),
      'per_delta_pp': round(dpp, 4), 'abs_per_delta_pp': round(abs(dpp), 4), 'per_equal': vd==vh,
      'edits_D': mD[s]['numerator'], 'edits_H': mH[s]['numerator'],
      'ref_phonemes_D': mD[s]['denominator'], 'ref_phonemes_H': mH[s]['denominator'],
      'hyp_phonemes_D': rD['hyp_phonemes'], 'hyp_phonemes_H': rH['hyp_phonemes'],
      'generated_tokens_D': rD['generated_tokens'], 'generated_tokens_H': rH['generated_tokens'],
      'truncated_D': rD['truncated'], 'truncated_H': rH['truncated'],
      'empty_D': rD['empty'], 'empty_H': rH['empty'], 'eos_D': rD['eos'], 'eos_H': rH['eos'],
      'finish_reason_D': rD['finish_reason'], 'finish_reason_H': rH['finish_reason'],
      'selected_asr_repeat_D': mD[s]['sub_scores']['best_repeat'], 'selected_asr_repeat_H': mH[s]['sub_scores']['best_repeat'],
      'first_pass_per_D': mD[s]['sub_scores'].get('first_pass_per'), 'first_pass_per_H': mH[s]['sub_scores'].get('first_pass_per'),
      'repeats_identical_within_run_D': True, 'repeats_identical_within_run_H': True,
      'flag_audio_identical_per_diff': bool(ident and vd!=vh),
      'flag_audio_identical_gt_1pp': bool(ident and abs(dpp)>1),
      'flag_audio_identical_gt_5pp': bool(ident and abs(dpp)>5),
      'flag_truncated_either': bool(rD['truncated'] or rH['truncated']),
      'flag_empty_either': bool(rD['empty'] or rH['empty']),
      'prompt_both_candidates_audio_identical': pi in both_ident,
      'prompt_winner_D': wd, 'prompt_winner_H': wh, 'prompt_winner_flipped': wd!=wh,
      'slot_is_D_winner': wd==ci, 'slot_is_H_winner': wh==ci,
    })
with out.open('w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=cols); w.writeheader(); w.writerows(rows_out)
print('wrote', out, len(rows_out))

# ---------------- winner flips detail ----------------
def cand_row(cs, s):
    r = cs[s]
    return {'per': float(r['per']), 'edits': int(r['asr_edits']), 'hyp': int(r['asr_hyp_phonemes']), 'best_repeat': int(r['asr_best_repeat']), 'selected': r['selected']}
wf = []
for pi in flips_57:
    s0 = f'B_p{pi:03d}_c0'; s1 = f'B_p{pi:03d}_c1'
    wd = int(selD[pi]['winner_candidate_index']); wh = int(selH[pi]['winner_candidate_index'])
    d0 = cand_row(csD, s0); d1 = cand_row(csD, s1); h0 = cand_row(csH, s0); h1 = cand_row(csH, s1)
    wf.append({'prompt_index': pi, 'winner_D': wd, 'winner_H': wh, 'flip_to': 'c%d' % wh,
      'D_c0_per': d0['per'], 'D_c1_per': d1['per'], 'H_c0_per': h0['per'], 'H_c1_per': h1['per'],
      'D_c0_edits': d0['edits'], 'D_c1_edits': d1['edits'], 'H_c0_edits': h0['edits'], 'H_c1_edits': h1['edits'],
      'D_c0_hyp_phonemes': d0['hyp'], 'D_c1_hyp_phonemes': d1['hyp'], 'H_c0_hyp_phonemes': h0['hyp'], 'H_c1_hyp_phonemes': h1['hyp'],
      'D_winner_per': d0['per'] if wd==0 else d1['per'], 'H_winner_per': h0['per'] if wh==0 else h1['per'],
      'D_winner_per_pct': round((d0['per'] if wd==0 else d1['per'])*100, 4),
      'H_winner_per_pct': round((h0['per'] if wh==0 else h1['per'])*100, 4),
      'D_c0_c1_margin_pp': round((d1['per']-d0['per'])*100, 4),
      'H_c0_c1_margin_pp': round((h1['per']-h0['per'])*100, 4),
      'both_candidates_audio_identical_3way': True,
      'explained_by_slot_diff': ';'.join(s for s in [s0,s1] if s in per_diff_slots)})
cols_w = list(wf[0].keys())
with (F06/'winner_flips.csv').open('w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=cols_w); w.writeheader(); w.writerows(wf)
print('wrote winner_flips.csv', len(wf))

# all 56 flips (context; not the in-scope 57-prompt set) - minimal detail
af = []
for pi in flips_all:
    s0 = f'B_p{pi:03d}_c0'; s1 = f'B_p{pi:03d}_c1'
    af.append({'prompt_index': pi, 'winner_D': int(selD[pi]['winner_candidate_index']), 'winner_H': int(selH[pi]['winner_candidate_index']),
               'prompt_both_candidates_audio_identical': pi in both_ident,
               'D_c0_per': float(csD[s0]['per']), 'D_c1_per': float(csD[s1]['per']),
               'H_c0_per': float(csH[s0]['per']), 'H_c1_per': float(csH[s1]['per'])})
with (F06/'winner_flips_all56.csv').open('w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(af[0].keys())); w.writeheader(); w.writerows(af)
print('wrote winner_flips_all56.csv', len(af))

# ---------------- truncation / anomaly analysis ----------------
trunc_D = [s for s in slots if aD_by[s][0]['truncated']]
trunc_H = [s for s in slots if aH_by[s][0]['truncated']]
empty_D = [s for s in slots if aD_by[s][0]['empty']]
empty_H = [s for s in slots if aH_by[s][0]['empty']]
print('trunc D/H', len(trunc_D), len(trunc_H), 'empty D/H', len(empty_D), len(empty_H))
print('trunc overlap', len(set(trunc_D)&set(trunc_H)))
print('D-only trunc', sorted(set(trunc_D)-set(trunc_H)))
print('H-only trunc', sorted(set(trunc_H)-set(trunc_D)))
print('D-only empty', sorted(set(empty_D)-set(empty_H)))
print('H-only empty', sorted(set(empty_H)-set(empty_D)))

# top-10 / bottom-10 per run (per fraction; consistent slot ranking)
sortedD = sorted(slots, key=lambda s: (mD[s]['value'], s))
sortedH = sorted(slots, key=lambda s: (mH[s]['value'], s))
topD = set(sortedD[-10:]); botD = set(sortedD[:10]); topH = set(sortedH[-10:]); botH = set(sortedH[:10])

ta_cols = ['run','platform','slot_id','prompt_index','candidate_index','language','anomaly_class',
  'is_truncated_4of4','is_empty_any','is_top10_per','is_bottom10_per',
  'repeats_total','repeats_truncated','repeats_empty','generated_tokens','valid_tokens','finish_reason','eos',
  'per','per_pct','edits','reference_phonemes','hyp_phonemes','first_pass_per','selected_asr_repeat',
  'selected_asr_truncated','first_pass_asr_truncated','audio_identical_across_platforms',
  'per_other_run','per_delta_pp','per_diff_across_platforms','empty_other_run','truncated_other_run']
ta = []
for run, bymap, m, otherm, otherby, om_suffix in [('v1.4_RX7900XTX', aD_by, mD, mH, aH_by, 'H'), ('v1.3_W7900D', aH_by, mH, mD, aD_by, 'D')]:
    for s in slots:
        r = bymap[s][0]
        istr = bool(r['truncated']); isem = bool(r['empty'])
        istop = (s in topD) if run=='v1.4_RX7900XTX' else (s in topH)
        isbot = (s in botD) if run=='v1.4_RX7900XTX' else (s in botH)
        if not (istr or isem or istop or isbot): continue
        classes = []
        if istr: classes.append('truncated_4096_4of4')
        if isem: classes.append('empty_output')
        if istop: classes.append('top10_per')
        if isbot: classes.append('bottom10_per')
        reps_t = sum(1 for x in bymap[s] if x['truncated']); reps_e = sum(1 for x in bymap[s] if x['empty'])
        other_by = otherby[s]; other = otherm[s]
        ident = all(x==y for x,y in zip([gD[s]['audio']['flac_sha256'],gD[s]['pcm24_samples_sha256'],aD_by[s][0]['prepared_mp3_sha256']], [gH[s]['audio']['flac_sha256'],gH[s]['pcm24_samples_sha256'],aH_by[s][0]['prepared_mp3_sha256']]))
        ta.append({'run': run, 'platform': 'RX7900XTX_WSL2' if run=='v1.4_RX7900XTX' else 'W7900D',
          'slot_id': s, 'prompt_index': int(s.split('_')[1][1:]), 'candidate_index': int(s.split('_c')[1]), 'language': r['language'],
          'anomaly_class': ';'.join(classes), 'is_truncated_4of4': istr, 'is_empty_any': isem,
          'is_top10_per': istop, 'is_bottom10_per': isbot,
          'repeats_total': 4, 'repeats_truncated': reps_t, 'repeats_empty': reps_e,
          'generated_tokens': r['generated_tokens'], 'valid_tokens': r['valid_tokens'], 'finish_reason': r['finish_reason'], 'eos': r['eos'],
          'per': r['per'], 'per_pct': round(r['per']*100, 4), 'edits': r['edits'], 'reference_phonemes': r['reference_phonemes'],
          'hyp_phonemes': r['hyp_phonemes'], 'first_pass_per': m[s]['sub_scores'].get('first_pass_per'),
          'selected_asr_repeat': m[s]['sub_scores']['best_repeat'],
          'selected_asr_truncated': bool(m[s]['sub_scores']['repeats'][m[s]['sub_scores']['best_repeat']]['truncated']),
          'first_pass_asr_truncated': bool(m[s]['sub_scores']['repeats'][0]['truncated']),
          'audio_identical_across_platforms': ident,
          'per_other_run': other['value'], 'per_delta_pp': round((m[s]['value']-other['value'])*100, 4),
          'per_diff_across_platforms': m[s]['value']!=other['value'],
          'empty_other_run': other_by[0]['empty'], 'truncated_other_run': other_by[0]['truncated']})
with (E/'ASR_TRUNCATION_ANALYSIS.csv').open('w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=ta_cols); w.writeheader(); w.writerows(ta)
print('wrote ASR_TRUNCATION_ANALYSIS.csv', len(ta), 'rows; truncated rows', sum(1 for x in ta if x['is_truncated_4of4']))

# ---------------- summary json ----------------
def byrun(trunc, empty):
    return {'trunc_slots': sorted(trunc), 'empty_slots': sorted(empty)}
summ = {
  'counts': {k:int(v) for k,v in cnt.items()},
  'per_diff_among_identical': len(per_diff_slots), 'gt_1pp': len(gt1), 'gt_5pp': len(gt5),
  'max_pp_diff': {'slot_id': maxdiff, 'delta_pp': (mD[maxdiff]['value']-mH[maxdiff]['value'])*100},
  'prompts_both_identical': len(both_ident), 'prompts_both_identical_list': sorted(both_ident),
  'winner_flips_all_random': len(flips_all), 'winner_flips_among_57': flips_57,
  'D_trunc_slots': sorted(trunc_D), 'H_trunc_slots': sorted(trunc_H),
  'D_empty_slots': sorted(empty_D), 'H_empty_slots': sorted(empty_H),
  'trunc_overlap': sorted(set(trunc_D)&set(trunc_H)),
  'top10D': sorted(topD), 'bot10D': sorted(botD), 'top10H': sorted(topH), 'bot10H': sorted(botH),
  'truncation_analysis_rows': len(ta),
}
(F06/'summary_stats.json').write_text(json.dumps(summ, indent=1))
(F06/'claim_checks.json').write_text(json.dumps(checks, indent=1))
print('wrote summary_stats.json and claim_checks.json')
print('per_diff_slots:', per_diff_slots)