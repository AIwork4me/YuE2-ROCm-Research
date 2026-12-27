#!/usr/bin/env python3
"""F05: validate E/asr_repeats_native_B.jsonl (1536 rows) and compute PER tables + fallback comparison."""
import csv, json, math, statistics, sys
from pathlib import Path

ROOT = Path('/home/rocm/yue2-int8-blog-1.4')
E = ROOT/'repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.5/rx7900xtx-final-qualification'
D = ROOT/'repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.4/rx7900xtx-wsl2-int8-only'
F = E/'analysis/f05'

def load_jsonl(p):
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]

def main():
    rows = load_jsonl(E/'asr_repeats_native_B.jsonl')
    fb = load_jsonl(D/'asr_repeats_B.jsonl')
    print('native rows', len(rows), 'fallback rows', len(fb))
    rep = {}
    for r in rows: rep.setdefault(r['slot_id'], {})[r['repeat_index']] = r
    fbr = {}
    for r in fb: fbr.setdefault(r['slot_id'], {})[r['repeat_index']] = r
    slots = sorted(rep.keys(), key=lambda s: (rep[s][0]['prompt_index'], rep[s][0]['candidate_index']))
    errs = []
    if len(rows) != 1536: errs.append('rows %d != 1536' % len(rows))
    if len(slots) != 384: errs.append('slots %d != 384' % len(slots))
    for s in slots:
        if sorted(rep[s]) != [0,1,2,3]: errs.append('repeats incomplete ' + s)
        for i, r in rep[s].items():
            if r.get('status') != 'complete': errs.append('status ' + s)
            if r.get('per') is None or not math.isfinite(r['per']): errs.append('per ' + s)
            if r['per'] != r['edits']/r['reference_phonemes']: errs.append('per arithmetic ' + s)
    # canonical selection: min per, tie repeat index
    def canon(rmap):
        best = min(range(4), key=lambda i: (rmap[i]['per'], i))
        return best, rmap[best]
    nat = {s: canon(rep[s]) for s in slots}
    fal = {s: canon(fbr[s]) for s in slots}
    def summ(cmap):
        edits = sum(cmap[s][1]['edits'] for s in slots)
        ref = sum(cmap[s][1]['reference_phonemes'] for s in slots)
        pers = [cmap[s][1]['per'] for s in slots]
        return {'micro_per': edits/ref, 'micro_per_percent': 100*edits/ref, 'macro_mean_per': statistics.mean(pers),
                'median_per': statistics.median(pers), 'sum_edits': edits, 'sum_reference_phonemes': ref,
                'min_per': min(pers), 'max_per': max(pers)}
    sn = summ(nat); sf = summ(fal)
    comp = {'n_slots': len(slots), 'native_best': sn, 'fallback_best': sf}
    # agreement
    def texts_of(rm, best):
        return [rm[i].get('text','') for i in range(4)]
    te = sum(1 for s in slots if nat[s][1].get('text','') == fal[s][1].get('text',''))
    ph = sum(1 for s in slots if nat[s][1].get('hyp_phonemes') == fal[s][1].get('hyp_phonemes'))
    pe = sum(1 for s in slots if nat[s][1]['per'] == fal[s][1]['per'])
    bet = sum(1 for s in slots if nat[s][1]['per'] < fal[s][1]['per'])
    wor = sum(1 for s in slots if nat[s][1]['per'] > fal[s][1]['per'])
    eq = sum(1 for s in slots if nat[s][1]['per'] == fal[s][1]['per'])
    comp['agreement'] = {'best_text_exact': te, 'best_hyp_phonemes_equal': ph, 'best_per_exact': pe,
                          'native_better': bet, 'native_worse': wor, 'equal': eq}
    dels = [nat[s][1]['per'] - fal[s][1]['per'] for s in slots]
    comp['per_delta_native_minus_fallback'] = {'mean': statistics.mean(dels), 'median': statistics.median(dels),
        'min': min(dels), 'max': max(dels), 'abs_gt_0.01': sum(1 for d in dels if abs(d) > 0.01)}
    # truncation / empty
    def counts(rmap):
        tr = sum(1 for s in slots for i in range(4) if rmap[s][i]['truncated'])
        em = sum(1 for s in slots for i in range(4) if rmap[s][i]['empty'])
        return {'truncated_repeats': tr, 'empty_repeats': em,
                'slots_any_truncated': sum(1 for s in slots if any(rmap[s][i]['truncated'] for i in range(4))),
                'slots_all_truncated': sum(1 for s in slots if all(rmap[s][i]['truncated'] for i in range(4)))}
    comp['native_counts'] = counts(rep); comp['fallback_counts'] = counts(fbr)
    # repeat determinism
    det = sum(1 for s in slots if len(set(rep[s][i]['text'] for i in range(4))) == 1)
    comp['native_all4_text_identical_slots'] = det
    comp['native_distinct_text_slots'] = sum(1 for s in slots if len(set(rep[s][i]['text'] for i in range(4))) > 1)
    comp['native_best_repeat_hist'] = {str(i): sum(1 for s in slots if nat[s][0] == i) for i in range(4)}
    comp['errors'] = errs
    (F/'native_per_report.json').write_text(json.dumps(comp, indent=1, ensure_ascii=False))
    # candidate PER table
    with open(E/'asr_native_per_candidates.csv', 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        w.writerow(['slot_id','prompt_index','candidate_index','lang','reference_phonemes','edits','per','hyp_phonemes',
                    'generated_tokens','finish_reason','truncated','empty','best_repeat_index','all4_identical',
                    'fallback_per','fallback_edits','per_delta_native_minus_fallback'])
        for s in slots:
            b = nat[s][1]; fb1 = fal[s][1]
            w.writerow([s, b['prompt_index'], b['candidate_index'], b.get('lang',''), b['reference_phonemes'], b['edits'],
                        '%.10f' % b['per'], b['hyp_phonemes'], b['generated_tokens'], b['finish_reason'], str(b['truncated']).lower(),
                        str(b['empty']).lower(), nat[s][0], str(det is not None and len(set(rep[s][i]['text'] for i in range(4))) == 1).lower(),
                        '%.10f' % fb1['per'], fb1['edits'], '%.10f' % (b['per']-fb1['per'])])
    print(json.dumps({'native_best': sn, 'fallback_best': sf, 'agreement': comp['agreement'],
                      'delta': comp['per_delta_native_minus_fallback'], 'native_counts': comp['native_counts'],
                      'fallback_counts': comp['fallback_counts'], 'all4_identical_slots': det, 'errors': errs[:10], 'n_errors': len(errs)}, indent=1))

if __name__ == '__main__': main()