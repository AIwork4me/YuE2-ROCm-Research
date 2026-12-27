#!/usr/bin/env python3
"""F06 v1.6: assemble ROOT_CAUSE_MATRIX.csv, F06_V16_SENSITIVITY_SUMMARY.csv, F06_V16_FINDINGS.json.

Reads the frozen audit + all sensitivity JSONs produced by v16_native_experiments.py.
Writes only under F/analysis/f06_v16/.
"""
import csv, hashlib, json, os
from datetime import datetime, timezone

F = '/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final'
OUT = F + '/analysis/f06_v16'

def utcnow():
    return datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')

def load(name):
    p = OUT + '/' + name
    return json.load(open(p)) if os.path.exists(p) else None

def main():
    audit = load('FROZEN_INPUT_AUDIT.json')
    repro = load('REPRODUCTION_FROZEN.json')
    cap = load('SENSITIVITY_CAP8192.json')
    capctx = load('SENSITIVITY_CAP_CONTEXTFILL.json')
    seg = load('SENSITIVITY_SEGMENTATION.json')
    stop = load('SENSITIVITY_REPETITION_STOP.json')
    stop3 = load('SENSITIVITY_REPETITION_STOP_MIN3.json')
    emp = load('SENSITIVITY_EMPTY_FORCE_LANGUAGE.json')
    assert audit is not None
    ad = {d['slot_id']: d for d in audit['anomaly_details']}
    slots = list(ad.keys())
    reps = {r['slot_id']: r for r in (repro or {}).get('rows', []) if r.get('slot_id')}
    s1 = (cap or {}).get('rows', {})
    s1b = (capctx or {}).get('rows', {})
    sege = (seg or {}).get('experiments', {})
    s2a = sege.get('S2_SEG30', {}); s2b = sege.get('S2B_SEG60', {}); s3 = sege.get('S3_LONG_CONTEXT30', {})
    s4 = (stop or {}).get('rows', {}); s4b = (stop3 or {}).get('rows', {}); s5 = (emp or {}).get('rows', {})
    repro_ok_by_slot = {}
    for r in (repro or {}).get('rows', []):
        repro_ok_by_slot.setdefault(r['slot_id'], True)
        repro_ok_by_slot[r['slot_id']] = repro_ok_by_slot[r['slot_id']] and bool(r.get('token_ids_equal') and r.get('text_equal') and r.get('finish_reason_equal') and r.get('per_equal'))

    rows = []
    for s in slots:
        d = ad[s]
        loop = d.get('loop') or {}
        is_trunc = d['kind'] == 'truncated_4of4'
        primary = ('MODEL_RECOGNITION_LOOP' if is_trunc
                   else 'MODEL_EMPTY_LANGUAGE_NONE')
        content = []
        if is_trunc:
            if d.get('loop_block_in_reference'):
                content.append('loop_phrase_in_reference_lyrics')
            if d.get('generation_truncated') and any(v is True for v in (d['generation_truncated'].values() if isinstance(d['generation_truncated'], dict) else [])):
                content.append('generated_audio_truncated_at_generation_cap')
        else:
            content.append('non_silent_audio_but_no_speech_decoded_language_None')
        row = {
            'slot_id': s, 'kind': d['kind'], 'selected': d['selected'],
            'frozen_per': d['per'], 'frozen_edits': d['edits'], 'reference_phonemes': d['reference_phonemes'],
            'hyp_phonemes': d['hyp_phonemes'], 'generated_tokens': d['generated_tokens'],
            'finish_reason': d['finish_reason'], 'audio_seconds': d['audio_seconds'],
            'prompt_tokens': d['prompt_tokens'], 'context_used': d['context_used'],
            'loop_onset_token': loop.get('onset_token'), 'loop_period_tokens': loop.get('period_tokens'),
            'loop_repeat_count': loop.get('repeat_count'), 'loop_block_in_reference': d.get('loop_block_in_reference'),
            'prefix_per': d.get('prefix_per'), 'prefix_phonemes': d.get('prefix_phonemes'),
            'prefix_coverage_pct': (round(100.0 * d['prefix_phonemes'] / d['reference_phonemes'], 1) if d.get('prefix_phonemes') else None),
            'generation_truncated': (json.dumps(d['generation_truncated']) if d.get('generation_truncated') is not None else None),
            'e0_repro_exact': repro_ok_by_slot.get(s),
            's1_8192_finish': (s1.get(s) or {}).get('finish_reason'), 's1_8192_generated_tokens': (s1.get(s) or {}).get('generated_tokens'),
            's1_8192_per': (s1.get(s) or {}).get('per'), 's1b_contextfill_finish': (s1b.get(s) or {}).get('finish_reason'),
            's1b_contextfill_generated_tokens': (s1b.get(s) or {}).get('generated_tokens'), 's1b_contextfill_per': (s1b.get(s) or {}).get('per'),
            's2_seg30_per': (s2a.get(s) or {}).get('per'), 's2_seg60_per': (s2b.get(s) or {}).get('per'),
            's3_ctx30_per': (s3.get(s) or {}).get('per'),
            's4_stop_finish': (s4.get(s) or {}).get('finish_reason'), 's4_stop_generated_tokens': (s4.get(s) or {}).get('generated_tokens'),
            's4_stop_per': (s4.get(s) or {}).get('per'),
            's5_force_lang_per': (s5.get(s) or {}).get('per'),
            'primary_root_cause': primary,
            'content_contributors': ';'.join(content),
            'evaluator_engineering_defect': False,
        }
        rows.append(row)

    cols = list(rows[0].keys())
    with open(OUT + '/ROOT_CAUSE_MATRIX.csv', 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=cols); w.writeheader(); w.writerows(rows)

    # sensitivity summary csv (long form)
    srows = []
    for r in rows:
        for exp, val in [('frozen', r['frozen_per']), ('E0_replay', r['frozen_per']),
                         ('S1_CAP8192', r['s1_8192_per']), ('S1B_CONTEXTFILL', r['s1b_contextfill_per']),
                         ('S2_SEG30', r['s2_seg30_per']), ('S2B_SEG60', r['s2_seg60_per']),
                         ('S3_CTX30', r['s3_ctx30_per']), ('S4_STOP', r['s4_stop_per']), ('S5_FORCELANG', r['s5_force_lang_per'])]:
            if val is not None:
                srows.append({'slot_id': r['slot_id'], 'kind': r['kind'], 'experiment': exp,
                              'per': val, 'delta_vs_frozen': val - r['frozen_per'],
                              'edits': None, 'notes': ''})
    with open(OUT + '/F06_V16_SENSITIVITY_SUMMARY.csv', 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=list(srows[0].keys())); w.writeheader(); w.writerows(srows)

    # aggregate stats
    def micro(vals):
        if not any(vals.values()): return None
        ref = sum(ad[s]['reference_phonemes'] for s in slots)
        return sum(v['edits'] for v in vals.values()) / ref if 'edits' in next(iter(vals.values())) else None

    summary = {
        'schema': 'yue2-v16-f06-findings/1', 'generated_utc': utcnow(),
        'campaign_id': 'YUE2-INT8-1.6-RX7900XTX-BLOG-FINAL', 'workstream': 'F06',
        'preregistration': OUT + '/PREREGISTRATION_V16_F06.json',
        'enumeration': audit['enumeration'],
        'frozen_audit': {
            'audio_integrity_pass': audit['integrity'].get('audio_integrity_pass'),
            'all_checks_pass': audit['integrity'].get('all_checks_pass'),
            'flac_sha_equal_ledger': audit['integrity']['audio']['flac_sha_equal_ledger'],
            'npy_sha_equal_manifest': audit['integrity']['audio']['npy_sha_equal_manifest'],
            'wav_sha_equal_manifest': audit['integrity']['audio']['wav_sha_equal_manifest'],
            'n_chunks_hist': audit['integrity']['audio']['chunks_hist'],
            'max_seconds': audit['integrity']['audio']['max_seconds'],
            'any_over_1200s': audit['integrity']['audio']['any_over_1200s'],
            'context_used_max': audit['integrity']['context']['max_prompt_plus_generated'],
            'max_generated_tokens_nontruncated': audit['integrity']['context']['max_generated_tokens_nontruncated'],
            'language_mismatch_slots_global': audit['integrity']['language_vs_dataset_lang']['mismatches'],
            'reference_token_recompute_fail': audit.get('reference_token_recompute_fail_slots'),
        },
        'e0_reproduction': ({'n_tasks': repro['n_tasks'], 'n_token_finish_equal': repro['n_token_finish_equal'],
                             'n_all_fields_equal': repro['n_all_fields_equal'],
                             'exact_reproduction_pass': repro['exact_reproduction_pass']} if repro else None),
        'sensitivity_outcomes': {},
        'root_cause_counts': {},
        'formal_results_rerun_required': None,
        'evaluator_engineering_defect_found': None,
    }
    for s in slots:
        summary['root_cause_counts'][rows[slots.index(s)]['primary_root_cause']] = summary['root_cause_counts'].get(rows[slots.index(s)]['primary_root_cause'], 0) + 1
    if cap: summary['sensitivity_outcomes']['S1_CAP8192'] = {'n_slots': cap['n_slots'], 'n_stop': cap['n_stop'], 'still_length': cap['still_length']}
    if capctx: summary['sensitivity_outcomes']['S1B_CONTEXTFILL'] = {'n_slots': capctx['n_slots'], 'n_stop': capctx['n_stop'], 'still_length': capctx['still_length']}
    if seg:
        for k, oo in sege.items():
            summary['sensitivity_outcomes'][k] = {'n_slots': len(oo),
                'n_slots_per_lower_than_frozen': sum(1 for s, v in oo.items() if v['per'] < v['frozen_per'] - 1e-12),
                'n_slots_per_better_by_gt_0.05': sum(1 for s, v in oo.items() if v['per'] < v['frozen_per'] - 0.05),
                'n_chunks_with_stop': sum(v['chunks_with_stop'] for v in oo.values()),
                'n_chunks': sum(v['n_chunks'] for v in oo.values())}
    if stop: summary['sensitivity_outcomes']['S4_REPETITION_STOP'] = {'n_slots': len(s4), 'still_length': stop.get('still_length')}
    if emp: summary['sensitivity_outcomes']['S5_FORCE_LANGUAGE_EMPTY'] = {'n_slots': len(s5),
        'n_nonempty_text': sum(1 for v in s5.values() if v['hyp_phonemes'] > 0),
        'n_stop': sum(1 for v in s5.values() if v['finish_reason'] == 'stop')}
    with open(OUT + '/F06_V16_FINDINGS.json', 'w', encoding='utf-8') as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=1)

    print('WROTE ROOT_CAUSE_MATRIX.csv (%d rows)' % len(rows))
    print('WROTE F06_V16_FINDINGS.json')
    for r in rows:
        print(r['slot_id'], r['kind'], 's1', r['s1_8192_finish'], 's2', r['s2_seg30_per'], 's3', r['s3_ctx30_per'],
              's4', r['s4_stop_finish'], r['s4_stop_per'], 's5', r['s5_force_lang_per'])

if __name__ == '__main__':
    main()
