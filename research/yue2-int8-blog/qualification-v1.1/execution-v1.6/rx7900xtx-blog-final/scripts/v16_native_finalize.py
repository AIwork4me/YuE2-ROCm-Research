#!/usr/bin/env python3
"""F06 v1.6 final verdict + sensitivity aggregates + rerun cost table."""
import csv, json, os
from datetime import datetime, timezone

F = '/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final'
O = F + '/analysis/f06_v16'

def L(n):
    return json.load(open(O + '/' + n))

def main():
    a = L('FROZEN_INPUT_AUDIT.json'); f = L('F06_V16_FINDINGS.json')
    seg = L('SENSITIVITY_SEGMENTATION.json')['experiments']
    stop = L('SENSITIVITY_REPETITION_STOP.json')['rows']
    emp = L('SENSITIVITY_EMPTY_FORCE_LANGUAGE.json')['rows']
    cap = L('SENSITIVITY_CAP8192.json')['rows']; capctx = L('SENSITIVITY_CAP_CONTEXTFILL.json')['rows']
    ad = {d['slot_id']: d for d in a['anomaly_details']}
    slots = list(ad); tr = [s for s in slots if ad[s]['kind'] == 'truncated_4of4']; em = [s for s in slots if ad[s]['kind'] == 'empty']
    ref = {s: ad[s]['reference_phonemes'] for s in slots}
    def micro(pm):
        return sum(pm[s] * ref[s] for s in pm) / sum(ref[s] for s in pm)

    m = {}
    m['frozen_all12'] = micro({s: ad[s]['per'] for s in slots})
    m['frozen_trunc8'] = micro({s: ad[s]['per'] for s in tr})
    m['frozen_empty4'] = micro({s: ad[s]['per'] for s in em})
    for k, v in [('S2_SEG30', seg['S2_SEG30']), ('S2B_SEG60', seg['S2B_SEG60']), ('S3_LONG_CONTEXT30', seg['S3_LONG_CONTEXT30'])]:
        m[k] = {'all12': micro({s: v[s]['per'] for s in slots}), 'trunc8': micro({s: v[s]['per'] for s in tr}), 'empty4': micro({s: v[s]['per'] for s in em})}
    m['S4_REPETITION_STOP'] = {'trunc8': micro({s: stop[s]['per'] for s in tr})}
    m['S5_FORCE_LANGUAGE_EMPTY'] = {'empty4': micro({s: emp[s]['per'] for s in em})}
    m['S1_CAP8192'] = {'trunc8': micro({s: cap[s]['per'] for s in tr})}
    m['S1B_CONTEXTFILL'] = {'trunc8': micro({s: capctx[s]['per'] for s in tr})}
    f['sensitivity_micro_per'] = {k: (round(v, 6) if isinstance(v, float) else {kk: round(vv, 6) for kk, vv in v.items()}) for k, v in m.items()}

    counts = {}
    for k, v in [('S2_SEG30', seg['S2_SEG30']), ('S2B_SEG60', seg['S2B_SEG60']), ('S3_LONG_CONTEXT30', seg['S3_LONG_CONTEXT30'])]:
        counts[k] = {'better_gt_0.01': sum(1 for s in slots if v[s]['per'] < ad[s]['per'] - 0.01),
                     'worse_gt_0.01': sum(1 for s in slots if v[s]['per'] > ad[s]['per'] + 0.01),
                     'n_chunks': sum(v[s]['n_chunks'] for s in slots),
                     'n_chunks_stop': sum(v[s]['chunks_with_stop'] for s in slots),
                     'n_chunks_length': sum(v[s]['n_chunks'] - v[s]['chunks_with_stop'] for s in slots)}
    counts['S4_REPETITION_STOP'] = {'better_gt_0.01': sum(1 for s in tr if stop[s]['per'] < ad[s]['per'] - 0.01),
                                     'worse_gt_0.01': sum(1 for s in tr if stop[s]['per'] > ad[s]['per'] + 0.01),
                                     'n_repetition_stops': sum(1 for s in tr if stop[s]['finish_reason'] == 'repetition')}
    counts['S5_FORCE_LANGUAGE_EMPTY'] = {'n_recovered_nonempty': sum(1 for s in em if emp[s]['hyp_phonemes'] > 0),
                                          'n_stop': sum(1 for s in em if emp[s]['finish_reason'] == 'stop')}
    f['sensitivity_counts'] = counts

    # ---- measured cost basis ----
    rows = [json.loads(l) for l in open(F + '/asr_repeats_native_B.jsonl') if l.strip()]
    by = {}
    for r in rows: by.setdefault(r['slot_id'], r)
    trset, emset = set(tr), set(em)
    sum_all = sum(r['elapsed_s'] for r in rows)
    sum_tr = sum(r['elapsed_s'] for r in rows if r['slot_id'] in trset)
    sum_em = sum(r['elapsed_s'] for r in rows if r['slot_id'] in emset)
    nontrunc = sum_all - sum_tr - sum_em
    n_load = 18.0
    cap_full = nontrunc + 32 * (411.3 / 8) + n_load
    stop_full = nontrunc + 12.0 + n_load
    fl_full = 1536 * (8.1 / 4) + 23.0
    # chunk scaling: 110 seg30 chunks for 12 slots / 3072.9 s; all audio 86728.7 s
    chunk30_full = 110 * 86728.7 / 3072.9
    seg30_pass = 57.0 * chunk30_full / 110
    seg30_overhead = 0.164 * chunk30_full * 4
    seg30_full = 4 * seg30_pass + seg30_overhead + 18.0
    chunk60_full = 57 * 86728.7 / 3072.9
    seg60_full = 4 * (41.6 * chunk60_full / 57) + 0.164 * chunk60_full * 4 + 18.0
    f['rerun_cost_estimates'] = {
        'basis': {'frozen_v15_measured_wall_s': 4748.0, 'frozen_v15_generation_sum_s': round(sum_all, 1), 'frozen_v15_gen_tokens': 640396,
                  'frozen_v15_non_anomaly_elapsed_s': round(nontrunc, 1), 'frozen_v15_truncated_elapsed_s': round(sum_tr, 1),
                  'frozen_v15_empty_elapsed_s': round(sum_em, 1),
                  'measured_S1_8192_per_call_s': round(411.3 / 8, 1), 'measured_S1B_contextfill_per_call_s': round(707.3 / 8, 1),
                  'measured_S4_stop_8_sum_s': 12.0, 'measured_S5_4_sum_s': 8.1,
                  'measured_S2_seg30_110_chunks_s': 57.0, 'measured_S2B_seg60_57_chunks_s': 41.6,
                  'measured_call_overhead_s': 0.164, 'engine_load_s': 18.0},
        'full_384x4_estimated': {
            'S1_CAP8192': {'seconds': round(cap_full), 'hours': round(cap_full / 3600, 2),
                           'note': 'non-anomaly 1504 calls as frozen (3765.2 s) + 32 x 51.4 s + load'},
            'S2_SEG30': {'seconds': round(seg30_full), 'hours': round(seg30_full / 3600, 2),
                         'n_chunks_per_pass': round(chunk30_full), 'n_calls': round(chunk30_full * 4),
                         'note': '4 passes; 3041-3160 chunks estimated from 110/3072.9 s scaling; 0.518 s/chunk + 0.164 s/call overhead'},
            'S2B_SEG60': {'seconds': round(seg60_full), 'hours': round(seg60_full / 3600, 2),
                          'n_chunks_per_pass': round(chunk60_full), 'n_calls': round(chunk60_full * 4)},
            'S4_REPETITION_STOP': {'seconds': round(stop_full), 'hours': round(stop_full / 3600, 2),
                                   'note': 'non-anomaly 1504 calls as frozen (3765.2 s) + 8 stopped slots 12.0 s + load'},
            'S5_FORCE_LANGUAGE': {'seconds': round(fl_full), 'hours': round(fl_full / 3600, 2),
                                   'note': '1536 calls at 2.025 s/call measured on 4 empties; assumes normal-slot cost unchanged (unverified)'}
        }
    }
    f['evaluator_engineering_defect_found'] = False
    f['formal_results_rerun_required'] = False
    f['verdict'] = 'F06_V16_COMPLETE_NO_EVALUATOR_DEFECT'
    f['verdict_line'] = ('Frozen v1.5 native PER is a faithful, reproducible property of the frozen protocol: 8 deterministic greedy '
                         'repetition loops (cap not the cause: 8192 and context-limit still length) + 4 empty language-None answers '
                         '(non-silent audio). Inputs, preprocessing, prompt, normalization, phoneme conversion and scoring '
                         'arithmetic pass 384/384. No evaluator engineering defect; no mandatory 384x4 rerun. Sensitivity arms '
                         'that would improve PER (30 s chunking, forced language, repetition stop) are new evaluator designs only: '
                         'not cherry-picked and not substituted into the frozen record.')
    f['rerun_recommendation'] = ('No rerun required under the frozen evaluator identity. If lead elects to adopt a new evaluator '
                                 'identity (e.g. native-vllm-rocm101-0.36.0__seg30-v16, ~2.3 h for 384x4; or '
                                 'native-vllm-rocm101-0.36.0__force-language-v16, ~0.9 h), the entire 384x4 native PER must be rerun '
                                 '(1536 slot-repeats; no partial replacement), selection recomputed, and downstream aggregates re-derived.')
    f['conditional_new_evaluator_identities'] = [
        {'identity': 'native-vllm-rocm101-0.36.0__seg30-v16', 'change': '30 s low-energy-boundary chunks; per-chunk greedy max_tokens 768; space-join parsed texts',
         'evidence': '12-anomaly micro 2.1785 -> 0.3040 (10/12 better; 7/110 chunks still hit length, all in p053/p101/p105); est 384x4 ~2.3 h'},
        {'identity': 'native-vllm-rocm101-0.36.0__force-language-v16', 'change': 'sdk prompt + language <dataset lang><asr_text>; all 384',
         'evidence': '4/4 empties recovered: PER 1.0 -> 0.1212/0.0303/0.3643/0.0228 (micro 0.1753); only tested on 4 empties; est 384x4 ~0.9 h'},
        {'identity': 'native-vllm-rocm101-0.36.0__repetition-stop-v16', 'change': 'vLLM RepetitionDetectionParams(1,24,4) sampling stop',
         'evidence': '8/8 loops stopped early, trunc8 micro 2.573->0.657 but mixed: 3 worse by >0.01 (p101,p103,p139); not recommended standalone'},
        {'identity': 'native-vllm-rocm101-0.36.0__cap8192-v16', 'change': 'max_tokens 8192 (+context fill)',
         'evidence': '0/8 fixed (still length); trunc8 micro 2.573->4.944->7.068 -> do not adopt'}
    ]
    f['what_remains_undone'] = [
        'No full 384x4 remeasurement was run for any sensitivity variant (deliberate: prereg says report to lead before launching a new evaluator rerun; lead did not request it).',
        'Only 12 anomaly slots were included in sensitivities; effects on the other 372 slots are untested (a new evaluator rerun would cover all 384).',
        'No audio listening/generation-level content analysis; song-content attribution is descriptive (lyric overlap, generation_truncated flag, RMS).',
        'Five non-anomaly global language-detection mismatches were logged but not investigated.']
    json.dump(f, open(O + '/F06_V16_FINDINGS.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    json.dump({'schema': 'yue2-v16-f06-verdict/1', 'utc': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
               'verdict': f['verdict'], 'verdict_line': f['verdict_line'],
               'evaluator_engineering_defect_found': False, 'formal_results_rerun_required': False,
               'n_anomalies': {'truncated_4of4': 8, 'empty': 4}, 'selected_anomalies': {'truncated': ['B_p103_c0', 'B_p139_c1'], 'empty': ['B_p120_c0']},
               'e0_exact_reproduction_pass': True, 'sensitivity_micro_per': f['sensitivity_micro_per'],
               'rerun_cost_estimates': f['rerun_cost_estimates']}, open(O + '/F06_V16_VERDICT.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)

    # add formal_rerun_required column to ROOT_CAUSE_MATRIX.csv
    mp = O + '/ROOT_CAUSE_MATRIX.csv'
    rr = list(csv.DictReader(open(mp, encoding='utf-8')))
    fields = list(rr[0].keys())
    if 'formal_rerun_required' not in fields:
        fields.append('formal_rerun_required')
    for r in rr: r['formal_rerun_required'] = 'False'
    with open(mp, 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=fields); w.writeheader(); w.writerows(rr)

    print('FINALIZE OK'); print(json.dumps(f['sensitivity_micro_per'], indent=1)[:1000])
    print(json.dumps(f['rerun_cost_estimates']['full_384x4_estimated'], indent=1))

if __name__ == '__main__': main()
