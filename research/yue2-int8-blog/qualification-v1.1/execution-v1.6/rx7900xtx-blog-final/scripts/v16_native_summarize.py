#!/usr/bin/env python3
"""F06 v1.6 result summarizer (CPU, reads F/analysis/f06_v16 outputs)."""
import json, os, sys

OUT = '/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final/analysis/f06_v16'

def L(name):
    p = OUT + '/' + name
    return json.load(open(p)) if os.path.exists(p) else None

def main():
    a = L('FROZEN_INPUT_AUDIT.json')
    if a:
        print('AUDIT integrity keys:', {k: a['integrity'].get(k) for k in ['audio_integrity_pass', 'context_ok', 'all_checks_pass']})
        print('audio:', a['integrity']['audio']['flac_sha_equal_ledger'], a['integrity']['audio']['npy_sha_equal_manifest'], a['integrity']['audio']['wav_sha_equal_manifest'])
    r = L('REPRODUCTION_FROZEN.json')
    if r:
        print('REPRO', r['n_tasks'], r['n_token_finish_equal'], r['n_all_fields_equal'], r['exact_reproduction_pass'])
    for name in ['SENSITIVITY_CAP8192.json', 'SENSITIVITY_CAP_CONTEXTFILL.json']:
        x = L(name)
        if x:
            print('\n==', name, '| n', x.get('n_slots'), 'stop', x.get('n_stop'), 'still', x.get('still_length'))
            for s, v in x['rows'].items():
                print(' ', s, 'finish', v['finish_reason'], 'gen', v['generated_tokens'], 'per', round(v['per'], 4), 'frozen', round(v['frozen_per'], 4))
    x = L('SENSITIVITY_SEGMENTATION.json')
    if x:
        for exp, oo in x['experiments'].items():
            print('\n==', exp)
            for s, v in oo.items():
                print(' ', s, 'nch', v['n_chunks'], 'stops', v['chunks_with_stop'], 'per', round(v['per'], 4), 'frozen', round(v['frozen_per'], 4),
                      'fr', ''.join('S' if f == 'stop' else ('L' if f == 'length' else '?') for f in v['chunk_finish_reasons']))
    for name in ['SENSITIVITY_REPETITION_STOP.json', 'SENSITIVITY_REPETITION_STOP_MIN3.json']:
        x = L(name)
        if x:
            print('\n==', name, 'still', x.get('still_length'))
            for s, v in x['rows'].items():
                print(' ', s, 'finish', v['finish_reason'], 'gen', v['generated_tokens'], 'per', round(v['per'], 4), 'frozen', round(v['frozen_per'], 4), 'peq', v.get('prefix_equal_until'))
    x = L('SENSITIVITY_EMPTY_FORCE_LANGUAGE.json')
    if x:
        print('\n== FORCE_LANGUAGE')
        for s, v in x['rows'].items():
            print(' ', s, 'finish', v['finish_reason'], 'gen', v['generated_tokens'], 'hyp', v['hyp_phonemes'], 'per', round(v['per'], 4), 'lang', v.get('language'))

if __name__ == '__main__':
    main()
