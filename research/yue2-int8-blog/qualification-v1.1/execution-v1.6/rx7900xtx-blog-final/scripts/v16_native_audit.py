#!/usr/bin/env python3
"""F06 v1.6 frozen-native anomaly audit (CPU only, frozen inputs read-only).

Outputs (F/analysis/f06_v16/):
  anomaly_enumeration.json, anomaly_enumeration.csv
  FROZEN_INPUT_AUDIT.json, FROZEN_INPUT_AUDIT_checks.csv
"""
import csv, hashlib, json, os, sys, time, unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timezone

F = '/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final'
OUT = F + '/analysis/f06_v16'
EV = '/home/rocm/yue2-int8-blog-1.4/assets/wsb_eval_rocm'
WAVDIR = '/home/rocm/yue2-int8-blog-1.4/runtime-vllm101/f05_wavs'
EVIEWS = '/home/rocm/yue2-int8-blog-1.4/state-v14/wsb/eval_views/B'
RECEIPTS = '/home/rocm/yue2-int8-blog-1.4/state-v14/wsb/scores/B/receipts'
sys.path.insert(0, EV + '/vendor'); sys.path.insert(0, EV + '/src')
os.environ.setdefault('NLTK_DATA', EV + '/evaluation_models/nltk_data')
import nltk
nltk.data.path[:] = [EV + '/evaluation_models/nltk_data']
import numpy as np

def utcnow():
    return datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')

def sha_file(p, bufsize=1 << 20):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        while True:
            b = f.read(bufsize)
            if not b: break
            h.update(b)
    return h.hexdigest()

def main():
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    rows = [json.loads(l) for l in open(F + '/asr_repeats_native_B.jsonl') if l.strip()]
    by = defaultdict(list)
    for r in rows: by[r['slot_id']].append(r)
    for v in by.values(): v.sort(key=lambda x: x['repeat_index'])
    cs = list(csv.DictReader(open(F + '/candidate_scores_B.csv')))
    cbd = {c['slot_id']: c for c in cs}
    nc = list(csv.DictReader(open(F + '/asr_native_per_candidates.csv')))
    ncd = {c['slot_id']: c for c in nc}
    sel192 = list(csv.DictReader(open(F + '/selected_192_B.csv')))
    man = json.load(open(F + '/analysis/f05/native_wavs_manifest.json'))
    ms = {s['slot_id']: s for s in man['slots']}

    # ---- enumeration from the frozen 1536-row ledger, independently ----
    alltrunc = sorted(s for s, v in by.items() if all(x['truncated'] for x in v))
    anytrunc = sorted(s for s, v in by.items() if any(x['truncated'] for x in v))
    parttrunc = sorted(set(anytrunc) - set(alltrunc))
    empty_any = sorted(s for s, v in by.items() if any(x['empty'] for x in v))
    zero_hyp = sorted(s for s, v in by.items() if all(x['hyp_phonemes'] == 0 for x in v))
    selected = sorted(c['slot_id'] for c in cs if c['selected'] == 'True')
    sel_trunc = sorted(set(selected) & set(alltrunc))
    sel_empty = sorted(set(selected) & set(empty_any))
    assert set(selected) == set(c['slot_id'] for c in sel192)
    assert len(rows) == 1536 and len(by) == 384
    assert all(len(v) == 4 for v in by.values())
    assert not parttrunc

    enum = {
        'schema': 'yue2-v16-f06-anomaly-enumeration/1',
        'generated_utc': utcnow(),
        'source_ledger': 'F/asr_repeats_native_B.jsonl (sha256 51c00f91...)',
        'n_rows': len(rows), 'n_slots': len(by),
        'repeats_per_slot': 4,
        'finish_reason_counts': dict(Counter(r['finish_reason'] for r in rows)),
        'eos_counts': dict(Counter(str(r['eos']) for r in rows)),
        'all4_identical_text': sum(1 for v in by.values() if all(x['text'] == v[0]['text'] for x in v)),
        'all4_identical_token_ids': sum(1 for v in by.values() if all(x['llm_token_ids'] == v[0]['llm_token_ids'] for x in v)),
        'all4_identical_per': sum(1 for v in by.values() if all(x['per'] == v[0]['per'] for x in v)),
        'truncated_repeats': sum(1 for r in rows if r['truncated']),
        'truncated_slots_4of4': alltrunc,
        'n_truncated_slots_4of4': len(alltrunc),
        'any_truncated_slots': anytrunc,
        'partial_truncated_slots': parttrunc,
        'empty_repeats': sum(1 for r in rows if r['empty']),
        'empty_slots': empty_any,
        'n_empty_slots': len(empty_any),
        'zero_hyp_phoneme_slots': zero_hyp,
        'empty_rows_generated_tokens': sorted(set(r['generated_tokens'] for r in rows if r['empty'])),
        'empty_rows_finish_reason': sorted(set(r['finish_reason'] for r in rows if r['empty'])),
        'selected_cohort': {'n_selected': len(selected), 'selected_equals_selected_192_csv': True,
                            'selected_truncated_4of4': sel_trunc, 'selected_empty': sel_empty},
        'crosscheck_asr_native_per_candidates': {
            'truncated_true_slots': sorted(c['slot_id'] for c in nc if c['truncated'] == 'true'),
            'empty_true_slots': sorted(c['slot_id'] for c in nc if c['empty'] == 'true'),
            'all4_identical_true': sum(1 for c in nc if c['all4_identical'] == 'true'),
            'matches_ledger': (sorted(c['slot_id'] for c in nc if c['truncated'] == 'true') == alltrunc and
                               sorted(c['slot_id'] for c in nc if c['empty'] == 'true') == empty_any and
                               sum(1 for c in nc if c['all4_identical'] == 'true') == 384)
        }
    }
    json.dump(enum, open(OUT + '/anomaly_enumeration.json', 'w'), ensure_ascii=False, indent=1)
    print('ENUM', len(alltrunc), len(empty_any), sel_trunc, sel_empty, flush=True)

    # ---- scoring helpers (frozen evaluator code) ----
    from historical_per import PerScorer, edit_distance
    from qwen_asr.inference.utils import parse_asr_output, detect_and_fix_repetitions
    sc = PerScorer()

    # dataset lang from per_song
    ps = [json.loads(l) for l in open('/home/rocm/yue2-int8-blog-1.4/state-v14/wsb/scores/B/per_song.jsonl') if l.strip()]
    lang_by_slot = {'B_p%03d_c%d' % (p['prompt_index'], p['candidate_index']): p.get('lang') for p in ps}
    gtrunc_by_slot = {'B_p%03d_c%d' % (p['prompt_index'], p['candidate_index']): p.get('generation_truncated') for p in ps}
    refl_by_slot = {'B_p%03d_c%d' % (p['prompt_index'], p['candidate_index']): p['target'].get('reference_lyrics', '') for p in ps}

    def receipt_for(r):
        pid = 'wsb_%03d_r%d_s%d' % (r['prompt_index'], r['candidate_index'], r['seed'])
        p = RECEIPTS + '/' + pid + '/per.json'
        return p, (json.load(open(p))['result'] if os.path.exists(p) else None)

    anom = alltrunc + empty_any

    # ---- structural checks over all 384 ----
    lang_map = Counter(); lang_mismatch = []
    i_ctx_max = 0; ctx_over = 0
    for s, v in by.items():
        r = v[0]
        dl = lang_by_slot.get(s)
        expect = 'Chinese' if dl == 'zh' else ('English' if dl == 'en' else None)
        if r['language'] == '':
            lang_map['empty_language'] += 1
        elif expect and r['language'] != expect:
            lang_mismatch.append((s, dl, r['language']))
        lang_map[(dl, r['language'])] += 1
        if r['prompt_tokens'] is not None and r['generated_tokens'] is not None:
            tot = r['prompt_tokens'] + r['generated_tokens']
            i_ctx_max = max(i_ctx_max, tot)
            if tot > 16384: ctx_over += 1

    # ---- audio integrity: manifest vs ledger, npy sha, real flac sha ----
    print('hashing npy + flac (all 384)...', flush=True)
    npy_ok = 0; npy_bad = []; flac_ok = 0; flac_bad = []; wavsha_ok = 0; wavsha_bad = []; peak_bad = []; sample_km1 = []
    for s in sorted(by):
        r = by[s][0]; m = ms.get(s)
        if m is None: npy_bad.append((s, 'no_manifest')); continue
        npyp = WAVDIR + '/' + s + '.npy'
        if os.path.exists(npyp):
            h = sha_file(npyp)
            if h == m['npy_sha256']: npy_ok += 1
            else: npy_bad.append((s, 'npy_sha'))
            if m.get('audio_sha256') == r['audio_sha256']: sample_km1.append(s)
            # structural: n_samples consistency
            arr = np.load(npyp)
            if int(arr.size) != int(m['n_samples']) or abs(arr.size / 16000.0 - m['seconds']) > 0.01:
                npy_bad.append((s, 'n_samples'))
            if abs(float(m['seconds']) - float(cbd[s]['audio_seconds'])) > 0.01:
                npy_bad.append((s, 'seconds_vs_candidate'))
            if not np.isfinite(arr).all(): npy_bad.append((s, 'nonfinite'))
            if float(np.max(np.abs(arr))) != float(m['peak']): peak_bad.append((s, 'peak_manifest'))
            del arr
        else:
            npy_bad.append((s, 'missing_npy'))
        fp = EVIEWS + '/' + s + '/audio.flac'
        if os.path.exists(fp):
            if sha_file(fp) == r['audio_sha256']: flac_ok += 1
            else: flac_bad.append((s, 'flac_sha'))
        else: flac_bad.append((s, 'missing_flac'))
        # wav sha over manifest wav_sha256 (needs npy load): skip expensive second load: compare using np.load once (below)
    print('npy_ok', npy_ok, 'flac_ok', flac_ok, 'elapsed', round(time.time()-t0, 1), flush=True)

    # wav sha check: load npy again (memory sequential) -> use np.load memmap? just load.
    wavsha_ok = 0; wavsha_bad = []
    for s in sorted(by):
        m = ms[s]
        arr = np.load(WAVDIR + '/' + s + '.npy')
        if hashlib.sha256(arr.astype('<f4').tobytes()).hexdigest() == m['wav_sha256']: wavsha_ok += 1
        else: wavsha_bad.append(s)
        del arr

    integrity = {
        'schema': 'yue2-v16-f06-frozen-input-audit/1', 'generated_utc': utcnow(),
        'audio': {
            'n_slots': 384, 'flac_sha_equal_ledger': flac_ok, 'flac_bad': flac_bad,
            'npy_sha_equal_manifest': npy_ok, 'npy_bad': npy_bad,
            'wav_sha_equal_manifest': wavsha_ok, 'wavsha_bad': wavsha_bad,
            'manifest_audio_sha_equal_ledger': len(sample_km1), 'peak_bad': peak_bad,
            'n_samples_total': sum(ms[s]['n_samples'] for s in by),
            'seconds_total': round(sum(ms[s]['seconds'] for s in by), 1),
            'chunks_hist': dict(Counter(ms[s]['chunks'] for s in by)),
            'max_seconds': max(ms[s]['seconds'] for s in by),
            'min_seconds': min(ms[s]['seconds'] for s in by),
            'any_over_1200s': any(ms[s]['seconds'] > 1200 for s in by),
        },
        'language_vs_dataset_lang': {'counts': {str(k): v for k, v in lang_map.items()}, 'mismatches': lang_mismatch},
        'context': {'max_prompt_plus_generated': i_ctx_max, 'n_over_16384': ctx_over,
                    'max_prompt_tokens': max(r['prompt_tokens'] for r in rows),
                    'max_generated_tokens_nontruncated': max(r['generated_tokens'] for r in rows if not r['truncated'])},
        'audio_integrity_pass': (flac_ok == 384 and npy_ok == 384 and wavsha_ok == 384 and not flac_bad and not npy_bad and not wavsha_bad and not peak_bad),
        'context_ok': ctx_over == 0,
        'language_mismatch_is_observation_only': True,
        'all_checks_pass': (flac_ok == 384 and npy_ok == 384 and wavsha_ok == 384 and not flac_bad and not npy_bad and not wavsha_bad and not peak_bad and ctx_over == 0)
    }
    print('integrity all_pass', integrity['all_checks_pass'], 'flac_bad', len(flac_bad), 'npy_bad', len(npy_bad), 'wavsha_bad', len(wavsha_bad), 'peak_bad', len(peak_bad), 'lang_mismatch', len(lang_mismatch), lang_mismatch[:5], 'ctx_over', ctx_over, flush=True)
    print('lang_map', dict(lang_map), flush=True)

    # ---- anomaly detail + loop analysis ----
    def suffix_loop(toks, max_period=60, min_reps=10):
        n = len(toks); best = None
        for p in range(1, min(max_period, n // min_reps) + 1):
            k = 0; i = n
            while i - p >= 0 and toks[i-p:i] == toks[i-2*p:i-p]:
                k += 1; i -= p
            if k >= min_reps and (best is None or i < best[0]):
                best = (i, p, k)
        return best

    detail = []
    for s in anom:
        v = by[s]; r = v[0]
        rp, rec = receipt_for(r)
        reft = rec['reference_tokens'] if rec else None
        refl = rec.get('reference_lyrics', '') if rec else refl_by_slot.get(s, '')
        hit = None
        if r['truncated']:
            hit = suffix_loop(r['llm_token_ids'])
        pref_txt = None; pref_per = None; loop_block = None; loop_in_ref = None
        if hit:
            i, p, k = hit
            import transformers
            from transformers import AutoTokenizer
            # tokenizer loaded once lazily below
            loop_block_tokens = r['llm_token_ids'][i:i+p]
            loop_block = loop_block_tokens
            # prefix quality computed after tokenizer load in separate block (see below)
        recomp = None
        try:
            lang2, txt2 = parse_asr_output(r['raw_text'], None)
            toks2 = sc.tokens(txt2)
            ed2 = edit_distance(toks2, reft) if reft is not None else None
            recomp = {'lang': lang2, 'text_equal': txt2 == r['text'], 'n_tokens': len(toks2),
                      'hyp_phonemes_equal': len(toks2) == r['hyp_phonemes'],
                      'edits': ed2, 'edits_equal': ed2 == r['edits'] if ed2 is not None else None}
        except Exception as e:
            recomp = {'error': repr(e)}
        # normalization / unusual chars
        t = r['text']; raw = r['raw_text']
        unusual = {'replacement_char': t.count('\ufffd') + raw.count('\ufffd'),
                   'control_chars_text': sum(1 for ch in t if unicodedata.category(ch) == 'Cc'),
                   'nfc_equals': unicodedata.normalize('NFC', t) == t,
                   'nfkc_equals': unicodedata.normalize('NFKC', t) == t}
        detail.append({
            'slot_id': s, 'prompt_index': r['prompt_index'], 'candidate_index': r['candidate_index'],
            'kind': 'truncated_4of4' if s in alltrunc else 'empty',
            'selected': cbd[s]['selected'] == 'True',
            'per': r['per'], 'edits': r['edits'], 'reference_phonemes': r['reference_phonemes'],
            'hyp_phonemes': r['hyp_phonemes'], 'generated_tokens': r['generated_tokens'],
            'finish_reason': r['finish_reason'], 'eos': r['eos'], 'language': r['language'],
            'dataset_lang': lang_by_slot.get(s), 'audio_seconds': ms[s]['seconds'],
            'prompt_tokens': r['prompt_tokens'], 'context_used': r['prompt_tokens'] + r['generated_tokens'],
            'text_chars': len(t), 'raw_text_chars': len(raw),
            'detect_fix_collapsed_chars': len(raw) - len(t),
            'reference_lyrics_chars': len(refl), 'reference_tokens_len': (len(reft) if reft is not None else None),
            'reference_phonemes_equal_receipt': (reft is not None and len(reft) == r['reference_phonemes']),
            'recomputed_parse_phoneme': recomp,
            'unusual_chars': unusual,
            'generation_truncated': gtrunc_by_slot.get(s),
            'loop': ({'onset_token': hit[0], 'period_tokens': hit[1], 'repeat_count': hit[2],
                      'onset_fraction': round(hit[0] / len(r['llm_token_ids']), 4)} if hit else None),
            'loop_block_tokens': loop_block,
        })
        print('detail', s, 'kind', detail[-1]['kind'], 'selected', detail[-1]['selected'], flush=True)

    # prefix PER + loop text in reference (needs tokenizer)
    try:
        from transformers import AutoTokenizer
        SNAP = EV + '/evaluation_models/hub/models--Qwen--Qwen3-ASR-1.7B/snapshots/7278e1e70fe206f11671096ffdd38061171dd6e5'
        tok = AutoTokenizer.from_pretrained(SNAP)
        for d in detail:
            hit = d['loop']
            if not hit: continue
            r = by[d['slot_id']][0]; reft = receipt_for(r)[1]['reference_tokens']
            i = hit['onset_token']; p = hit['period_tokens']
            pre_txt = tok.decode(r['llm_token_ids'][:i], skip_special_tokens=False)
            body = pre_txt.split('<asr_text>')[-1] if '<asr_text>' in pre_txt else pre_txt
            pt = sc.tokens(body); ed = edit_distance(pt, reft)
            block = tok.decode(r['llm_token_ids'][i:i+p], skip_special_tokens=False)
            d['prefix_text_chars'] = len(body)
            d['prefix_phonemes'] = len(pt)
            d['prefix_edits'] = ed
            d['prefix_per'] = ed / len(reft)
            d['loop_block_text'] = block
            d['loop_block_in_reference'] = block.strip().lower() in refl_by_slot.get(d['slot_id'], '').lower() if block.strip() else None
            print('prefix', d['slot_id'], round(d['prefix_per'], 4), repr(block)[:80], d['loop_block_in_reference'], flush=True)
    except Exception as e:
        print('PREFIX_ERR', repr(e), flush=True)

    # reference token recompute on all 384 + per recompute maybe anomalies only
    badref = []
    for s in by:
        r = by[s][0]
        refl = refl_by_slot.get(s, '')
        recp = RECEIPTS + '/wsb_%03d_r%d_s%d/per.json' % (r['prompt_index'], r['candidate_index'], r['seed'])
        if not os.path.exists(recp): badref.append(s); continue
        rec = json.load(open(recp))['result']
        if len(rec['reference_tokens']) != r['reference_phonemes']: badref.append(s + ':len')
        if sc.tokens(rec['reference_lyrics']) != rec['reference_tokens']: badref.append(s + ':tok')
    print('badref', len(badref), badref[:10], flush=True)

    audit = {'schema': 'yue2-v16-f06-frozen-audit/1', 'generated_utc': utcnow(), 'enumeration': enum,
             'integrity': integrity, 'anomaly_details': detail,
             'reference_token_recompute_fail_slots': badref,
             'elapsed_s': round(time.time() - t0, 1)}
    json.dump(audit, open(OUT + '/FROZEN_INPUT_AUDIT.json', 'w'), ensure_ascii=False, indent=1)

    # csv
    fields = ['slot_id','prompt_index','candidate_index','kind','selected','per','edits','reference_phonemes','hyp_phonemes',
              'generated_tokens','finish_reason','eos','language','dataset_lang','audio_seconds','prompt_tokens','context_used',
              'text_chars','raw_text_chars','detect_fix_collapsed_chars','reference_lyrics_chars','reference_tokens_len',
              'loop_onset_token','loop_period_tokens','loop_repeat_count','prefix_per','loop_block_in_reference','generation_truncated']
    with open(OUT + '/anomaly_enumeration.csv', 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=fields); w.writeheader()
        for d in detail:
            row = {k: d.get(k) for k in fields}
            row['loop_onset_token'] = d['loop']['onset_token'] if d.get('loop') else ''
            row['loop_period_tokens'] = d['loop']['period_tokens'] if d.get('loop') else ''
            row['loop_repeat_count'] = d['loop']['repeat_count'] if d.get('loop') else ''
            w.writerow(row)
    print('WROTE audit', round(time.time() - t0, 1), flush=True)

if __name__ == '__main__':
    main()
