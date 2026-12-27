#!/usr/bin/env python3
"""F06 v1.6 native anomaly sensitivity experiments driver (metrics venv python 3.12).

Subcommands (one queue job each):
  repro_frozen  -- E0 exact frozen-protocol replay on 12 anomaly slots x4
  cap           -- S1 max_tokens 8192 (+ conditional S1B context fill)
  seg           -- S2 30s/60s chunking + S3 context-conditioned 30s chunking
  stop          -- S4 vLLM repetition_detection stopping criterion
  emptylang     -- S5 forced-language prompt for the 4 empty slots

All GPU work is executed by the single-GPU queue caller (state-v16/bin/v16q);
this driver only builds tasks, calls the vLLM worker subprocess (runtime-vllm101),
then rescoring with the frozen evaluator (PerScorer + parse_asr_output).
Frozen ledgers are read-only; outputs go to F/analysis/f06_v16 only.
"""
import argparse, csv, hashlib, json, os, subprocess, sys, time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

F = '/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final'
OUT = F + '/analysis/f06_v16'
RUNS = OUT + '/runs'
EV = '/home/rocm/yue2-int8-blog-1.4/assets/wsb_eval_rocm'
RUNTIME = '/home/rocm/yue2-int8-blog-1.4/runtime-vllm101'
VLLM_PY = RUNTIME + '/venv/bin/python'
WORKER = F + '/scripts/v16_native_worker.py'
STATE16 = '/home/rocm/yue2-int8-blog-1.4/state-v16'
RECEIPTS = '/home/rocm/yue2-int8-blog-1.4/state-v14/wsb/scores/B/receipts'
WAVDIR = RUNTIME + '/f05_wavs'
SDK = '<|im_start|>system\n<|im_end|>\n<|im_start|>user\n<|audio_start|><|audio_pad|><|audio_end|><|im_end|>\n<|im_start|>assistant\n'
SDK_SHA = hashlib.sha256(SDK.encode()).hexdigest()

sys.path.insert(0, EV + '/vendor'); sys.path.insert(0, EV + '/src')
os.environ.setdefault('NLTK_DATA', EV + '/evaluation_models/nltk_data')
import nltk
nltk.data.path[:] = [EV + '/evaluation_models/nltk_data']

def utcnow():
    return datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')

def wjson(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=1) + '\n')

def wjsonl(path, rows):
    with open(path, 'w', encoding='utf-8') as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + '\n')

def rjsonl(path):
    out = []
    for l in Path(path).read_text().splitlines():
        if l.strip():
            try: out.append(json.loads(l))
            except Exception: pass
    return out

# ---------- frozen inputs ----------
def load_frozen():
    rows = [json.loads(l) for l in open(F + '/asr_repeats_native_B.jsonl') if l.strip()]
    by = defaultdict(dict)
    for r in rows: by[r['slot_id']][r['repeat_index']] = r
    alltrunc = sorted(s for s, v in by.items() if all(x['truncated'] for x in v.values()))
    empty = sorted(s for s, v in by.items() if all(x['empty'] for x in v.values()))
    return rows, by, alltrunc, empty

def ref_tokens_for(sid, by):
    r = by[sid][0]
    pid = 'wsb_%03d_r%d_s%d' % (r['prompt_index'], r['candidate_index'], r['seed'])
    rec = json.load(open(RECEIPTS + '/' + pid + '/per.json'))['result']
    return rec['reference_tokens']

def _scorer():
    from historical_per import PerScorer, edit_distance
    return PerScorer(), edit_distance

def write_verdict(jobid, verdict, detail):
    if not jobid: return
    os.makedirs(STATE16 + '/verdicts', exist_ok=True)
    wjson(STATE16 + '/verdicts/' + jobid + '.json', {'verdict': verdict, 'utc': utcnow(), 'detail': detail})

def run_worker(tasks_path, out_path, info_path, label, timeout=7200):
    env = os.environ.copy()
    env.update({'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1', 'TOKENIZERS_PARALLELISM': 'false',
                'PYTHONUNBUFFERED': '1', 'VLLM_NO_USAGE_STATS': '1',
                'VLLM_CACHE_ROOT': RUNTIME + '/vllm_cache',
                'TORCHINDUCTOR_CACHE_DIR': RUNTIME + '/inductor_cache',
                'TRITON_CACHE_DIR': RUNTIME + '/triton_cache',
                'XDG_CACHE_HOME': RUNTIME + '/xdg_cache'})
    cmd = [VLLM_PY, WORKER, '--tasks', tasks_path, '--out', out_path, '--engine-info', info_path, '--label', label]
    log = RUNS + '/' + label + '_worker.log'
    print('WORKER_CMD', ' '.join(cmd), flush=True)
    with open(log, 'a') as fh:
        rc = subprocess.call(cmd, env=env, stdout=fh, stderr=subprocess.STDOUT, timeout=timeout)
    print('WORKER_RC', rc, 'log', log, flush=True)
    if rc != 0: raise SystemExit('worker failed rc=%d' % rc)

def annotate(raw, sc, ed, refs, user_language=None):
    """Frozen scoring semantics on a raw-gen record."""
    from qwen_asr.inference.utils import parse_asr_output
    lang, text = parse_asr_output(raw['text'], user_language)
    toks = sc.tokens(text)
    edi = ed(toks, refs)
    return {'task_id': raw['task_id'], 'slot_id': raw.get('slot_id'), 'repeat_index': raw.get('repeat_index'),
            'chunk_index': raw.get('chunk_index'), 'finish_reason': raw.get('finish_reason'),
            'generated_tokens': raw.get('generated_tokens'), 'prompt_tokens': raw.get('prompt_tokens'),
            'elapsed_s': raw.get('elapsed_s'), 'language': lang, 'hyp_phonemes': len(toks),
            'edits': edi, 'per': edi / len(refs), 'text_chars': len(text)}

# ---------- E0: exact frozen protocol replay ----------
def exp_repro(jobid):
    sc, ed = _scorer()
    rows, by, alltrunc, empty = load_frozen()
    anom = sorted(alltrunc + empty, key=lambda s: (by[s][0]['prompt_index'], by[s][0]['candidate_index']))
    tasks = []
    for sid in anom:
        for rep in range(4):
            tasks.append({'task_id': 'repro:%s:r%d' % (sid, rep), 'experiment': 'E0_REPRO_FROZEN',
                          'slot_id': sid, 'repeat_index': rep,
                          'wav_npy': WAVDIR + '/' + sid + '.npy', 'prompt': SDK,
                          'max_tokens': 4096, 'prompt_variant': 'sdk'})
    tp = RUNS + '/repro_frozen_tasks.jsonl'; wjsonl(tp, tasks)
    outp = RUNS + '/repro_frozen_raw.jsonl'
    run_worker(tp, outp, RUNS + '/repro_frozen_engine_info.json', 'repro_frozen', timeout=3600)
    rr = {r['task_id']: r for r in rjsonl(outp) if 'error' not in r}
    out_rows = []; nmatch = 0; nmatch_all = 0
    for t in tasks:
        sid = t['slot_id']; rep = t['repeat_index']; fr = by[sid][rep]; r = rr.get(t['task_id'])
        if r is None:
            out_rows.append({'task_id': t['task_id'], 'slot_id': sid, 'repeat_index': rep, 'missing': True}); continue
        tok_eq = r.get('token_ids') == fr['llm_token_ids']
        txt_eq = r.get('text') == fr['raw_text']
        fr_eq = r.get('finish_reason') == fr['finish_reason']
        gt_eq = r.get('generated_tokens') == fr['generated_tokens']
        a = annotate(r, sc, ed, ref_tokens_for(sid, by))
        per_eq = abs(a['per'] - fr['per']) < 1e-15
        ok = tok_eq and txt_eq and fr_eq and gt_eq and per_eq
        nmatch += int(tok_eq and fr_eq)
        nmatch_all += int(ok)
        out_rows.append({'task_id': t['task_id'], 'slot_id': sid, 'repeat_index': rep,
                         'token_ids_equal': tok_eq, 'text_equal': txt_eq, 'finish_reason_equal': fr_eq,
                         'generated_tokens_equal': gt_eq, 'per_equal': per_eq,
                         'generated_tokens': r.get('generated_tokens'), 'finish_reason': r.get('finish_reason'),
                         'per': a['per'], 'frozen_per': fr['per'], 'elapsed_s': r.get('elapsed_s')})
    summary = {'schema': 'yue2-v16-f06-repro-frozen/1', 'utc': utcnow(), 'n_tasks': len(tasks),
               'n_returns': len(rr), 'n_token_finish_equal': nmatch, 'n_all_fields_equal': nmatch_all,
               'exact_reproduction_pass': nmatch == len(tasks),
               'rows': out_rows}
    wjson(OUT + '/REPRODUCTION_FROZEN.json', summary)
    with open(OUT + '/REPRODUCTION_FROZEN.csv', 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=list(out_rows[0].keys())); w.writeheader(); w.writerows(out_rows)
    verdict = 'E0_REPRO_PASS' if nmatch == len(tasks) else 'E0_REPRO_FAIL'
    write_verdict(jobid, verdict, {'n_tasks': len(tasks), 'n_token_finish_equal': nmatch, 'n_all_fields_equal': nmatch_all})
    print('E0 verdict', verdict, nmatch, '/', len(tasks), 'allfields', nmatch_all, flush=True)

# ---------- S1: larger decode cap ----------
def exp_cap(jobid):
    sc, ed = _scorer()
    rows, by, alltrunc, empty = load_frozen()
    tasks = [{'task_id': 'cap8192:%s' % s, 'experiment': 'S1_CAP8192', 'slot_id': s, 'repeat_index': 0,
              'wav_npy': WAVDIR + '/' + s + '.npy', 'prompt': SDK, 'max_tokens': 8192, 'prompt_variant': 'sdk'}
             for s in alltrunc]
    tp = RUNS + '/cap8192_tasks.jsonl'; wjsonl(tp, tasks)
    outp = RUNS + '/cap8192_raw.jsonl'
    run_worker(tp, outp, RUNS + '/cap8192_engine_info.json', 'cap8192', timeout=5400)
    recs = {r['task_id']: r for r in rjsonl(outp) if 'error' not in r}
    out = {}; still = []
    for s in alltrunc:
        r = recs['cap8192:' + s]; fr = by[s][0]
        a = annotate(r, sc, ed, ref_tokens_for(s, by))
        prefix_eq = r['token_ids'][:4096] == fr['llm_token_ids']
        a.update({'frozen_per': fr['per'], 'frozen_generated_tokens': fr['generated_tokens'],
                  'prefix4096_equal': prefix_eq, 'frozen_finish_reason': fr['finish_reason']})
        out[s] = a
        if r['finish_reason'] != 'stop': still.append(s)
    summary = {'schema': 'yue2-v16-f06-sensitivity-cap/1', 'utc': utcnow(),
               'experiment': 'S1_CAP8192', 'max_tokens': 8192,
               'n_slots': len(alltrunc), 'n_stop': len(alltrunc) - len(still), 'still_length': still,
               'rows': out}
    wjson(OUT + '/SENSITIVITY_CAP8192.json', summary)
    print('S1 still_length', still, flush=True)

    s1b = None
    if still:
        tasks2 = []
        for s in still:
            pt = recs['cap8192:' + s]['prompt_tokens']
            mt = 16384 - int(pt) - 1
            tasks2.append({'task_id': 'capctx:%s' % s, 'experiment': 'S1B_CONTEXT_FILL', 'slot_id': s,
                           'repeat_index': 0, 'wav_npy': WAVDIR + '/' + s + '.npy', 'prompt': SDK,
                           'max_tokens': mt, 'prompt_variant': 'sdk'})
        tp2 = RUNS + '/capctx_tasks.jsonl'; wjsonl(tp2, tasks2)
        outp2 = RUNS + '/capctx_raw.jsonl'
        run_worker(tp2, outp2, RUNS + '/capctx_engine_info.json', 'capctx', timeout=5400)
        recs2 = {r['task_id']: r for r in rjsonl(outp2) if 'error' not in r}
        o2 = {}; still2 = []
        for s in still:
            r = recs2.get('capctx:' + s)
            if r is None: continue
            a = annotate(r, sc, ed, ref_tokens_for(s, by))
            a.update({'frozen_per': by[s][0]['per'], 'max_tokens_used': r.get('max_tokens'),
                      'prefix8192_equal': r['token_ids'][:8192] == recs['cap8192:' + s]['token_ids'],
                      'frozen_finish_reason': by[s][0]['finish_reason']})
            o2[s] = a
            if r['finish_reason'] != 'stop': still2.append(s)
        s1b = {'schema': 'yue2-v16-f06-sensitivity-cap-contextfill/1', 'utc': utcnow(),
               'experiment': 'S1B_CONTEXT_FILL', 'n_slots': len(still), 'n_stop': len(still) - len(still2),
               'still_length': still2, 'rows': o2}
        wjson(OUT + '/SENSITIVITY_CAP_CONTEXTFILL.json', s1b)
        print('S1B still_length', still2, flush=True)

    fixed = [s for s in alltrunc if out[s]['finish_reason'] == 'stop']
    if fixed:
        verdict = 'S1_CAP_FIXES_SOME'
    else:
        verdict = 'S1_CAP_NO_FIX'
    write_verdict(jobid, verdict, {'still_length_8192': still,
                                   's1b_still_length': (s1b or {}).get('still_length') if s1b else None})
    print('S1 verdict', verdict, flush=True)

# ---------- S2/S3: segmentation and long-audio context ----------
def exp_seg(jobid):
    import numpy as np
    from qwen_asr.inference.utils import split_audio_into_chunks, SAMPLE_RATE, parse_asr_output
    sc, ed = _scorer()
    rows, by, alltrunc, empty = load_frozen()
    anom = sorted(alltrunc + empty, key=lambda s: (by[s][0]['prompt_index'], by[s][0]['candidate_index']))
    refs = {s: ref_tokens_for(s, by) for s in anom}
    cdir = RUNS + '/chunks'; os.makedirs(cdir, exist_ok=True)
    manifest = {}
    for cs in (30.0, 60.0):
        tag = 'seg%d' % int(cs)
        for s in anom:
            wav = np.load(WAVDIR + '/' + s + '.npy')
            parts = split_audio_into_chunks(wav, SAMPLE_RATE, cs)
            lst = []
            for k, (cw, off) in enumerate(parts):
                p = cdir + '/%s__%s__c%02d.npy' % (tag, s, k)
                np.save(p, cw.astype(np.float32))
                lst.append({'chunk_index': k, 'offset_sec': round(float(off), 3),
                            'n_samples': int(cw.size), 'seconds': round(float(cw.size) / 16000.0, 3), 'npy': p})
            manifest.setdefault(tag, {})[s] = {'n_chunks': len(parts), 'chunks': lst}
            print(tag, s, len(parts), flush=True)
    wjson(OUT + '/SEGMENTATION_CHUNKS_MANIFEST.json', {'schema': 'yue2-v16-f06-segmentation-chunks/1',
                                                       'utc': utcnow(), 'chunk_sec': [30.0, 60.0],
                                                       'manifest': manifest})

    def chunk_tasks(tag, max_tok):
        ts = []
        for s in anom:
            for c in manifest[tag][s]['chunks']:
                ts.append({'task_id': '%s:%s:c%02d' % (tag, s, c['chunk_index']), 'experiment': tag.upper(),
                           'slot_id': s, 'repeat_index': 0, 'chunk_index': c['chunk_index'],
                           'wav_npy': c['npy'], 'prompt': SDK, 'max_tokens': max_tok, 'prompt_variant': 'sdk'})
        return ts

    summ = {'schema': 'yue2-v16-f06-sensitivity-seg/1', 'utc': utcnow(), 'experiments': {}}

    def score_seg(tag, ckey, tasks, rawpath):
        recs = {r['task_id']: r for r in rjsonl(rawpath) if 'error' not in r}
        out = {}
        for s in anom:
            parts = []; ch = []; lngs = []
            for c in manifest[ckey][s]['chunks']:
                tid = '%s:%s:c%02d' % (tag, s, c['chunk_index'])
                r = recs.get(tid)
                if r is None: continue
                lang, text = parse_asr_output(r['text'], None)
                parts.append(text); lngs.append(lang)
                ch.append({'chunk_index': c['chunk_index'], 'generated_tokens': r['generated_tokens'],
                           'finish_reason': r['finish_reason'], 'text_chars': len(text),
                           'language': lang, 'elapsed_s': r['elapsed_s']})
            comb = ' '.join(x.strip() for x in parts if x and x.strip())
            toks = sc.tokens(comb); edi = ed(toks, refs[s]); per = edi / len(refs[s])
            stops = sum(1 for x in ch if x['finish_reason'] == 'stop')
            out[s] = {'n_chunks': len(manifest[ckey][s]['chunks']), 'chunks_with_stop': stops,
                      'chunk_finish_reasons': [x['finish_reason'] for x in ch],
                      'combined_text_chars': len(comb), 'hyp_phonemes': len(toks), 'edits': edi,
                      'per': per, 'frozen_per': by[s][0]['per'], 'per_delta': per - by[s][0]['per'],
                      'chunks': ch}
        return out

    # S2a 30s
    t30 = chunk_tasks('seg30', 768); wjsonl(RUNS + '/seg30_tasks.jsonl', t30)
    run_worker(RUNS + '/seg30_tasks.jsonl', RUNS + '/seg30_raw.jsonl', RUNS + '/seg30_engine_info.json', 'seg30', timeout=5400)
    o30 = score_seg('seg30', 'seg30', t30, RUNS + '/seg30_raw.jsonl')
    summ['experiments']['S2_SEG30'] = o30

    # S2b 60s
    t60 = chunk_tasks('seg60', 1536); wjsonl(RUNS + '/seg60_tasks.jsonl', t60)
    run_worker(RUNS + '/seg60_tasks.jsonl', RUNS + '/seg60_raw.jsonl', RUNS + '/seg60_engine_info.json', 'seg60', timeout=5400)
    o60 = score_seg('seg60', 'seg60', t60, RUNS + '/seg60_raw.jsonl')
    summ['experiments']['S2B_SEG60'] = o60

    # S3: context-conditioned 30s chunks. context = previous chunk parsed text from S2a results
    recs30 = {r['task_id']: r for r in rjsonl(RUNS + '/seg30_raw.jsonl') if 'error' not in r}
    tctx = []
    for s in anom:
        prev = None
        for c in manifest['seg30'][s]['chunks']:
            k = c['chunk_index']
            if k == 0:
                p = SDK
            else:
                rprev = recs30.get('seg30:%s:c%02d' % (s, k - 1))
                prev = parse_asr_output(rprev['text'], None)[1].strip() if rprev else ''
                p = SDK.replace('<|im_start|>system\n<|im_end|>', '<|im_start|>system\n' + prev + '<|im_end|>', 1)
            tctx.append({'task_id': 'ctx30:%s:c%02d' % (s, k), 'experiment': 'S3_LONG_CONTEXT30',
                         'slot_id': s, 'repeat_index': 0, 'chunk_index': k,
                         'wav_npy': c['npy'], 'prompt': p, 'max_tokens': 768, 'prompt_variant': 'sdk_ctx30'})
    wjsonl(RUNS + '/ctx30_tasks.jsonl', tctx)
    run_worker(RUNS + '/ctx30_tasks.jsonl', RUNS + '/ctx30_raw.jsonl', RUNS + '/ctx30_engine_info.json', 'ctx30', timeout=5400)
    octx = score_seg('ctx30', 'seg30', tctx, RUNS + '/ctx30_raw.jsonl')
    summ['experiments']['S3_LONG_CONTEXT30'] = octx

    wjson(OUT + '/SENSITIVITY_SEGMENTATION.json', summ)
    # flat csv
    with open(OUT + '/SENSITIVITY_SEGMENTATION.csv', 'w', newline='', encoding='utf-8') as fh:
        fields = ['experiment', 'slot_id', 'n_chunks', 'chunks_with_stop', 'combined_text_chars', 'hyp_phonemes',
                  'edits', 'per', 'frozen_per', 'per_delta']
        w = csv.DictWriter(fh, fieldnames=fields); w.writeheader()
        for exp, oo in summ['experiments'].items():
            for s, v in oo.items():
                row = {'experiment': exp, 'slot_id': s, **{k: v.get(k) for k in fields[2:]}}
                w.writerow(row)
    write_verdict(jobid, 'SENSITIVITY_SEGMENTATION_COMPLETE', {'experiments': list(summ['experiments'].keys())})
    for exp in summ['experiments']:
        print(exp, 'micro', round(sum(v['edits'] for v in summ['experiments'][exp].values()) / sum(len(refs[s]) for s in anom), 4), flush=True)

# ---------- S4: repetition_detection stopping ----------
def exp_stop(jobid):
    sc, ed = _scorer()
    rows, by, alltrunc, empty = load_frozen()
    rd = {'min_pattern_size': 1, 'max_pattern_size': 24, 'min_count': 4}
    tasks = [{'task_id': 'stop:%s' % s, 'experiment': 'S4_REPETITION_STOP', 'slot_id': s,
              'repeat_index': 0, 'wav_npy': WAVDIR + '/' + s + '.npy', 'prompt': SDK,
              'max_tokens': 4096, 'repetition_detection': rd, 'prompt_variant': 'sdk'} for s in alltrunc]
    wjsonl(RUNS + '/stop_tasks.jsonl', tasks)
    run_worker(RUNS + '/stop_tasks.jsonl', RUNS + '/stop_raw.jsonl', RUNS + '/stop_engine_info.json', 'stop', timeout=5400)
    recs = {r['task_id']: r for r in rjsonl(RUNS + '/stop_raw.jsonl') if 'error' not in r}
    out = {}; still = []
    for s in alltrunc:
        r = recs.get('stop:' + s)
        if r is None: continue
        a = annotate(r, sc, ed, ref_tokens_for(s, by))
        a.update({'frozen_per': by[s][0]['per'], 'repetition_detection': rd,
                  'stop_rule': 'vLLM RepetitionDetectionParams(min_pattern_size=1,max_pattern_size=24,min_count=4)',
                  'prefix_equal_until': next((i for i, (x, y) in enumerate(zip(r['token_ids'], by[s][0]['llm_token_ids'])) if x != y), min(len(r['token_ids']), len(by[s][0]['llm_token_ids']))),
                  'frozen_generated_tokens': by[s][0]['generated_tokens']})
        out[s] = a
        if r['finish_reason'] == 'length': still.append(s)
    summ = {'schema': 'yue2-v16-f06-sensitivity-repetition-stop/1', 'utc': utcnow(),
            'experiment': 'S4_REPETITION_STOP', 'rows': out, 'still_length': still}
    wjson(OUT + '/SENSITIVITY_REPETITION_STOP.json', summ)
    print('S4 still_length', still, flush=True)
    if still:
        rd2 = {'min_pattern_size': 1, 'max_pattern_size': 24, 'min_count': 3}
        t2 = [{'task_id': 'stop3:%s' % s, 'experiment': 'S4B_REPETITION_STOP_MIN3', 'slot_id': s, 'repeat_index': 0,
               'wav_npy': WAVDIR + '/' + s + '.npy', 'prompt': SDK, 'max_tokens': 4096,
               'repetition_detection': rd2, 'prompt_variant': 'sdk'} for s in still]
        wjsonl(RUNS + '/stop3_tasks.jsonl', t2)
        run_worker(RUNS + '/stop3_tasks.jsonl', RUNS + '/stop3_raw.jsonl', RUNS + '/stop3_engine_info.json', 'stop3', timeout=3600)
        recs2 = {r['task_id']: r for r in rjsonl(RUNS + '/stop3_raw.jsonl') if 'error' not in r}
        o2 = {}
        for s in still:
            r = recs2.get('stop3:' + s)
            if r is None: continue
            a = annotate(r, sc, ed, ref_tokens_for(s, by))
            a.update({'frozen_per': by[s][0]['per'], 'repetition_detection': rd2})
            o2[s] = a
        wjson(OUT + '/SENSITIVITY_REPETITION_STOP_MIN3.json', {'schema': 'yue2-v16-f06-sensitivity-repetition-stop-min3/1',
                                                               'utc': utcnow(), 'experiment': 'S4B_REPETITION_STOP_MIN3', 'rows': o2})
    write_verdict(jobid, 'SENSITIVITY_STOPPING_COMPLETE', {'still_length_min4': still})
    print('S4 done', flush=True)

# ---------- S5: forced language for empty slots ----------
def exp_emptylang(jobid):
    sc, ed = _scorer()
    rows, by, alltrunc, empty = load_frozen()
    prompt = SDK + 'language English<asr_text>'
    tasks = [{'task_id': 'emptylang:%s' % s, 'experiment': 'S5_FORCE_LANGUAGE_EMPTY', 'slot_id': s,
              'repeat_index': 0, 'wav_npy': WAVDIR + '/' + s + '.npy', 'prompt': prompt,
              'max_tokens': 4096, 'prompt_variant': 'sdk_force_language_English'} for s in empty]
    wjsonl(RUNS + '/emptylang_tasks.jsonl', tasks)
    run_worker(RUNS + '/emptylang_tasks.jsonl', RUNS + '/emptylang_raw.jsonl', RUNS + '/emptylang_engine_info.json', 'emptylang', timeout=3600)
    recs = {r['task_id']: r for r in rjsonl(RUNS + '/emptylang_raw.jsonl') if 'error' not in r}
    out = {}
    for s in empty:
        r = recs.get('emptylang:' + s)
        if r is None: continue
        refs = ref_tokens_for(s, by)
        a = annotate(r, sc, ed, refs, user_language='English')
        a['frozen_per'] = by[s][0]['per']
        a['prompt_kind'] = 'sdk + language English<asr_text>'
        out[s] = a
    wjson(OUT + '/SENSITIVITY_EMPTY_FORCE_LANGUAGE.json', {'schema': 'yue2-v16-f06-sensitivity-emptylang/1',
                                                           'utc': utcnow(), 'experiment': 'S5_FORCE_LANGUAGE_EMPTY', 'rows': out})
    write_verdict(jobid, 'SENSITIVITY_EMPTYLANG_COMPLETE', {'n_slots': len(empty)})
    for s, a in out.items(): print('emptylang', s, a['generated_tokens'], a['finish_reason'], a['hyp_phonemes'], round(a['per'], 4), flush=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('exp', choices=['repro_frozen', 'cap', 'seg', 'stop', 'emptylang'])
    ap.add_argument('--job-id', default='')
    a = ap.parse_args()
    os.makedirs(RUNS, exist_ok=True)
    {'repro_frozen': exp_repro, 'cap': exp_cap, 'seg': exp_seg, 'stop': exp_stop, 'emptylang': exp_emptylang}[a.exp](a.job_id)

if __name__ == '__main__':
    main()
