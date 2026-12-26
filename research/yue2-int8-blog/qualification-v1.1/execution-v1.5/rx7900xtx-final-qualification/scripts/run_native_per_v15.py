#!/usr/bin/env python3
"""F05 formal native ROCm vLLM PER runner (384 candidates x 4 repeats).

Run with the frozen evaluator metrics venv python 3.12.11:
  /home/rocm/yue2-int8-blog-1.4/assets/wsb_eval_rocm/.venvs/metrics/bin/python \
    E/scripts/run_native_per_v15.py --phase all

The GPU-level invocation is wrapped by E/scripts/v15_gpu_run.sh (flock).
Phases: prepare (qwen_asr.normalize_audios -> 16k mono npy), generate (vLLM 0.36 worker
subprocess in runtime-vllm101 py3.14), score (evaluator historical_per PerScorer), report.
Resumable/append-only: raw generation ledger + final scored ledger keyed (slot_id, repeat_index).
"""
import argparse, csv, hashlib, json, os, subprocess, sys, time
from pathlib import Path

ROOT = Path('/home/rocm/yue2-int8-blog-1.4')
E = ROOT/'repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.5/rx7900xtx-final-qualification'
D = ROOT/'repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.4/rx7900xtx-wsl2-int8-only'
STATE = ROOT/'state-v14/wsb'
EV = ROOT/'assets/wsb_eval_rocm'
RUNTIME = ROOT/'runtime-vllm101'
WAVDIR = RUNTIME/'f05_wavs'
RAW = E/'analysis/f05/native_raw_gen.jsonl'
FINAL = E/'asr_repeats_native_B.jsonl'
TASKS = E/'analysis/f05/native_tasks.jsonl'
WAVMAN = E/'analysis/f05/native_wavs_manifest.json'
SUMS = E/'analysis/f05/native_per_summary.json'
N = 4
BACKEND = 'native-vllm-rocm101-0.36.0'
WHEEL_SHA = 'efe645db1dc8a0f2262d358884c77264a90bec81ceca4e4c7764ed82eb7734f2'
WHEEL_NAME = 'vllm-0.36.0+rocm101-cp314-cp314-manylinux_2_34_x86_64.whl'
VLLM_COMMIT = '770a0d5eab903ce8c34f7fd24334cb190dabae94'
MODEL_REV = '7278e1e70fe206f11671096ffdd38061171dd6e5'
PROMPT_VARIANT = 'sdk'  # FINAL after probe: set by --prompt-variant

def load_slots():
    slots = list(csv.DictReader(open(D/'protocol/wsb_slots_B_384.csv')))
    return [{'ordinal': int(s['ordinal']), 'prompt_index': int(s['prompt_index']),
             'candidate_index': int(s['candidate_index']), 'seed': int(s['seed']), 'slot_id': s['slot_id']} for s in slots]

def load_asr_v14():
    by = {}
    for l in (D/'asr_repeats_B.jsonl').read_text().splitlines():
        if not l.strip(): continue
        r = json.loads(l); by.setdefault(r['slot_id'], []).append(r)
    return by

def load_receipts():
    out = {}
    for d in (STATE/'scores/B/receipts').iterdir():
        p = d/'per.json'
        if p.exists(): out[d.name] = json.loads(p.read_text())['result']
    return out

def slot_meta():
    slots = load_slots(); asr = load_asr_v14()
    rec_by_id = load_receipts()
    psong = [json.loads(l) for l in (STATE/'scores/B/per_song.jsonl').read_text().splitlines() if l.strip()]
    id2slot = {p['id']: 'B_p%03d_c%d' % (p['prompt_index'], p['candidate_index']) for p in psong}
    lang_by_slot = {id2slot[p['id']]: p.get('lang') for p in psong}
    rec = {id2slot[k]: v for k, v in rec_by_id.items() if k in id2slot}
    meta = {}
    for s in slots:
        sid = s['slot_id']; a0 = asr[sid][0]; rr = rec[sid]
        meta[sid] = {**s, 'lang': lang_by_slot.get(sid),
                     'audio_path': str(STATE/'eval_views/B'/sid/'audio.flac'),
                     'audio_sha256': a0['audio_sha256'], 'prepared_mp3_sha256': a0['prepared_mp3_sha256'],
                     'reference_phonemes': a0['reference_phonemes'], 'reference_lyrics': rr['reference_lyrics'],
                     'reference_tokens': rr['reference_tokens'],
                     'fallback_texts': [x['text'] for x in rr['asr_repeats']],
                     'fallback_pers': [x['per'] for x in rr['asr_repeats']],
                     'fallback_edits': [x['edits'] for x in rr['asr_repeats']],
                     'fallback_generated_tokens': [x['generated_tokens'] for x in asr[sid]],
                     'fallback_finish': [x['finish_reason'] for x in asr[sid]]}
    return meta

def phase_prepare(limit=0):
    from qwen_asr.inference.utils import normalize_audios, split_audio_into_chunks, SAMPLE_RATE, MAX_ASR_INPUT_SECONDS
    meta = slot_meta()
    WAVDIR.mkdir(parents=True, exist_ok=True)
    old = {}
    if WAVMAN.exists():
        old = {x['slot_id']: x for x in json.loads(WAVMAN.read_text())['slots']}
    out = []
    todo = [s['slot_id'] for s in load_slots()]
    if limit: todo = todo[:limit]
    t0 = time.time()
    for i, sid in enumerate(todo):
        m = meta[sid]; f = WAVDIR/(sid + '.npy')
        if f.exists() and sid in old and old[sid].get('audio_sha256') == m['audio_sha256']:
            out.append(old[sid]); continue
        wav = normalize_audios([m['audio_path']])[0]
        chunks = split_audio_into_chunks(wav, SAMPLE_RATE, MAX_ASR_INPUT_SECONDS)
        import numpy as np
        np.save(f, wav)
        rec = {'slot_id': sid, 'n_samples': int(wav.size), 'seconds': round(float(wav.size)/SAMPLE_RATE, 3),
               'chunks': len(chunks), 'npy': str(f), 'npy_sha256': hashlib.sha256(f.read_bytes()).hexdigest(),
               'audio_sha256': m['audio_sha256'], 'wav_sha256': hashlib.sha256(wav.astype('<f4').tobytes()).hexdigest(),
               'dtype': str(wav.dtype), 'peak': float(np.max(np.abs(wav)))}
        out.append(rec)
        if (i+1) % 25 == 0: print('prepare', i+1, '/', len(todo), 'elapsed', round(time.time()-t0,1), flush=True)
    WAVMAN.write_text(json.dumps({'schema':'yue2-v15-f05-native-wavs/1','sample_rate':SAMPLE_RATE,'slots':out,'n':len(out)}, indent=1))
    print('PREPARE_DONE', len(out), 'chunks_gt_1', sum(1 for x in out if x['chunks'] != 1), 'elapsed', round(time.time()-t0,1), flush=True)

def read_done_raw():
    done = set()
    if RAW.exists():
        for l in RAW.read_text().splitlines():
            if not l.strip(): continue
            try:
                r = json.loads(l)
                if 'error' not in r: done.add((r['slot_id'], int(r['repeat_index'])))
            except Exception: pass
    return done

def phase_generate(prompt_variant, limit=0, batch_repeats=1, only_slots=''):
    meta = slot_meta(); done = read_done_raw()
    slots = load_slots()
    if only_slots:
        want = set(x.strip() for x in only_slots.split(',') if x.strip())
        slots = [s for s in slots if s['slot_id'] in want]
    tasks = []
    for s in slots:
        sid = s['slot_id']
        for r in range(N):
            if (sid, r) in done: continue
            tasks.append({'slot_id': sid, 'repeat_index': r, 'prompt_variant': prompt_variant,
                          'wav_npy': str(WAVDIR/(sid + '.npy'))})
    if limit: tasks = tasks[:limit]
    TASKS.write_text('\n'.join(json.dumps(t) for t in tasks) + '\n')
    print('GENERATE tasks', len(tasks), 'already done', len(done), flush=True)
    if not tasks: return
    env = os.environ.copy()
    env.update({'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','TOKENIZERS_PARALLELISM':'false',
                'PYTHONUNBUFFERED':'1','VLLM_NO_USAGE_STATS':'1',
                'VLLM_CACHE_ROOT': str(RUNTIME/'vllm_cache'),
                'TORCHINDUCTOR_CACHE_DIR': str(RUNTIME/'inductor_cache'),
                'TRITON_CACHE_DIR': str(RUNTIME/'triton_cache'), 'XDG_CACHE_HOME': str(RUNTIME/'xdg_cache')})
    if batch_repeats > 1:
        cmd = [str(RUNTIME/'venv/bin/python'), str(E/'scripts/f05_vllm_worker_batch.py'),
               '--tasks', str(TASKS), '--out', str(RAW),
               '--engine-info', str(E/'analysis/f05/native_engine_info_batch.json'),
               '--batch-repeats', str(batch_repeats), '--max-tokens', '4096', '--max-model-len', '16384',
               '--gpu-mem', '0.85', '--kv-cache-memory-bytes', '2500000000']
        log = E/'analysis/f05/native_generate_batch.log'
    else:
        cmd = [str(RUNTIME/'venv/bin/python'), str(E/'scripts/f05_vllm_worker.py'),
               '--tasks', str(TASKS), '--out', str(RAW),
               '--engine-info', str(E/'analysis/f05/native_engine_info.json'),
               '--max-tokens', '4096', '--max-model-len', '16384', '--gpu-mem', '0.85',
               '--kv-cache-memory-bytes', '2500000000']
        log = E/'analysis/f05/native_generate.log'
    print('WORKER_CMD', ' '.join(cmd)[:500], flush=True)
    with log.open('a') as fh:
        rc = subprocess.call(cmd, env=env, stdout=fh, stderr=subprocess.STDOUT)
    print('WORKER_RC', rc, 'done_total', len(read_done_raw()), flush=True)
    if rc != 0: raise SystemExit(rc)

def phase_score(prompt_variant):
    sys.path.insert(0, str(EV/'vendor')); sys.path.insert(0, str(EV/'src'))
    import nltk
    nltk.data.path[:] = ['/home/rocm/yue2-int8-blog-1.4/assets/wsb_eval_rocm/evaluation_models/nltk_data']
    from historical_per import PerScorer, edit_distance
    from qwen_asr.inference.utils import parse_asr_output
    meta = slot_meta(); sc = PerScorer()
    raw = []
    for l in RAW.read_text().splitlines():
        if not l.strip(): continue
        try: raw.append(json.loads(l))
        except Exception: continue
    by = {}
    for r in raw:
        if 'error' in r: continue
        by[(r['slot_id'], int(r['repeat_index']))] = r
    print('score raw ok', len(by), 'errors', sum(1 for r in raw if 'error' in r), flush=True)
    rows = []; missing = []
    for s in load_slots():
        sid = s['slot_id']; m = meta[sid]
        ref = m['reference_tokens']
        if sc.tokens(m['reference_lyrics']) != ref:
            raise SystemExit('reference tokens mismatch for ' + sid)
        if len(ref) != m['reference_phonemes']: raise SystemExit('reference count mismatch ' + sid)
        for r in range(N):
            rr = by.get((sid, r))
            if rr is None: missing.append((sid, r)); continue
            lang, text = parse_asr_output(rr['text'], None)
            toks = sc.tokens(text); ed = edit_distance(toks, ref); per = ed/len(ref)
            fr = rr['finish_reason']; trunc = (fr == 'length')
            rows.append({'schema':'yue2-qual-asr-repeat/1', 'arm':'B',
                'asr_backend': BACKEND, 'native_prompt_variant': rr.get('prompt_variant', prompt_variant),
                'audio_sha256': m['audio_sha256'], 'prepared_mp3_sha256': m['prepared_mp3_sha256'],
                'campaign_id': 'YUE2-INT8-1.5-RX7900XTX-FINAL-QUALIFICATION',
                'candidate_index': s['candidate_index'], 'prompt_index': s['prompt_index'],
                'seed': s['seed'], 'slot_id': sid, 'repeat_index': r,
                'evaluator_id': 'wsb_metrics-2026.09.09.2-rocm101-patched-v14',
                'evaluator_identity': 'wsb_metrics-2026.09.09.2-rocm101-patched-v14',
                'evaluator_path': 'native-vllm-0.36.0+rocm101/Qwen3ASRForConditionalGeneration/offline-LLM.generate',
                'runtime_fingerprint': load_fingerprint(),
                'finish_reason': fr, 'eos': (not trunc), 'truncated': trunc,
                'generated_tokens': int(rr['generated_tokens']), 'valid_tokens': int(rr['generated_tokens']) if not trunc else 0,
                'chunks': 1, 'edits': int(ed), 'reference_phonemes': int(len(ref)), 'hyp_phonemes': int(len(toks)),
                'per': float(per), 'empty': len(toks) == 0, 'language': lang, 'error_class': None,
                'text': text, 'raw_text': rr['text'], 'elapsed_s': rr.get('elapsed_s'),
                'prompt_tokens': rr.get('prompt_tokens'), 'llm_token_ids': rr.get('token_ids'),
                'status': 'complete'})
    print('rows', len(rows), 'missing', len(missing), flush=True)
    tmp = FINAL.with_name(FINAL.name + '.tmp')
    tmp.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows))
    tmp.replace(FINAL)
    print('WROTE', FINAL, len(rows), flush=True)
    return rows, missing

def load_fingerprint():
    p = E/'analysis/f05/runtime_fingerprint.json'
    if p.exists(): return json.loads(p.read_text())['sha256']
    return None

def sha_fingerprint(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(',', ':')).encode()).hexdigest()

def main():
    global RAW
    ap = argparse.ArgumentParser()
    ap.add_argument('--phase', choices=['prepare','generate','score','all','status'], default='status')
    ap.add_argument('--prompt-variant', default=PROMPT_VARIANT)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--batch-repeats', type=int, default=1)
    ap.add_argument('--only-slots', default='')
    args = ap.parse_args()
    if args.batch_repeats > 1:
        RAW = E/'analysis/f05/native_raw_gen_batch.jsonl'
    if args.phase == 'status':
        print('raw', len(read_done_raw()), 'final exists', FINAL.exists())
        return
    if args.phase in ('prepare','all'): phase_prepare(args.limit)
    if args.phase in ('generate','all'): phase_generate(args.prompt_variant, args.limit, args.batch_repeats, args.only_slots)
    if args.phase in ('score','all'): phase_score(args.prompt_variant)

if __name__ == '__main__': main()