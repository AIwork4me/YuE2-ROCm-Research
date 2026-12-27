#!/usr/bin/env python3
"""F04 v1.6: formal Native ROCm vLLM PER for the 48 V0 arms (4 real ASR repeats).
Same protocol as v1.5 run_native_per_v15.py: qwen_asr normalize_audios -> 16k mono npy;
vLLM 0.36.0+rocm101 Qwen3-ASR-1.7B, sdk prompt, max_num_seqs=1 sequential, greedy max_tokens=4096;
historical_per PerScorer phoneme edit distance (same as v1.5 native PER).
"""
import argparse, hashlib, json, os, subprocess, sys, time
from pathlib import Path
ROOT = Path('/home/rocm/yue2-int8-blog-1.4')
F = ROOT/'repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final'
E = ROOT/'repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.5/rx7900xtx-final-qualification'
EV = ROOT/'assets/wsb_eval_rocm'
RUNTIME = ROOT/'runtime-vllm101'
A = F/'analysis/f04_vae_v16'
Q = A/'quality'
SCORES = ROOT/'state-v14/wsb/scores/B'
N = 4
BACKEND = 'native-vllm-rocm101-0.36.0'
WAVDIR = Q/'native_v0_wavs'
WAVMAN = Q/'native_v0_wav_manifest.json'
RAW = Q/'native_v0_raw_gen.jsonl'
TASKS = Q/'native_v0_tasks.jsonl'
FINAL = Q/'native_v0_per_repeats.jsonl'

def sha256_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''): h.update(c)
    return h.hexdigest()

def slots():
    return [json.loads(l) for l in (A/'latents_manifest_48.jsonl').read_text().splitlines() if l.strip()]

def meta():
    out = {}
    for e in slots():
        i = e['prompt_index']; c = e['candidate_index']; seed = [831001, 831019][c] + i
        p = SCORES/'receipts'/f'wsb_{i:03d}_r{c}_s{seed}'/'per.json'
        rr = json.loads(p.read_text())['result']
        flac = (E/'analysis/f03/runs/V0/start1'/(e['inherited_v15_latent_id'] + '.flac')) if e['inherited_v15'] else (A/'runs/V0/start1'/(e['id'] + '.flac'))
        out[e['id']] = {'slot_id': e['id'], 'prompt_index': i, 'candidate_index': c, 'seed': seed,
                        'audio_path': str(flac), 'audio_sha256': sha256_file(flac),
                        'reference_lyrics': rr['reference_lyrics'], 'reference_tokens': rr['reference_tokens'],
                        'reference_phonemes': rr['reference_phonemes']}
    return out

def phase_prepare(limit=0):
    from qwen_asr.inference.utils import normalize_audios, split_audio_into_chunks, SAMPLE_RATE, MAX_ASR_INPUT_SECONDS
    import numpy as np
    m = meta(); WAVDIR.mkdir(parents=True, exist_ok=True)
    out = []
    todo = list(m) if not limit else list(m)[:limit]
    t0 = time.time()
    for i, sid in enumerate(todo):
        f = WAVDIR/(sid + '.npy')
        wav = normalize_audios([m[sid]['audio_path']])[0]
        chunks = split_audio_into_chunks(wav, SAMPLE_RATE, MAX_ASR_INPUT_SECONDS)
        np.save(f, wav)
        out.append({'slot_id': sid, 'n_samples': int(wav.size), 'seconds': round(float(wav.size)/SAMPLE_RATE, 3),
                    'chunks': len(chunks), 'npy': str(f), 'npy_sha256': sha256_file(f),
                    'audio_sha256': m[sid]['audio_sha256'], 'wav_sha256': hashlib.sha256(wav.astype('<f4').tobytes()).hexdigest(),
                    'dtype': str(wav.dtype), 'peak': float(np.max(np.abs(wav)))})
        if (i+1) % 8 == 0: print('prepare', i+1, '/', len(todo), 'elapsed', round(time.time()-t0,1), flush=True)
    WAVMAN.write_text(json.dumps({'schema':'yue2-v16-f04-native-v0-wavs/1','sample_rate':SAMPLE_RATE,'slots':out,'n':len(out)}, indent=1))
    print('PREPARE_DONE', len(out), 'chunks_gt_1', sum(1 for x in out if x['chunks'] != 1), flush=True)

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

def phase_generate():
    done = read_done_raw()
    tasks = []
    for e in slots():
        sid = e['id']
        for r in range(N):
            if (sid, r) in done: continue
            tasks.append({'slot_id': sid, 'repeat_index': r, 'prompt_variant': 'sdk', 'wav_npy': str(WAVDIR/(sid + '.npy'))})
    TASKS.write_text('\n'.join(json.dumps(t) for t in tasks) + '\n')
    print('GENERATE tasks', len(tasks), 'already done', len(done), flush=True)
    if not tasks: return
    env = os.environ.copy()
    env.update({'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','TOKENIZERS_PARALLELISM':'false','PYTHONUNBUFFERED':'1','VLLM_NO_USAGE_STATS':'1',
                'VLLM_CACHE_ROOT': str(RUNTIME/'vllm_cache'), 'TORCHINDUCTOR_CACHE_DIR': str(RUNTIME/'inductor_cache'),
                'TRITON_CACHE_DIR': str(RUNTIME/'triton_cache'), 'XDG_CACHE_HOME': str(RUNTIME/'xdg_cache')})
    cmd = [str(RUNTIME/'venv/bin/python'), str(F/'scripts/f05_vllm_worker.py'), '--tasks', str(TASKS), '--out', str(RAW),
           '--engine-info', str(Q/'native_v0_engine_info.json'), '--max-tokens', '4096', '--max-model-len', '16384',
           '--gpu-mem', '0.85', '--kv-cache-memory-bytes', '2500000000']
    print('WORKER_CMD', ' '.join(cmd)[:700], flush=True)
    log = Q/'logs'/'native_v0_generate.log'; log.parent.mkdir(parents=True, exist_ok=True)
    with log.open('a') as fh: rc = subprocess.call(cmd, env=env, stdout=fh, stderr=subprocess.STDOUT)
    print('WORKER_RC', rc, 'done_total', len(read_done_raw()), flush=True)
    if rc != 0: raise SystemExit(rc)

def phase_score():
    sys.path.insert(0, str(EV/'vendor')); sys.path.insert(0, str(EV/'src'))
    import nltk
    nltk.data.path[:] = [str(EV/'evaluation_models/nltk_data')]
    from historical_per import PerScorer, edit_distance
    from qwen_asr.inference.utils import parse_asr_output
    m = meta(); sc = PerScorer()
    raw = []
    for l in RAW.read_text().splitlines():
        if l.strip():
            try: raw.append(json.loads(l))
            except Exception: pass
    by = {}; errs = 0
    for r in raw:
        if 'error' in r: errs += 1; continue
        by[(r['slot_id'], int(r['repeat_index']))] = r
    print('score raw ok', len(by), 'errors', errs, flush=True)
    rows = []; missing = []
    fp = json.loads((E/'analysis/f05/runtime_fingerprint.json').read_text())['sha256']
    for sid, mm in m.items():
        ref = mm['reference_tokens']
        if sc.tokens(mm['reference_lyrics']) != ref: raise SystemExit('reference tokens mismatch ' + sid)
        if len(ref) != mm['reference_phonemes']: raise SystemExit('reference count mismatch ' + sid)
        for r in range(N):
            rr = by.get((sid, r))
            if rr is None: missing.append((sid, r)); continue
            lang, text = parse_asr_output(rr['text'], None)
            toks = sc.tokens(text); ed = edit_distance(toks, ref); per = ed/len(ref)
            fr = rr['finish_reason']; trunc = (fr == 'length')
            rows.append({'schema':'yue2-qual-asr-repeat/1', 'arm':'B', 'asr_backend': BACKEND, 'native_prompt_variant': rr.get('prompt_variant', 'sdk'),
                'audio_sha256': mm['audio_sha256'], 'prepared_mp3_sha256': None,
                'campaign_id': 'YUE2-INT8-1.6-RX7900XTX-BLOG-FINAL', 'candidate_index': mm['candidate_index'], 'prompt_index': mm['prompt_index'],
                'seed': mm['seed'], 'slot_id': sid, 'repeat_index': r,
                'evaluator_id': 'wsb_metrics-2026.09.09.2-rocm101-patched-v14', 'evaluator_identity': 'wsb_metrics-2026.09.09.2-rocm101-patched-v14',
                'evaluator_path': 'native-vllm-0.36.0+rocm101/Qwen3ASRForConditionalGeneration/offline-LLM.generate', 'runtime_fingerprint': fp,
                'finish_reason': fr, 'eos': (not trunc), 'truncated': trunc, 'generated_tokens': int(rr['generated_tokens']),
                'valid_tokens': int(rr['generated_tokens']) if not trunc else 0, 'chunks': 1, 'edits': int(ed),
                'reference_phonemes': int(len(ref)), 'hyp_phonemes': int(len(toks)), 'per': float(per), 'empty': len(toks) == 0,
                'language': lang, 'error_class': None, 'text': text, 'raw_text': rr['text'], 'elapsed_s': rr.get('elapsed_s'),
                'prompt_tokens': rr.get('prompt_tokens'), 'llm_token_ids': rr.get('token_ids'), 'status': 'complete'})
    print('rows', len(rows), 'missing', len(missing), flush=True)
    tmp = FINAL.with_name(FINAL.name + '.tmp')
    tmp.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows)); tmp.replace(FINAL)
    print('WROTE', FINAL, len(rows), flush=True)

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--phase', choices=['prepare','generate','score','all'], required=True); a = ap.parse_args()
    if a.phase in ('prepare','all'): phase_prepare()
    if a.phase in ('generate','all'): phase_generate()
    if a.phase in ('score','all'): phase_score()