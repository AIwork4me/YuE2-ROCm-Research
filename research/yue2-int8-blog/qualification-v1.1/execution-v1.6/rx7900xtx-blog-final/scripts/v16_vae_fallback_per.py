#!/usr/bin/env python3
"""F04 v1.6: frozen historical Transformers fallback PER on the 48 V0 arms (4 real ASR repeats).
Same evaluator path as v1.5 v15_vae_supp_per.py: PERScorer (wsb_eval_rocm metrics venv),
WSB_ROCM_TORCH_OVERRIDE=1, WSB_ROCM_ASR_BATCH=1, asr_repeats=4, max_new_tokens=4096.
V0 FLAC -> frozen wsb_eval ffmpeg libmp3lame -b:a 192k -> PERScorer.score_batch in chunks of 8.
"""
import argparse, hashlib, json, os, subprocess, sys, time
from pathlib import Path
ROOT = Path('/home/rocm/yue2-int8-blog-1.4')
F = ROOT/'repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final'
E = ROOT/'repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.5/rx7900xtx-final-qualification'
EVAL_ROOT = ROOT/'assets/wsb_eval_rocm'
A = F/'analysis/f04_vae_v16'
Q = A/'quality'
SCORES = ROOT/'state-v14/wsb/scores/B'

def sha256_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''): h.update(c)
    return h.hexdigest()

def slots():
    import os as _os
    mp = _os.environ.get('F04_MANIFEST', str(A/'latents_manifest_48.jsonl'))
    return [json.loads(l) for l in Path(mp).read_text().splitlines() if l.strip()]

def v0_flac(e):
    if e['inherited_v15']:
        return E/'analysis/f03/runs/V0/start1'/(e['inherited_v15_latent_id'] + '.flac')
    return A/'runs/V0/start1'/(e['id'] + '.flac')

def prep():
    mp3d = Q/'fallback_v0_audio'; mp3d.mkdir(parents=True, exist_ok=True)
    per_song = {}
    for l in (SCORES/'per_song.jsonl').read_text().splitlines():
        if l.strip():
            r = json.loads(l); per_song[(r['prompt_index'], r['candidate_index'])] = r
    ffmpeg = str(EVAL_ROOT/'bin'/'ffmpeg')
    recs = []
    for e in slots():
        slot = e['id']; pi = e['prompt_index']; ci = e['candidate_index']
        flac = v0_flac(e)
        if not flac.is_file(): raise SystemExit('missing V0 flac: ' + str(flac))
        mp3 = mp3d/(slot + '.mp3')
        subprocess.run([ffmpeg, '-nostdin', '-hide_banner', '-loglevel', 'error', '-y', '-i', str(flac),
                        '-codec:a', 'libmp3lame', '-b:a', '192k', str(mp3)], check=True)
        r = dict(per_song[(pi, ci)])
        r['audio_path'] = str(mp3); r['audio_sha256'] = sha256_file(mp3)
        r['v0_slot'] = slot; r['v0_source_flac_path'] = str(flac); r['v0_source_flac_sha256'] = sha256_file(flac)
        r.pop('metrics', None)
        recs.append(r)
    (Q/'fallback_v0_records.json').write_text(json.dumps(recs, ensure_ascii=False))
    print(json.dumps({'prep': 'ok', 'n': len(recs), 'mp3_dir': str(mp3d)}), flush=True)

def probe():
    os.environ.setdefault('WSB_ROCM_TORCH_OVERRIDE', '1')
    os.environ.setdefault('WSB_ROCM_ASR_BATCH', '1')
    sys.path.insert(0, str(EVAL_ROOT/'src')); sys.path.insert(0, str(EVAL_ROOT/'vendor'))
    from mot_infer.eval_worker import configure, PERScorer
    configure(EVAL_ROOT)
    import torch
    config = json.loads((EVAL_ROOT/'configs/evaluation.json').read_text())
    recs = json.loads((Q/'fallback_v0_records.json').read_text())
    torch.manual_seed(config['seed'])
    out = Q/'fallback_v0_per.json'
    done = {}
    if out.is_file():
        for x in json.loads(out.read_text())['results']: done[x['slot']] = x
    t0 = time.time(); scorer = PERScorer(EVAL_ROOT, config); load_s = time.time()-t0
    batch_size = int(config['per']['asr_batch_size'])
    t1 = time.time(); chunks = 0; results = [done[r['v0_slot']] for r in recs if r['v0_slot'] in done]
    todo = [r for r in recs if r['v0_slot'] not in done]
    for start in range(0, len(todo), batch_size):
        batch = todo[start:start+batch_size]
        tb = time.time()
        res = scorer.score_batch(batch)
        dt = time.time()-tb; chunks += 1
        for rec, r in zip(batch, res):
            r = dict(r); r['slot'] = rec['v0_slot']; r['batch_seconds'] = round(dt, 2); r['batch_size'] = len(batch)
            r['asr_internal_batch'] = getattr(scorer, 'rocm_asr_internal_batch', None)
            results.append(r); done[r['slot']] = r
        out.write_text(json.dumps({'schema': 'yue2-v16-vae-fallback-per-v0/1', 'evaluator': 'wsb_eval_rocm mot_infer.eval_worker.PERScorer', 'config': config['per'], 'load_seconds': round(load_s,1), 'score_seconds': round(time.time()-t1,1), 'n': len(results), 'results': results}, ensure_ascii=False))
        print('chunk', chunks, 'n', len(results), 'sec', round(dt,1), flush=True)
    summary = []
    for rec in recs:
        r = done[rec['v0_slot']]
        summary.append({'slot': rec['v0_slot'], 'prompt_index': rec['prompt_index'], 'candidate_index': rec['candidate_index'],
                        'per': r['per'], 'edits': r['edits'], 'reference_phonemes': r['reference_phonemes'],
                        'first_pass_per': r.get('first_pass_per'), 'selected_asr_repeat': r.get('selected_asr_repeat'),
                        'truncated_repeats': sum(1 for x in r['asr_repeats'] if x.get('truncated')),
                        'empty_repeats': sum(1 for x in r['asr_repeats'] if x.get('empty')),
                        'repeats': [{'per': x.get('per'), 'edits': x.get('edits'), 'truncated': x.get('truncated'), 'empty': x.get('empty'), 'generated_tokens': x.get('generated_tokens'), 'text': x.get('text')} for x in r['asr_repeats']]})
    (Q/'fallback_v0_per_summary.json').write_text(json.dumps({'schema': 'yue2-v16-vae-fallback-per-v0-summary/1', 'n': len(summary), 'results': summary}, ensure_ascii=False, indent=1))
    print('FALLBACK PER DONE n', len(results), 'load_s', round(load_s,1), 'score_s', round(time.time()-t1,1), flush=True)

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--mode', choices=['prep','probe'], required=True); a = ap.parse_args()
    (prep() if a.mode == 'prep' else probe())