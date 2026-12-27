#!/usr/bin/env python3
"""F04 v1.6: frozen SongBench / MuQ-MuLan / AllMusicCaps scores for the 48 V0 arms.
Mirrors mot_infer.eval_worker.run for non-PER metrics (same scorers, same config, same 192k mp3 audio, same order).
"""
import argparse, hashlib, json, sys, time, traceback
from pathlib import Path
ROOT = Path('/home/rocm/yue2-int8-blog-1.4')
F = ROOT/'repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final'
EV = ROOT/'assets/wsb_eval_rocm'
A = F/'analysis/f04_vae_v16'
Q = A/'quality'

sys.path[:0] = [str(EV/'src'), str(EV/'vendor')]
from mot_infer.eval_assets import digest
from mot_infer.extended_eval import save_result
from mot_infer.eval_worker import configure, MuLanScorer, AllMusicCapsScorer

def build_jobs(metric):
    per_song = {}
    for l in (ROOT/'state-v14/wsb/scores/B/per_song.jsonl').read_text().splitlines():
        if l.strip():
            r = json.loads(l); per_song[(r['prompt_index'], r['candidate_index'])] = r
    man = [json.loads(l) for l in (A/'latents_manifest_48.jsonl').read_text().splitlines() if l.strip()]
    rows = []
    for e in man:
        slot = e['id']; i = e['prompt_index']; c = e['candidate_index']
        base = per_song[(i, c)]
        mp3 = Q/'fallback_v0_audio'/(slot + '.mp3')
        row = {'id': base['id'], 'prompt_index': i, 'candidate_index': c, 'seed': base['seed'],
               'sample_id': base['sample_id'], 'clip_id': base['clip_id'], 'lang': base['lang'], 'cot': base['cot'],
               'control_lang': base['control_lang'], 'target': base['target'],
               'audio_path': str(mp3), 'audio_sha256': digest(mp3), 'v0_slot': slot}
        identity = hashlib.sha256(json.dumps({'metric': metric, 'v0_slot': slot, 'audio_sha256': row['audio_sha256'], 'target': row['target']}, sort_keys=True).encode()).hexdigest()
        row['identity'] = identity
        row['result_path'] = str(Q/'metrics_v0'/'receipts'/(slot + '.' + metric + '.json'))
        rows.append(row)
    return rows

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--metric', choices=['songbench','mulan','allmusiccaps'], required=True); a = ap.parse_args()
    metric = a.metric
    config = json.loads((EV/'configs/evaluation.json').read_text())
    jobs = build_jobs(metric)
    import torch
    torch.manual_seed(config['seed'])
    if metric != 'songbench': configure(EV)
    t0 = time.time()
    if metric == 'songbench':
        from mot_infer.evaluation import SongBench
        scorer = SongBench(EV)
    elif metric == 'mulan':
        scorer = MuLanScorer(EV, config)
    else:
        scorer = AllMusicCapsScorer(EV, config)
    load_s = time.time()-t0
    print(json.dumps({'metric': metric, 'load_s': round(load_s,1), 'gpu': torch.cuda.get_device_name()}), flush=True)
    out_path = Q/'metrics_v0'/(metric + '.jsonl')
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = {}
    if out_path.exists():
        for l in out_path.read_text().splitlines():
            if l.strip():
                r = json.loads(l); done[r['v0_slot']] = r
    with out_path.open('a') as fh:
        for idx, row in enumerate(jobs):
            slot = row['v0_slot']
            if slot in done: continue
            st = time.perf_counter()
            try:
                if digest(row['audio_path']) != row['audio_sha256']: raise ValueError('audio changed after prep')
                if metric == 'songbench':
                    scores = scorer.score(Path(row['audio_path']))
                    result = {'status': 'complete', 'scores': scores['songbench_raw'], **scores}
                    result['scores']['Global Avg'] = sum(scores['songbench_raw'].values())/7
                else:
                    result = scorer.score(row)
            except Exception as exc:
                result = {'status': 'failed', 'error': f'{type(exc).__name__}: {exc}', 'traceback': traceback.format_exc()}
            result['seconds'] = round(time.perf_counter()-st, 3)
            rec = {'v0_slot': slot, 'prompt_index': row['prompt_index'], 'candidate_index': row['candidate_index'], 'metric': metric, 'result': result}
            fh.write(json.dumps(rec, ensure_ascii=False) + '\n'); fh.flush()
            save_result(Path(row['result_path']), row['identity'], result)
            print(metric, idx+1, '/', len(jobs), slot, result['status'], round(result['seconds'],1), flush=True)
    print('METRIC DONE', metric, flush=True)

if __name__ == '__main__': raise SystemExit(main())