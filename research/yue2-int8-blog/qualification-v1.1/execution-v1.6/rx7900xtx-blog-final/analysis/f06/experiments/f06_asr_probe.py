#!/usr/bin/env python3
"""F06 ASR reproducibility probe on RX 7900 XTX (WSL2).

Reuses the frozen evaluator's PERScorer (mot_infer.eval_worker.PERScorer, the
exact class wsb_eval._worker instantiates) on the same pre-encoded MP3s that
v1.4 scored (state-v14/wsb/scores/B/audio/<id>/audio.mp3), with a caller-chosen
grouping and WSB_ROCM_ASR_BATCH setting.

Context: v1.4 recorded asr_internal_batch=1 for all 384 candidates (patch 0011,
max_inference_batch_size=WSB_ROCM_ASR_BATCH default 1).  v1.3 (W7900D) ran
without patch 0011, i.e. max_inference_batch_size=config.per.asr_batch_size=8.

Env required before launch (set in caller shell):
  WSB_ROCM_TORCH_OVERRIDE=1
  WSB_ROCM_ASR_BATCH=<1|8>
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

EVAL_ROOT = Path('/home/rocm/yue2-int8-blog-1.4/assets/wsb_eval_rocm')
SCORES = Path('/home/rocm/yue2-int8-blog-1.4/state-v14/wsb/scores/B')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--spec', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--phase', required=True)
    args = ap.parse_args()

    os.environ.setdefault('WSB_ROCM_TORCH_OVERRIDE', '1')
    sys.path.insert(0, str(EVAL_ROOT / 'src'))
    sys.path.insert(0, str(EVAL_ROOT / 'vendor'))
    from mot_infer.eval_worker import configure, PERScorer
    configure(EVAL_ROOT)
    import torch
    import transformers

    config = json.loads((EVAL_ROOT / 'configs/evaluation.json').read_text())
    rows = [json.loads(l) for l in open(SCORES / 'per_song.jsonl')]
    by_slot = {}
    for r in rows:
        by_slot['B_p%03d_c%d' % (r['prompt_index'], r['candidate_index'])] = r
    groups = json.loads(Path(args.spec).read_text())

    stamp = {
        'phase': args.phase,
        'machine': 'AMD Radeon RX 7900 XTX (gfx1100), WSL2 Ubuntu-24.04, ROCm 10.1.0',
        'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'python': sys.version.split()[0],
        'torch': torch.__version__,
        'transformers': transformers.__version__,
        'gpu': torch.cuda.get_device_name(0),
        'gcn_arch': torch.cuda.get_device_properties(0).gcnArchName,
        'hip': getattr(torch.version, 'hip', None),
        'WSB_ROCM_TORCH_OVERRIDE': os.environ.get('WSB_ROCM_TORCH_OVERRIDE'),
        'WSB_ROCM_ASR_BATCH': os.environ.get('WSB_ROCM_ASR_BATCH', '<unset>'),
        'config_per': config['per'],
        'evaluator_root': str(EVAL_ROOT),
    }

    torch.manual_seed(config['seed'])
    t0 = time.time()
    scorer = PERScorer(EVAL_ROOT, config)
    stamp['load_seconds'] = round(time.time() - t0, 1)
    stamp['rocm_asr_internal_batch'] = getattr(scorer, 'rocm_asr_internal_batch', None)

    out = {'stamp': stamp, 'groups': []}

    def save():
        tmp = Path(args.out).with_suffix('.tmp')
        tmp.write_text(json.dumps(out, ensure_ascii=False, indent=1))
        tmp.replace(args.out)

    save()
    for g in groups:
        slots = g['slots']
        gr = [by_slot[s] for s in slots]
        t1 = time.time()
        results = scorer.score_batch(gr)
        elapsed = time.time() - t1
        gl = {'name': g['name'], 'slots': slots, 'seconds': round(elapsed, 1), 'results': []}
        for s, res in zip(slots, results):
            reps = []
            for rep in res['asr_repeats']:
                raw = rep.get('raw_chunks') or []
                reps.append({
                    'repeat': rep['repeat'],
                    'per': rep['per'],
                    'edits': rep['edits'],
                    'hyp_phonemes': len(rep.get('phonemes') or []),
                    'language': rep.get('language'),
                    'text': rep.get('text'),
                    'raw_chunks': raw,
                    'truncated': any(c.get('finish_reason') == 'length' for c in raw),
                    'generated_tokens': sum(int(c.get('generated_tokens', 0)) for c in raw),
                    'finish_reasons': sorted({str(c.get('finish_reason')) for c in raw}),
                })
            gl['results'].append({
                'slot_id': s, 'id': gr[0]['id'] if len(gr) == 1 else by_slot[s]['id'],
                'per': res['per'], 'edits': res['edits'],
                'reference_phonemes': res['reference_phonemes'],
                'first_pass_edits': res.get('first_pass_edits'),
                'first_pass_per': res.get('first_pass_per'),
                'selected_asr_repeat': res.get('selected_asr_repeat'),
                'truncated_repeats': res.get('truncated_repeats'),
                'repeats': reps,
            })
        out['groups'].append(gl)
        save()
        print(json.dumps({'group': g['name'], 'seconds': round(elapsed, 1),
                          'summary': [(x['slot_id'], round(x['per'] * 100, 2), x['edits'])
                                      for x in gl['results']]}), flush=True)

    stamp['finished_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    save()
    print('DONE', args.out, flush=True)


if __name__ == '__main__':
    main()
