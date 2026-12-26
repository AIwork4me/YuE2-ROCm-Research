#!/usr/bin/env python3
"""F05 native vLLM batch-repeats worker: 4 repeats of ONE candidate per llm.generate call.

max_num_seqs=4 (or --batch-repeats), same prompt/audio/sampling per request, distinct request ids.
Appends raw records identical in schema to f05_vllm_worker.py (slot_id, repeat_index, text, ...).
Resumable: skips (slot_id, repeat_index) already complete in --out.
"""
import argparse, json, time, traceback
from pathlib import Path
import numpy as np

SNAP = '/home/rocm/yue2-int8-blog-1.4/assets/wsb_eval_rocm/evaluation_models/hub/models--Qwen--Qwen3-ASR-1.7B/snapshots/7278e1e70fe206f11671096ffdd38061171dd6e5'
AUDIO_PLACEHOLDER = '<|audio_start|><|audio_pad|><|audio_end|>'
PROMPTS = {
    'sdk': '<|im_start|>system\n<|im_end|>\n<|im_start|>user\n' + AUDIO_PLACEHOLDER + '<|im_end|>\n<|im_start|>assistant\n',
    'vllm': '<|im_start|>user\n' + AUDIO_PLACEHOLDER + '<|im_end|>\n<|im_start|>assistant\n',
}

def read_done(path):
    done = set()
    if path.exists():
        for line in path.read_text().splitlines():
            if not line.strip(): continue
            try:
                r = json.loads(line)
                if 'error' not in r: done.add((r['slot_id'], int(r['repeat_index'])))
            except Exception: pass
    return done

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tasks', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--engine-info', required=True)
    ap.add_argument('--batch-repeats', type=int, default=4)
    ap.add_argument('--max-tokens', type=int, default=4096)
    ap.add_argument('--max-model-len', type=int, default=16384)
    ap.add_argument('--gpu-mem', type=float, default=0.85)
    ap.add_argument('--kv-cache-memory-bytes', type=int, default=2500000000)
    ap.add_argument('--enforce-eager', action='store_true')
    ap.add_argument('--limit-slots', type=int, default=0)
    args = ap.parse_args()
    outp = Path(args.out); outp.parent.mkdir(parents=True, exist_ok=True)
    tasks = [json.loads(l) for l in Path(args.tasks).read_text().splitlines() if l.strip()]
    # unique slots in task order
    slot_order = []; seen = set()
    for t in tasks:
        if t['slot_id'] not in seen: slot_order.append(t['slot_id']); seen.add(t['slot_id'])
    if args.limit_slots: slot_order = slot_order[:args.limit_slots]
    done = read_done(outp)
    todo_slots = [s for s in slot_order if any((s, r) not in done for r in range(args.batch_repeats))]
    print('slots total', len(slot_order), 'todo', len(todo_slots), 'done pairs', len(done), flush=True)
    if not todo_slots: print('nothing to do', flush=True); return

    import torch, vllm
    from vllm import LLM, SamplingParams
    print('vllm', vllm.__version__, 'torch', torch.__version__, 'hip', torch.version.hip, flush=True)
    t0 = time.time()
    lk = dict(model=SNAP, dtype='bfloat16', gpu_memory_utilization=args.gpu_mem,
              max_model_len=args.max_model_len, max_num_seqs=args.batch_repeats, seed=0,
              enforce_eager=bool(args.enforce_eager), limit_mm_per_prompt={'audio': 1},
              enable_prefix_caching=False, disable_log_stats=False)
    if args.kv_cache_memory_bytes: lk['kv_cache_memory_bytes'] = args.kv_cache_memory_bytes
    llm = LLM(**lk)
    load_s = time.time() - t0
    print('ENGINE_LOADED_S', round(load_s, 1), flush=True)
    info = {'schema': 'yue2-v15-f05-vllm-engine-info-batch/1', 'load_seconds': load_s,
            'vllm_version': vllm.__version__, 'torch_version': torch.__version__, 'torch_hip': torch.version.hip,
            'python': __import__('sys').version, 'model_path': SNAP, 'dtype_arg': 'bfloat16',
            'gpu_memory_utilization': args.gpu_mem, 'max_model_len': args.max_model_len,
            'enforce_eager': bool(args.enforce_eager), 'enable_prefix_caching': False,
            'max_num_seqs': args.batch_repeats, 'batch_repeats': args.batch_repeats,
            'kv_cache_memory_bytes': args.kv_cache_memory_bytes}
    try: info['architectures'] = list(llm.model_config.architectures)
    except Exception as e: info['architectures_err'] = repr(e)
    try: info['device_name'] = torch.cuda.get_device_name(0)
    except Exception: pass
    try: info['gcnArchName'] = str(getattr(torch.cuda.get_device_properties(0), 'gcnArchName', None))
    except Exception: pass
    try:
        info['vllm_config_device'] = str(llm.llm_engine.vllm_config.device_config.device)
        info['vllm_config_world_size'] = int(llm.llm_engine.vllm_config.parallel_config.world_size)
    except Exception as e: info['vllm_config_err'] = repr(e)
    Path(args.engine_info).write_text(json.dumps(info, indent=1, default=str))
    print('ENGINE_INFO', json.dumps(info, default=str)[:1200], flush=True)

    sp = SamplingParams(temperature=0.0, max_tokens=args.max_tokens)
    t_start = time.time(); n_ok = n_err = 0; n_calls = 0
    by_slot = {t['slot_id']: t for t in tasks if t['slot_id'] in set(todo_slots)}
    with outp.open('a') as fh:
        for si, sid in enumerate(todo_slots):
            t = by_slot[sid]; v = t.get('prompt_variant', 'sdk')
            missing = [r for r in range(args.batch_repeats) if (sid, r) not in done]
            try:
                wav = np.load(t['wav_npy'])
                prompts = [{'prompt': PROMPTS[v], 'multi_modal_data': {'audio': [wav]}} for _ in missing]
                t1 = time.time()
                outs = llm.generate(prompts, sp, use_tqdm=False)
                dt = time.time() - t1; n_calls += 1
                if len(outs) != len(missing): raise RuntimeError('output count %d != %d' % (len(outs), len(missing)))
                for out, rep in zip(outs, missing):
                    ro = out.outputs[0]
                    rec = {'schema': 'yue2-v15-f05-vllm-raw-gen-batch/1', 'slot_id': sid, 'repeat_index': int(rep),
                           'prompt_variant': v, 'audio_seconds': float(wav.size)/16000.0,
                           'prompt_tokens': len(out.prompt_token_ids), 'generated_tokens': len(ro.token_ids),
                           'finish_reason': ro.finish_reason, 'text': ro.text, 'token_ids': list(ro.token_ids),
                           'elapsed_s': round(dt, 3), 'batch_call_elapsed_s': round(dt, 3), 'batch_size': len(missing),
                           'rtf_slot_amortized': round(dt / len(missing) / (float(wav.size)/16000.0), 5),
                           'num_cached_tokens': getattr(out, 'num_cached_tokens', None)}
                    fh.write(json.dumps(rec, ensure_ascii=False) + '\n'); fh.flush(); n_ok += 1
                print('BATCH', sid, 'reps', missing, 'tok', [len(o.outputs[0].token_ids) for o in outs],
                      [o.outputs[0].finish_reason for o in outs], 'call_s', round(dt,2), 'slot_elapsed', round(time.time()-t_start,1), flush=True)
            except Exception as e:
                n_err += 1
                for rep in missing:
                    rec = {'schema': 'yue2-v15-f05-vllm-raw-gen-batch/1', 'slot_id': sid, 'repeat_index': int(rep),
                           'prompt_variant': v, 'error': repr(e), 'traceback': traceback.format_exc()[-2000:]}
                    fh.write(json.dumps(rec, ensure_ascii=False) + '\n'); fh.flush()
                print('ERROR', sid, repr(e), flush=True)
            if (si+1) % 10 == 0: print('PROGRESS', si+1, '/', len(todo_slots), 'elapsed', round(time.time()-t_start,1), flush=True)
    print('WORKER_DONE ok', n_ok, 'err', n_err, 'calls', n_calls, 'elapsed', round(time.time()-t_start,1), flush=True)

if __name__ == '__main__': main()