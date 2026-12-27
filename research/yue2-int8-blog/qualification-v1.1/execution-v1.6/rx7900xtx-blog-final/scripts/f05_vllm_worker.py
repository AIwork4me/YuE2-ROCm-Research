#!/usr/bin/env python3
"""F05 formal native-vLLM Qwen3-ASR worker (runtime-vllm101 python 3.14).

Loads vLLM 0.36.0+rocm101 Qwen3-ASR-1.7B once, runs tasks read from JSONL,
appends raw generation records (text/token_ids/finish_reason/timing) to --out.
Resumable: skips (slot_id, repeat_index) already present in --out.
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
    ap.add_argument('--max-tokens', type=int, default=4096)
    ap.add_argument('--max-model-len', type=int, default=16384)
    ap.add_argument('--gpu-mem', type=float, default=0.85)
    ap.add_argument('--enforce-eager', action='store_true')
    ap.add_argument('--kv-cache-memory-bytes', type=int, default=None)
    ap.add_argument('--limit', type=int, default=0)
    args = ap.parse_args()
    outp = Path(args.out); outp.parent.mkdir(parents=True, exist_ok=True)
    tasks = [json.loads(l) for l in Path(args.tasks).read_text().splitlines() if l.strip()]
    done = read_done(outp)
    todo = [t for t in tasks if (t['slot_id'], int(t['repeat_index'])) not in done]
    if args.limit: todo = todo[:args.limit]
    print('tasks total', len(tasks), 'done', len(done), 'todo', len(todo), flush=True)
    if not todo: print('nothing to do', flush=True); return

    import torch, vllm
    from vllm import LLM, SamplingParams
    print('vllm', vllm.__version__, 'torch', torch.__version__, 'hip', torch.version.hip, flush=True)
    t0 = time.time()
    lk = dict(model=SNAP, dtype='bfloat16', gpu_memory_utilization=args.gpu_mem,
              max_model_len=args.max_model_len, max_num_seqs=1, seed=0,
              enforce_eager=bool(args.enforce_eager), limit_mm_per_prompt={'audio': 1},
              enable_prefix_caching=False, disable_log_stats=False)
    if args.kv_cache_memory_bytes: lk['kv_cache_memory_bytes'] = args.kv_cache_memory_bytes
    llm = LLM(**lk)
    load_s = time.time() - t0
    print('ENGINE_LOADED_S', round(load_s, 1), flush=True)
    info = {'schema': 'yue2-v15-f05-vllm-engine-info/1', 'load_seconds': load_s,
            'vllm_version': vllm.__version__, 'torch_version': torch.__version__, 'torch_hip': torch.version.hip,
            'python': __import__('sys').version, 'model_path': SNAP, 'dtype_arg': 'bfloat16',
            'gpu_memory_utilization': args.gpu_mem, 'max_model_len': args.max_model_len,
            'enforce_eager': bool(args.enforce_eager), 'enable_prefix_caching': False, 'max_num_seqs': 1, 'kv_cache_memory_bytes': args.kv_cache_memory_bytes,
            'n_tasks_this_worker': len(todo)}
    try: info['architectures'] = list(llm.model_config.architectures)
    except Exception as e: info['architectures_err'] = repr(e)
    try: info['vllm_config_device'] = str(llm.vllm_config.device_config.device)
    except Exception as e: info['device_err'] = repr(e)
    try: info['device_name'] = torch.cuda.get_device_name(0)
    except Exception as e: pass
    try: info['gcnArchName'] = str(getattr(torch.cuda.get_device_properties(0), 'gcnArchName', None))
    except Exception: pass
    Path(args.engine_info).write_text(json.dumps(info, indent=1, default=str))
    print('ENGINE_INFO', json.dumps(info, default=str)[:2000], flush=True)

    sp = SamplingParams(temperature=0.0, max_tokens=args.max_tokens)
    n_ok = n_err = 0
    t_start = time.time()
    with outp.open('a') as fh:
        for i, t in enumerate(todo):
            sid = t['slot_id']; rep = int(t['repeat_index']); v = t.get('prompt_variant', 'sdk')
            try:
                wav = np.load(t['wav_npy'])
                t1 = time.time()
                outs = llm.generate([{'prompt': PROMPTS[v], 'multi_modal_data': {'audio': [wav]}}], sp, use_tqdm=False)
                dt = time.time() - t1
                o = outs[0]; ro = o.outputs[0]
                rec = {'schema': 'yue2-v15-f05-vllm-raw-gen/1', 'slot_id': sid, 'repeat_index': rep, 'prompt_variant': v,
                       'audio_seconds': float(wav.size) / 16000.0, 'prompt_tokens': len(o.prompt_token_ids),
                       'generated_tokens': len(ro.token_ids), 'finish_reason': ro.finish_reason, 'text': ro.text,
                       'token_ids': list(ro.token_ids), 'elapsed_s': round(dt, 3),
                       'rtf': round(dt / (float(wav.size)/16000.0), 4),
                       'num_cached_tokens': getattr(o, 'num_cached_tokens', None)}
                fh.write(json.dumps(rec, ensure_ascii=False) + '\n'); fh.flush()
                n_ok += 1
                if (i+1) % 10 == 1 or i == len(todo)-1:
                    print('PROGRESS', i+1, '/', len(todo), sid, 'rep', rep, 'tok', len(ro.token_ids), ro.finish_reason, 's', round(dt,2), 'elapsed', round(time.time()-t_start,1), flush=True)
            except Exception as e:
                n_err += 1
                rec = {'schema': 'yue2-v15-f05-vllm-raw-gen/1', 'slot_id': sid, 'repeat_index': rep, 'prompt_variant': v, 'error': repr(e), 'traceback': traceback.format_exc()[-2000:]}
                fh.write(json.dumps(rec, ensure_ascii=False) + '\n'); fh.flush()
                print('ERROR', sid, rep, repr(e), flush=True)
    print('WORKER_DONE ok', n_ok, 'err', n_err, 'elapsed', round(time.time()-t_start,1), flush=True)

if __name__ == '__main__': main()