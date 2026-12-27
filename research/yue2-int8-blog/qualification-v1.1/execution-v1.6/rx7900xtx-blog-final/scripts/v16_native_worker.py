#!/usr/bin/env python3
"""F06 v1.6 generic native ROCm vLLM worker (runtime-vllm101 python 3.14).

Reads a task JSONL; each task:
  task_id, slot_id, repeat_index, wav_npy, prompt (full prompt text),
  max_tokens (int), repetition_detection (optional dict), chunk_index (optional),
  experiment (optional str)

Frozen v1.5 native settings are the defaults. Appends one JSON record per task.
Resumable: skips task_ids already present in --out without error.
"""
import argparse, json, time, traceback, hashlib
from pathlib import Path
import numpy as np

SNAP = '/home/rocm/yue2-int8-blog-1.4/assets/wsb_eval_rocm/evaluation_models/hub/models--Qwen--Qwen3-ASR-1.7B/snapshots/7278e1e70fe206f11671096ffdd38061171dd6e5'
SDK = '<|im_start|>system\n<|im_end|>\n<|im_start|>user\n<|audio_start|><|audio_pad|><|audio_end|><|im_end|>\n<|im_start|>assistant\n'


def read_done(path):
    done = set()
    if path.exists():
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            try:
                r = json.loads(line)
                if 'error' not in r:
                    done.add(r['task_id'])
            except Exception:
                pass
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tasks', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--engine-info', required=True)
    ap.add_argument('--max-tokens-default', type=int, default=4096)
    ap.add_argument('--max-model-len', type=int, default=16384)
    ap.add_argument('--gpu-mem', type=float, default=0.85)
    ap.add_argument('--kv-cache-memory-bytes', type=int, default=2500000000)
    ap.add_argument('--enforce-eager', action='store_true')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--label', default='')
    args = ap.parse_args()
    outp = Path(args.out); outp.parent.mkdir(parents=True, exist_ok=True)
    tasks = [json.loads(l) for l in Path(args.tasks).read_text().splitlines() if l.strip()]
    done = read_done(outp)
    todo = [t for t in tasks if t['task_id'] not in done]
    if args.limit:
        todo = todo[:args.limit]
    print('tasks total', len(tasks), 'done', len(done), 'todo', len(todo), flush=True)
    if not todo:
        print('nothing to do', flush=True)
        return

    import torch, vllm
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import RepetitionDetectionParams
    print('vllm', vllm.__version__, 'torch', torch.__version__, 'hip', torch.version.hip, flush=True)
    t0 = time.time()
    lk = dict(model=SNAP, dtype='bfloat16', gpu_memory_utilization=args.gpu_mem,
              max_model_len=args.max_model_len, max_num_seqs=1, seed=0,
              enforce_eager=bool(args.enforce_eager), limit_mm_per_prompt={'audio': 1},
              enable_prefix_caching=False, disable_log_stats=False)
    if args.kv_cache_memory_bytes:
        lk['kv_cache_memory_bytes'] = args.kv_cache_memory_bytes
    llm = LLM(**lk)
    load_s = time.time() - t0
    print('ENGINE_LOADED_S', round(load_s, 1), flush=True)
    info = {'schema': 'yue2-v16-f06-native-engine-info/1', 'label': args.label,
            'load_seconds': load_s, 'vllm_version': vllm.__version__,
            'torch_version': torch.__version__, 'torch_hip': torch.version.hip,
            'python': __import__('sys').version, 'model_path': SNAP,
            'dtype_arg': 'bfloat16', 'gpu_memory_utilization': args.gpu_mem,
            'max_model_len': args.max_model_len, 'enforce_eager': bool(args.enforce_eager),
            'enable_prefix_caching': False, 'max_num_seqs': 1,
            'kv_cache_memory_bytes': args.kv_cache_memory_bytes,
            'max_tokens_default': args.max_tokens_default,
            'n_tasks_this_worker': len(todo),
            'sdk_prompt_sha256': hashlib.sha256(SDK.encode()).hexdigest()}
    try: info['architectures'] = list(llm.model_config.architectures)
    except Exception as e: info['architectures_err'] = repr(e)
    try: info['device_name'] = torch.cuda.get_device_name(0)
    except Exception: pass
    try: info['gcnArchName'] = str(getattr(torch.cuda.get_device_properties(0), 'gcnArchName', None))
    except Exception: pass
    Path(args.engine_info).write_text(json.dumps(info, indent=1, default=str))
    print('ENGINE_INFO', json.dumps(info, default=str)[:2000], flush=True)

    n_ok = n_err = 0
    t_start = time.time()
    with outp.open('a') as fh:
        for i, t in enumerate(todo):
            tid = t['task_id']
            try:
                wav = np.load(t['wav_npy'])
                prompt = t.get('prompt') or SDK
                mt = int(t.get('max_tokens', args.max_tokens_default))
                spkw = dict(temperature=0.0, max_tokens=mt)
                rd = t.get('repetition_detection')
                if rd:
                    spkw['repetition_detection'] = RepetitionDetectionParams(**rd)
                sp = SamplingParams(**spkw)
                t1 = time.time()
                outs = llm.generate([{'prompt': prompt, 'multi_modal_data': {'audio': [wav]}}], sp, use_tqdm=False)
                dt = time.time() - t1
                o = outs[0]; ro = o.outputs[0]
                rec = {'schema': 'yue2-v16-f06-native-raw-gen/1', 'task_id': tid,
                       'experiment': t.get('experiment', ''), 'slot_id': t.get('slot_id'),
                       'repeat_index': t.get('repeat_index'), 'chunk_index': t.get('chunk_index'),
                       'prompt_variant': t.get('prompt_variant', 'sdk'),
                       'prompt_sha256': hashlib.sha256(prompt.encode()).hexdigest(),
                       'prompt_chars': len(prompt),
                       'audio_seconds': float(wav.size) / 16000.0,
                       'prompt_tokens': len(o.prompt_token_ids),
                       'generated_tokens': len(ro.token_ids),
                       'finish_reason': ro.finish_reason,
                       'text': ro.text,
                       'token_ids': list(ro.token_ids),
                       'elapsed_s': round(dt, 3),
                       'max_tokens': mt,
                       'repetition_detection': rd}
                fh.write(json.dumps(rec, ensure_ascii=False) + '\n'); fh.flush()
                n_ok += 1
                if (i + 1) % 10 == 1 or i == len(todo) - 1:
                    print('PROGRESS', i + 1, '/', len(todo), tid, 'tok', len(ro.token_ids), ro.finish_reason,
                          's', round(dt, 2), 'elapsed', round(time.time() - t_start, 1), flush=True)
            except Exception as e:
                n_err += 1
                rec = {'schema': 'yue2-v16-f06-native-raw-gen/1', 'task_id': tid,
                       'experiment': t.get('experiment', ''), 'slot_id': t.get('slot_id'),
                       'repeat_index': t.get('repeat_index'), 'chunk_index': t.get('chunk_index'),
                       'error': repr(e), 'traceback': traceback.format_exc()[-2000:]}
                fh.write(json.dumps(rec, ensure_ascii=False) + '\n'); fh.flush()
                print('ERROR', tid, repr(e), flush=True)
    print('WORKER_DONE ok', n_ok, 'err', n_err, 'elapsed', round(time.time() - t_start, 1), flush=True)


if __name__ == '__main__':
    main()
