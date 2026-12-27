#!/usr/bin/env python3
"""F05 native vLLM Qwen3-ASR probe: load model via vLLM 0.36.0+rocm101 and transcribe real audios.

Run in runtime-vllm101 venv (Python 3.14). Writes raw JSONL records (append-only).
"""
import argparse
import hashlib
import json
import time
import traceback
from pathlib import Path

import numpy as np

E = Path('/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.5/rx7900xtx-final-qualification')
SNAP = '/home/rocm/yue2-int8-blog-1.4/assets/wsb_eval_rocm/evaluation_models/hub/models--Qwen--Qwen3-ASR-1.7B/snapshots/7278e1e70fe206f11671096ffdd38061171dd6e5'
AUDIO_PLACEHOLDER = '<|audio_start|><|audio_pad|><|audio_end|>'
PROMPTS = {
    'sdk': '<|im_start|>system\n<|im_end|>\n<|im_start|>user\n' + AUDIO_PLACEHOLDER + '<|im_end|>\n<|im_start|>assistant\n',
    'vllm': '<|im_start|>user\n' + AUDIO_PLACEHOLDER + '<|im_end|>\n<|im_start|>assistant\n',
    'vllm_nl': '<|im_start|>user\n' + AUDIO_PLACEHOLDER + '\n<|im_end|>\n<|im_start|>assistant\n',
}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--wavdir', default=str(E / 'analysis/f05/probe_wavs'))
    ap.add_argument('--slot', action='append', default=None)
    ap.add_argument('--manifest', default=str(E / 'analysis/f05/probe_manifest.json'))
    ap.add_argument('--variants', default='sdk')
    ap.add_argument('--max-tokens', type=int, default=4096)
    ap.add_argument('--max-model-len', type=int, default=16384)
    ap.add_argument('--gpu-mem', type=float, default=0.85)
    ap.add_argument('--enforce-eager', action='store_true')
    ap.add_argument('--engine-info', default=None)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--kv-cache-memory-bytes', type=int, default=None)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    engine_info_path = Path(args.engine_info) if args.engine_info else out.with_name(out.stem + '_engine.json')
    variants = [v.strip() for v in args.variants.split(',') if v.strip()]
    man = json.loads(Path(args.manifest).read_text())
    slots = [s['slot_id'] for s in man['slots']]
    if args.slot: slots = args.slot
    if args.limit: slots = slots[:args.limit]

    done = set()
    if out.exists():
        for line in out.read_text().splitlines():
            if line.strip():
                r = json.loads(line); done.add((r['variant'], r['slot_id']))
    tasks = [(v, s) for v in variants for s in slots if (v, s) not in done]
    print('tasks', len(tasks), 'done', len(done), flush=True)
    if not tasks:
        print('nothing to do', flush=True); return

    import torch, vllm
    from vllm import LLM, SamplingParams
    print('vllm', vllm.__version__, 'torch', torch.__version__, 'hip', torch.version.hip, flush=True)
    t0 = time.time()
    lk = dict(model=SNAP, dtype='bfloat16', gpu_memory_utilization=args.gpu_mem,
              max_model_len=args.max_model_len, max_num_seqs=1, seed=args.seed,
              enforce_eager=bool(args.enforce_eager), limit_mm_per_prompt={'audio': 1},
              enable_prefix_caching=False, disable_log_stats=False)
    if args.kv_cache_memory_bytes: lk['kv_cache_memory_bytes'] = args.kv_cache_memory_bytes
    llm = LLM(**lk)
    load_s = time.time() - t0
    print('ENGINE_LOADED_S', round(load_s, 1), flush=True)
    info = {'schema': 'yue2-v15-f05-vllm-engine-info/1', 'load_seconds': load_s,
            'vllm_version': vllm.__version__, 'torch_version': torch.__version__,
            'torch_hip': torch.version.hip, 'python': __import__('sys').version,
            'model_path': SNAP, 'dtype_arg': 'bfloat16', 'gpu_memory_utilization': args.gpu_mem,
            'max_model_len': args.max_model_len, 'enforce_eager': bool(args.enforce_eager), 'kv_cache_memory_bytes': args.kv_cache_memory_bytes,
            'enable_prefix_caching': False, 'max_num_seqs': 1}
    for k in ('architectures', 'model', 'dtype', 'max_model_len', 'quantization'):
        try: info['model_config_' + k] = str(getattr(llm.model_config, k))
        except Exception as e: info['model_config_err_' + k] = repr(e)
    try: info['vllm_config_device'] = str(llm.vllm_config.device_config.device)
    except Exception as e: info['vllm_config_device_err'] = repr(e)
    try: info['vllm_config_world_size'] = int(llm.vllm_config.parallel_config.world_size)
    except Exception as e: info['vllm_config_ws_err'] = repr(e)
    try: info['vllm_config_device_type'] = str(llm.vllm_config.device_config.device_type)
    except Exception as e: pass
    try: info['device_name'] = torch.cuda.get_device_name(0)
    except Exception as e: info['device_name_err'] = repr(e)
    try: info['gcnArchName'] = str(getattr(torch.cuda.get_device_properties(0), 'gcnArchName', None))
    except Exception as e: pass
    try: info['llm_attrs_engine'] = [a for a in dir(llm) if 'engine' in a.lower()][:30]
    except Exception: pass
    engine_info_path.write_text(json.dumps(info, indent=1, default=str))
    print('engine_info', json.dumps(info, default=str)[:2000], flush=True)

    try:
        tok = llm.get_tokenizer()
        for v, p in PROMPTS.items():
            ids = tok(p).input_ids
            print('prompt_tokens', v, len(ids), flush=True)
    except Exception as e:
        print('tokenizer inspect failed', repr(e), flush=True)

    sp = SamplingParams(temperature=0.0, max_tokens=args.max_tokens)
    print('sampling_params', sp, flush=True)
    with out.open('a') as fh:
        for v, sid in tasks:
            wav = np.load(Path(args.wavdir) / (sid + '.npy'))
            prompt = PROMPTS[v]
            t = time.time()
            try:
                outs = llm.generate([{'prompt': prompt, 'multi_modal_data': {'audio': [wav]}}], sp, use_tqdm=False)
                dt = time.time() - t
                o = outs[0]; ro = o.outputs[0]
                rec = {'schema': 'yue2-v15-f05-vllm-raw-gen/1', 'variant': v, 'slot_id': sid,
                       'prompt_sha256': hashlib.sha256(prompt.encode()).hexdigest(),
                       'audio_seconds': float(wav.size) / 16000.0,
                       'prompt_tokens': len(o.prompt_token_ids),
                       'generated_tokens': len(ro.token_ids), 'finish_reason': ro.finish_reason,
                       'text': ro.text, 'token_ids': list(ro.token_ids),
                       'elapsed_s': round(dt, 3),
                       'rtf': round(dt / (float(wav.size) / 16000.0), 4),
                       'num_cached_tokens': getattr(o, 'num_cached_tokens', None),
                       'metrics': str(getattr(o, 'metrics', None))[:500]}
                fh.write(json.dumps(rec, ensure_ascii=False) + '\n'); fh.flush()
                print('GEN', v, sid, 'tokens', len(ro.token_ids), ro.finish_reason, 's', round(dt, 2), 'text', repr(ro.text[:60]), flush=True)
            except Exception as e:
                rec = {'schema': 'yue2-v15-f05-vllm-raw-gen/1', 'variant': v, 'slot_id': sid, 'error': repr(e), 'traceback': traceback.format_exc()[-3000:] }
                fh.write(json.dumps(rec, ensure_ascii=False) + '\n'); fh.flush()
                print('ERROR', v, sid, repr(e), flush=True)
                print(traceback.format_exc()[-2000:], flush=True)
    print('DONE', flush=True)

if __name__ == '__main__':
    main()