#!/usr/bin/env python3
"""F05 batch-repeats validation: one slot, batch4 (max_num_seqs=4) vs 4 sequential single calls."""
import argparse, json, time
from pathlib import Path
import numpy as np

SNAP = '/home/rocm/yue2-int8-blog-1.4/assets/wsb_eval_rocm/evaluation_models/hub/models--Qwen--Qwen3-ASR-1.7B/snapshots/7278e1e70fe206f11671096ffdd38061171dd6e5'
E = Path('/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.5/rx7900xtx-final-qualification')
AUDIO_PLACEHOLDER = '<|audio_start|><|audio_pad|><|audio_end|>'
SDK_PROMPT = '<|im_start|>system\n<|im_end|>\n<|im_start|>user\n' + AUDIO_PLACEHOLDER + '<|im_end|>\n<|im_start|>assistant\n'
WAVS = Path('/home/rocm/yue2-int8-blog-1.4/runtime-vllm101/f05_wavs')

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--slot', default='B_p108_c1')
    ap.add_argument('--slot2', default='B_p075_c0')
    ap.add_argument('--out', default=str(E/'analysis/f05/batch_validation.json'))
    ap.add_argument('--max-tokens', type=int, default=4096)
    ap.add_argument('--max-model-len', type=int, default=16384)
    ap.add_argument('--gpu-mem', type=float, default=0.85)
    ap.add_argument('--kv-cache-memory-bytes', type=int, default=2500000000)
    args = ap.parse_args()
    from vllm import LLM, SamplingParams
    import torch, vllm
    t0=time.time()
    llm = LLM(model=SNAP, dtype='bfloat16', gpu_memory_utilization=args.gpu_mem, max_model_len=args.max_model_len,
              max_num_seqs=4, seed=0, enforce_eager=False, limit_mm_per_prompt={'audio': 1},
              enable_prefix_caching=False, disable_log_stats=False, kv_cache_memory_bytes=args.kv_cache_memory_bytes)
    load_s=time.time()-t0
    print('LOAD', round(load_s,1), flush=True)
    sp = SamplingParams(temperature=0.0, max_tokens=args.max_tokens)
    out = {'schema':'yue2-v15-f05-batch-validation/1','load_seconds':load_s,'slot':args.slot,'slot2':args.slot2,
           'kv_cache_memory_bytes':args.kv_cache_memory_bytes,'max_num_seqs':4,'max_model_len':args.max_model_len}
    def rec(o, dt):
        ro=o.outputs[0]
        return {'text':ro.text,'generated_tokens':len(ro.token_ids),'finish_reason':ro.finish_reason,'elapsed_s':round(dt,3),'prompt_tokens':len(o.prompt_token_ids),'token_ids':list(ro.token_ids)}
    wav=np.load(WAVS/(args.slot+'.npy'))
    prompts=[{'prompt':SDK_PROMPT,'multi_modal_data':{'audio':[wav]}} for _ in range(4)]
    t=time.time(); outs=llm.generate(prompts, sp, use_tqdm=False); dt=time.time()-t
    out['batch4']=[rec(o,dt) for o in outs]; out['batch4_call_s']=round(dt,3)
    print('BATCH4', round(dt,2), [len(o.outputs[0].token_ids) for o in outs], [o.outputs[0].finish_reason for o in outs], flush=True)
    seqs=[]
    for i in range(4):
        t=time.time(); o=llm.generate([{'prompt':SDK_PROMPT,'multi_modal_data':{'audio':[wav]}}], sp, use_tqdm=False)[0]; dt=time.time()-t
        seqs.append(rec(o,dt))
    out['sequential']=seqs; out['sequential_total_s']=round(sum(x['elapsed_s'] for x in seqs),3)
    print('SEQ', [x['elapsed_s'] for x in seqs], flush=True)
    texts=[x['text'] for x in out['batch4']]; seqtexts=[x['text'] for x in seqs]
    out['batch4_all_equal']= len(set(texts))==1
    out['batch4_eq_seq']= [texts[i]==seqtexts[i] for i in range(4)]
    out['batch4_eq_first_seq']= [t==seqtexts[0] for t in texts]
    out['speedup']= round(out['sequential_total_s']/out['batch4_call_s'],2) if out['batch4_call_s'] else None
    if args.slot2:
        wav2=np.load(WAVS/(args.slot2+'.npy'))
        prompts2=[{'prompt':SDK_PROMPT,'multi_modal_data':{'audio':[wav2]}} for _ in range(4)]
        t=time.time(); outs2=llm.generate(prompts2, sp, use_tqdm=False); dt2=time.time()-t
        out['batch4_slot2']=[rec(o,dt2) for o in outs2]; out['batch4_slot2_call_s']=round(dt2,3)
        print('BATCH4 slot2', args.slot2, round(dt2,2), [len(o.outputs[0].token_ids) for o in outs2], [o.outputs[0].finish_reason for o in outs2], flush=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print('WROTE', args.out, flush=True)
    print('SUMMARY batch4_call_s', out['batch4_call_s'], 'seq_total_s', out['sequential_total_s'], 'speedup', out['speedup'], 'batch4_all_equal', out['batch4_all_equal'], 'batch4_eq_seq', out['batch4_eq_seq'], flush=True)

if __name__ == '__main__': main()