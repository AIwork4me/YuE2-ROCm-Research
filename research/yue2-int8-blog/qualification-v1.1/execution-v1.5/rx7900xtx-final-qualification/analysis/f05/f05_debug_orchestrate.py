#!/usr/bin/env python3
"""F05 debug orchestrator: conv2d repro -> conditional vLLM patch/retry for native Qwen3-ASR audio."""
import difflib, json, subprocess, sys, time
from pathlib import Path

E = Path('/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.5/rx7900xtx-final-qualification')
R = Path('/home/rocm/yue2-int8-blog-1.4/runtime-vllm101')
V15OPS = Path('/mnt/c/Users/Rocm/Desktop/YuE2/v15ops')
VLLM_FILE = R/'venv/lib/python3.14/site-packages/vllm/model_executor/models/qwen3_omni_moe_thinker.py'
F = E/'analysis/f05'

def run(cmd, log, timeout=1200):
    with open(log, 'w') as fh:
        p = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, timeout=timeout)
    return p.returncode

def main():
    outcome = {'schema': 'yue2-v15-f05-conv-debug-outcome/1', 'steps': []}
    # 1. conv repro
    rc = run([str(R/'venv/bin/python'), str(V15OPS/'f05_debug_conv.py')], F/'f05_debug_conv.log', timeout=600)
    out = (F/'f05_debug_conv.log').read_text(errors='replace')
    print(out[-3000:], flush=True)
    outcome['conv_debug_rc'] = rc
    outcome['noncontig_fail'] = ('FAIL noncontig_bf16_full224' in out)
    outcome['contig_full_ok'] = ('OK contig_bf16_full224' in out)
    outcome['contig_after_transpose_ok'] = ('OK contig_after_transpose_bf16_full224' in out)
    outcome['small_ok'] = ('OK contig_bf16_n8' in out or 'OK contig_bf16_n32' in out or 'OK contig_bf16_n112' in out)
    outcome['fp32_ok'] = ('OK contig_fp32_full224' in out)
    outcome['steps'].append({'step': 'conv_debug'})

    engine_args = [str(R/'venv/bin/python'), str(F/'f05_engine_probe.py'), '--out', str(F/'probe_retry.jsonl'),
                   '--variants', 'sdk', '--slot', 'B_p108_c1']
    do_retry = False; patch_applied = False
    if outcome['noncontig_fail'] and outcome['contig_full_ok']:
        # patch: add .contiguous() before conv2d
        src = VLLM_FILE.read_text()
        old = '        # Add channel dimension for conv2d\n        padded_feature = padded_feature.unsqueeze(1)\n'
        new = '        # Add channel dimension for conv2d\n        padded_feature = padded_feature.unsqueeze(1).contiguous()  # F05 ROCm fix: MIOpen bf16 conv invalid arg on non-contiguous input\n'
        if old in src:
            bk = F/'backup_qwen3_omni_moe_thinker.py.orig'
            bk.parent.mkdir(parents=True, exist_ok=True)
            if not bk.exists(): bk.write_text(src)
            patched = src.replace(old, new, 1)
            VLLM_FILE.write_text(patched)
            diff = ''.join(difflib.unified_diff(src.splitlines(True), patched.splitlines(True), fromfile='a/vllm/model_executor/models/qwen3_omni_moe_thinker.py', tofile='b/vllm/model_executor/models/qwen3_omni_moe_thinker.py'))
            (E/'patches').mkdir(parents=True, exist_ok=True)
            (E/'patches'/'f05_conv_contiguous.patch').write_text(diff)
            patch_applied = True; do_retry = True
            outcome['steps'].append({'step': 'patch_contiguous', 'ok': True})
        else:
            outcome['steps'].append({'step': 'patch_contiguous', 'ok': False, 'reason': 'anchor not found'})
    elif outcome['contig_full_ok'] and not outcome['noncontig_fail']:
        # memory-pressure hypothesis: cap KV cache to leave room for audio encoder
        engine_args += ['--kv-cache-memory-bytes', '2500000000']
        do_retry = True
        outcome['steps'].append({'step': 'retry_kv_cache_cap_2.5GB'})
    else:
        outcome['steps'].append({'step': 'no_retry', 'reason': 'contiguous conv also fails or debug inconclusive'})

    outcome['patch_applied'] = patch_applied
    if do_retry:
        rc = run(engine_args, F/'probe_retry.log', timeout=1200)
        outcome['engine_retry_rc'] = rc
        outcome['steps'].append({'step': 'engine_retry', 'rc': rc})
        tail = (F/'probe_retry.log').read_text(errors='replace')[-2000:]
        print('=== ENGINE RETRY TAIL ===', flush=True)
        print(tail, flush=True)
        if (F/'probe_retry.jsonl').exists():
            rows = [json.loads(x) for x in (F/'probe_retry.jsonl').read_text().splitlines() if x.strip()]
            ok = [r for r in rows if 'error' not in r]
            outcome['retry_rows'] = len(rows); outcome['retry_ok'] = len(ok)
            if ok: outcome['first'] = {k: ok[-1].get(k) for k in ('slot_id','variant','generated_tokens','finish_reason','elapsed_s','prompt_tokens')}; outcome['first_text'] = ok[-1].get('text','')[:500]
    (F/'f05_debug_outcome.json').write_text(json.dumps(outcome, indent=1, ensure_ascii=False, default=str))
    print('OUTCOME', json.dumps(outcome, ensure_ascii=False)[:2000], flush=True)

if __name__ == '__main__': main()