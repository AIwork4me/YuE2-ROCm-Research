#!/usr/bin/env python3
"""v1.5 Q3O single-song probe: disk-backed hybrid (13 resident / 35 mmap-streamed).

Runs the frozen PaperQ3OScorer.score() on ONE v1.4 candidate audio using the
new ROCM_PORTED_Q3O_SDPA_OFFLOAD_V1+HYBRID_DISK engine.  Not a formal score;
a placement/numeric-equivalence probe.  Writes E/analysis/q3o/q3o_single_<slot>.json.
"""
import argparse, json, os, sys, time, types

ROOT = '/home/rocm/yue2-int8-blog-1.4/assets/wsb_eval_rocm'
Q = '/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1'
E = Q + '/execution-v1.5/rx7900xtx-final-qualification'
D = Q + '/execution-v1.4/rx7900xtx-wsl2-int8-only'
STATE = '/home/rocm/yue2-int8-blog-1.4/state-v14/wsb'
sys.path[:0] = [ROOT, ROOT + '/src', ROOT + '/vendor', E + '/scripts', D + '/scripts']
os.environ['WSB_ROCM_TORCH_OVERRIDE'] = '1'
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['PYTHONNOUSERSITE'] = '1'
os.environ.setdefault('FLASH_ATTENTION_TRITON_AMD_ENABLE', 'TRUE')
os.environ.setdefault('WSB_KEY_PYTHON', ROOT + '/.venvs/key/bin/python')
# The frozen scorer only checks flash_attn.__version__; our engine uses sdpa.
# The 2.8.3 wheel cannot be imported here (libcudart.so.12 absent on ROCm host).
if 'flash_attn' not in sys.modules:
    import importlib.machinery as _ilm
    _fa = types.ModuleType('flash_attn'); _fa.__version__ = '2.8.3'
    _fa.__spec__ = _ilm.ModuleSpec('flash_attn', loader=None)
    _fa.__package__ = 'flash_attn'
    sys.modules['flash_attn'] = _fa

import torch
import q3o_rocm_engine_v15 as eng

def mem():
    out = {}
    for l in open('/proc/self/status'):
        if l.startswith(('VmHWM', 'VmRSS', 'VmSwap')):
            k, v = l.split(':', 1); out[k] = int(v.split()[0])
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--prompt-index', type=int, default=20)
    ap.add_argument('--candidate-index', type=int, default=1)
    ap.add_argument('--reserve-gib', type=float, default=4.0)
    ap.add_argument('--tag', default='single')
    args = ap.parse_args()
    slot = f'B_p{args.prompt_index:03d}_c{args.candidate_index}'
    outp = f'{E}/analysis/q3o/q3o_{args.tag}_{slot}.json'
    journal_path = f'{E}/logs/q3o/q3o_{args.tag}_{slot}_journal.jsonl'
    os.makedirs(os.path.dirname(outp), exist_ok=True)
    os.makedirs(os.path.dirname(journal_path), exist_ok=True)
    jf = open(journal_path, 'a')
    def journal(ev):
        ev = {'ts': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), **ev}
        jf.write(json.dumps(ev, default=str) + '\n'); jf.flush(); os.fsync(jf.fileno())

    t_start = time.time()
    print(f'[q3o-v15-probe] start {slot} reserve={args.reserve_gib} GiB', flush=True)
    free, total = torch.cuda.mem_get_info()
    cfg = dict(json.load(open('/home/rocm/yue2-int8-blog-1.4/models/Qwen3-Omni-30B-A3B-Instruct/config.json'))['thinker_config']['text_config'])
    acfg = json.load(open('/home/rocm/yue2-int8-blog-1.4/models/Qwen3-Omni-30B-A3B-Instruct/config.json'))['thinker_config']['audio_config']
    tower = (acfg['encoder_layers'] * (4 * acfg['d_model'] * acfg['d_model'] + 2 * acfg['d_model'] * acfg['encoder_ffn_dim'])
             + acfg['d_model'] * acfg['downsample_hidden_size'])
    cfg = {k: cfg[k] for k in ('num_hidden_layers', 'hidden_size', 'moe_intermediate_size', 'num_experts',
                               'num_attention_heads', 'num_key_value_heads', 'head_dim', 'vocab_size')}
    cfg['audio_tower_bytes'] = int(tower * 2)
    plan = eng.plan_placement(cfg, free, 'hybrid', reserve_bytes=int(args.reserve_gib * 1024**3))
    plan['mode'] = 'hybrid_disk'
    plan['cfg'] = cfg
    plan['vram_probe'] = {'free': int(free), 'total': int(total)}
    print('[q3o-v15-probe] plan resident', plan['resident_layers'], 'streamed', len(plan['streamed_layers']), flush=True)
    print('[q3o-v15-probe] receipt', plan['receipt'], flush=True)

    patch = eng.install_judge_patch(placement=plan, journal=journal)
    from wsb_q3o import PaperQ3OScorer
    config = json.loads(open(ROOT + '/configs/evaluation.json').read())
    t0 = time.time()
    scorer = PaperQ3OScorer(ROOT, config)
    print('[q3o-v15-probe] scorer ready in %.1fs' % (time.time() - t0), flush=True)
    engine = patch['get_instance']()
    print('[q3o-v15-probe] engine identity', json.dumps(engine.engine_identity)[:1500], flush=True)
    print('[q3o-v15-probe] mem after load', mem(), 'free', [round(x / 2**30, 2) for x in torch.cuda.mem_get_info()], flush=True)

    # --- optional routing trace (read-only observation after mlp.forward; no math change) ---
    routing = {'prefill_hist': [], 'decode': [], 'forward_shapes': []}
    if os.environ.get('Q3O_ROUTING_TRACE', '1') == '1':
        for li, layer in enumerate(engine.model.thinker.model.layers):
            _orig = layer.mlp.forward
            def _wrapped(hidden_states, _orig=_orig, _li=li):
                out = _orig(hidden_states)
                logits = out[1]
                sel = torch.sort(torch.softmax(logits.float(), dim=-1), dim=-1, descending=True, stable=True)[1][:, :8]
                n = int(sel.shape[0])
                routing['forward_shapes'].append([_li, n]) if len(routing['forward_shapes']) < 64 else None
                if n == 1:
                    routing['decode'].append([_li, [int(x) for x in sel[0].cpu().tolist()]])
                else:
                    bc = torch.bincount(sel.reshape(-1).cpu(), minlength=128).tolist()
                    routing['prefill_hist'].append([_li, bc])
                return out
            layer.mlp.forward = _wrapped
    rows = [json.loads(l) for l in open(STATE + '/scores/B/audio_manifest.jsonl') if l.strip()]
    row = [r for r in rows if r['prompt_index'] == args.prompt_index and r['candidate_index'] == args.candidate_index][0]
    assert row['audio_path'].endswith('.mp3') and os.path.exists(row['audio_path']), row['audio_path']
    print('[q3o-v15-probe] scoring', row['id'], row['audio_path'], 'audio_sha', row['audio_sha256'][:16], flush=True)

    pre_vram = [int(x) for x in torch.cuda.mem_get_info()]
    pre_alloc = int(torch.cuda.memory_allocated())
    pre_reserved = int(torch.cuda.memory_reserved())
    ts = time.time()
    err = None
    try:
        result = scorer.score(row)
    except BaseException as exc:
        import traceback
        err = f'{type(exc).__name__}: {exc}'
        print('[q3o-v15-probe] SCORE FAILED', err, flush=True)
        traceback.print_exc()
        result = None
    wall = time.time() - ts
    lm = dict(getattr(engine.llm, 'last_metrics', {}) or {})
    if result is None:
        part = {'schema': 'yue2-v15-q3o-single-probe/1', 'slot_id': slot, 'error': err,
                'wall_seconds': round(wall, 1), 'last_metrics': lm,
                'capture': getattr(scorer, 'capture', None),
                'engine_identity': engine.engine_identity,
                'host_mem_after': mem()}
        with open(outp.replace('.json', '_FAILED.json'), 'w') as f: json.dump(part, f, indent=1, default=str)
        return 2
    print('[q3o-v15-probe] SCORE', json.dumps({'wall_s': round(wall, 1), 'value': (result.get('scores') or {}).get('q3o'), 'status': result.get('status'), 'last_metrics': lm})[:2000], flush=True)
    print('[q3o-v15-probe] raw_decode', json.dumps(result.get('raw_decode'))[:1000], flush=True)
    stats = {str(k): v.stats for k, v in engine.streamed.items()}
    exstore = getattr(engine, 'expert_store', None)
    out = {
        'schema': 'yue2-v15-q3o-single-probe/1',
        'slot_id': slot, 'id': row['id'], 'audio_path': row['audio_path'], 'audio_sha256': row['audio_sha256'],
        'attempt_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'engine_variant': engine.engine_identity.get('variant'),
        'engine_identity': engine.engine_identity,
        'placement_mode': plan['mode'], 'resident_layers': plan['resident_layers'],
        'streamed_layers': plan['streamed_layers'], 'receipt': plan['receipt'], 'vram_probe': plan['vram_probe'],
        'wall_seconds': round(wall, 2), 'total_probe_seconds': round(time.time() - t_start, 1),
        'vram_before_scoring': pre_vram, 'alloc_before_scoring': pre_alloc, 'reserved_before_scoring': pre_reserved,
        'last_metrics': lm,
        'stream_stats_head': stats.get(str(plan['streamed_layers'][0])),
        'stream_stats_total': {k: sum(v.get(k, 0) for v in stats.values()) for k in ('forward_calls', 'expert_copies', 'bytes_streamed')},
        'expert_store_stats': getattr(exstore, 'stats', None),
        'result': result,
        'host_mem_after': mem(),
        'vram_after': [int(x) for x in torch.cuda.mem_get_info()],
        'vram_max_allocated': int(torch.cuda.max_memory_allocated()),
        'vram_max_reserved': int(torch.cuda.max_memory_reserved()),
    }
    if routing['decode']:
        rtp = f'{E}/analysis/q3o/q3o_routing_trace_{slot}.json'
        json.dump(routing, open(rtp, 'w'))
        print('[q3o-v15-probe] routing trace ->', rtp, 'decode_steps', len(routing['decode'])//48, flush=True)
    with open(outp, 'w') as f: json.dump(out, f, indent=1, default=str)
    print('[q3o-v15-probe] wrote', outp, 'mem', mem(), flush=True)
    return 0

if __name__ == '__main__':
    raise SystemExit(main())