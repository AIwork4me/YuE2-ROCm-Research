#!/usr/bin/env python3
"""v1.6 F03 forced replay worker: loads B2 explicitly (WITHOUT the B0 extension)."""
from __future__ import annotations
import argparse, hashlib, importlib.util, json, os, time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path('/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final/analysis/f03_v16')


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def load_b2(kind):
    man = json.loads((ROOT / 'B2_BUILD_MANIFEST.json').read_text())
    b = next(x for x in man['builds'] if x['kind'] == kind)
    so = Path(b['shared_library'])
    assert sha256_file(so) == b['shared_library_sha256'], 'B2 .so changed since manifest'
    spec = importlib.util.spec_from_file_location(b['name'], str(so))
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    assert Path(mod.__file__).resolve() == so.resolve()
    return mod, b, man


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--trajectory-dir', type=Path, required=True)
    ap.add_argument('--out-dir', type=Path, required=True)
    ap.add_argument('--base-model', type=Path, required=True)
    ap.add_argument('--int8-model', type=Path, required=True)
    ap.add_argument('--vae-dir', type=Path, required=True)
    ap.add_argument('--max-semantic', type=int, default=0)
    ap.add_argument('--max-steps', type=int, default=0, help='smoke only; 0 = full official sequence')
    ap.add_argument('--build-kind', choices=['audit', 'clean'], default='audit')
    args = ap.parse_args()
    out = args.out_dir; out.mkdir(parents=True, exist_ok=True)
    os.environ['SGLANG_YUE2_BASE_MODEL'] = str(args.base_model)
    os.environ['SGLANG_YUE2_VAE_DIR'] = str(args.vae_dir)
    os.environ['SGLANG_YUE2_JIT_GEMV'] = '1'
    os.environ['SGLANG_YUE2_FAST_SAMPLER'] = '1'
    os.environ['SGLANG_YUE2_SESSION'] = '1'
    os.environ['SGLANG_YUE2_INT8_SCOPE'] = 'all'
    os.environ['SGLANG_YUE2_INT8_LM_HEAD'] = '0'
    os.environ['SGLANG_YUE2_INT8_KEEP_BF16'] = '*.v,17.down,9.down,16.down'
    os.environ['SGLANG_YUE2_INT8'] = '1'
    os.environ['SGLANG_YUE2_INT8_FUSED_QUANT'] = '1'
    os.environ['SGLANG_YUE2_INT8_QUANT_REF'] = 'exact'
    import numpy as np
    import torch
    # torch must be imported before loading the torch extension (libc10/torch symbols)
    b2, bmeta, bman = load_b2(args.build_kind)
    b2_audit = b2 if args.build_kind == 'audit' else None
    from sglang.srt.models.yue2 import int8_h128 as _m
    from sglang.srt.model_loader.yue2_loader import Yue2Runtime
    from sglang.srt.models.yue2.cuda_graph import GraphAR
    from sglang.srt.models.yue2.protocol import (ABC_END, CODEC_OFFSET, MUSIC_START, SongRequest, token_prefixes)
    from sglang.srt.models.yue2.tokenization_yue2 import YuE2TextTokenizer
    # explicit injection: install the loaded module object in the module cache; no function monkeypatch
    assert _m._MODULE is None, 'production B0 module unexpectedly loaded before B2 injection'
    _m._MODULE = b2
    disp = _m.resolve_quant_dispatch(force=True)
    assert getattr(_m._module(), '__name__', None) == bmeta['name']
    assert Path(_m._module().__file__).resolve() == Path(bmeta['shared_library']).resolve()
    assert disp['extension_name'] == bmeta['name'] and disp['fused'] is True
    seeded = torch.cuda.get_device_properties(0)
    res = torch.cuda.get_device_name(0)
    traj = args.trajectory_dir
    request = SongRequest(**json.loads((traj / 'request.json').read_text()))
    orig_seed = int(request.seed)
    request = SongRequest(style=request.style, lyrics=request.lyrics, cot=request.cot or 'full', seed=orig_seed,
                          abc=request.abc, cfg_scale=request.cfg_scale, id='replay')
    t0 = time.perf_counter()
    rt = Yue2Runtime.from_paths(args.int8_model, args.vae_dir, torch.device('cuda'))
    load_s = time.perf_counter() - t0
    tokenizer = YuE2TextTokenizer(args.base_model / 'qwen.tiktoken')
    prefix = token_prefixes(request, tokenizer)
    abc_ids = [int(x) for x in np.load(traj / 'abc_tokens.npy', allow_pickle=False)]
    sem_rel = [int(x) for x in np.load(traj / 'semantic.npy', allow_pickle=False)]
    if args.max_semantic:
        sem_rel = sem_rel[:args.max_semantic]
    seq = abc_ids + [ABC_END, MUSIC_START] + [CODEC_OFFSET + x for x in sem_rel]
    if args.max_steps:
        seq = seq[:args.max_steps]
    seq_sha = hashlib.sha256(json.dumps(seq).encode()).hexdigest()
    prefix_sha = hashlib.sha256(json.dumps(prefix).encode()).hexdigest()
    full_seq = abc_ids + [ABC_END, MUSIC_START] + [CODEC_OFFSET + x for x in sem_rel]
    full_seq_sha = hashlib.sha256(json.dumps(full_seq).encode()).hexdigest()
    g = GraphAR(rt.model, [prefix], max_tokens=len(seq) + 2, capture=True)
    t_pref = time.perf_counter(); logits = g.prefill(); torch.cuda.synchronize(); prefill_s = time.perf_counter() - t_pref
    if b2_audit is not None:
        assert list(b2_audit.b2_audit_reset()) == [0, 0, 0, 0]
    vocab = int(rt.model.config.vocab_size)
    logits_path = out / 'logits.npy'
    mm = np.lib.format.open_memmap(str(logits_path), mode='w+', dtype=np.float32, shape=(len(seq), vocab))
    top_rows = []; step_times = []

    def record(i, logit_t):
        arr = logit_t.detach().float().cpu().numpy()[0]
        mm[i] = arr
        top = np.argpartition(arr, -5)[-5:]; top = top[np.argsort(arr[top])[::-1]]
        top_rows.append({'index': i, 'phase': 'abc' if i < len(abc_ids) else ('transition' if i < len(abc_ids) + 2 else 'semantic'),
                         'top1': int(top[0]), 'top1_logit': float(arr[top[0]]), 'top2_logit': float(arr[top[1]]),
                         'top5_ids': [int(x) for x in top], 'top5_logits': [float(arr[x]) for x in top]})

    record(0, logits)
    with torch.inference_mode():
        for i in range(0, len(seq) - 1):
            token = int(seq[i]); torch.cuda.synchronize(); s = time.perf_counter(); logits = g.step(token); torch.cuda.synchronize()
            step_times.append(round(time.perf_counter() - s, 6)); record(i + 1, logits)
            if (i + 1) % 256 == 0:
                print(f'B2 replay {i + 1}/{len(seq)}', flush=True)
    mm.flush(); del mm
    if hasattr(g, 'close'):
        g.close()
    audit_end = None
    if b2_audit is not None:
        audit_end = list(b2_audit.b2_audit_read())
    # /proc maps: confirm the production B0 extension was never loaded into this process
    maps = Path('/proc/self/maps').read_text()
    b0_in_maps = ('yue2_int8_block_gemv_12c4e7fc6b19df56' in maps)
    b2_in_maps = (b2.__name__ in maps)
    top1_seq = [r['top1'] for r in top_rows]
    meta = {'schema': 'yue2-v16-f03-b2-forced-replay/1', 'arm': 'B2', 'build_kind': args.build_kind,
            'created_utc': datetime.now(timezone.utc).isoformat(),
            'trajectory_slot': traj.name, 'model_dir_alias': 'model:int8/B2',
            'source_sha256': bmeta['source_sha256'],
            'build_manifest_sha256': sha256_file(ROOT / 'B2_BUILD_MANIFEST.json'),
            'extension': {'name': bmeta['name'], 'shared_library': bmeta['shared_library'],
                          'shared_library_sha256': bmeta['shared_library_sha256'], 'source': bmeta['source']},
            'b2_dispatch': dict(disp), 'original_request_seed': orig_seed, 'request_seed_used': int(request.seed),
            'load_seconds': round(load_s, 4), 'prefill_seconds': round(prefill_s, 6),
            'prefix_tokens': len(prefix), 'prefix_sha256': prefix_sha, 'sequence_tokens': len(seq),
            'sequence_sha256': seq_sha, 'full_sequence_tokens': len(full_seq),
            'full_sequence_sha256': full_seq_sha, 'is_full_official_sequence': bool(len(seq) == len(full_seq)),
            'abc_tokens': len(abc_ids), 'semantic_tokens': len(sem_rel), 'vocab': vocab,
            'logits_file': 'logits.npy', 'logits_bytes': logits_path.stat().st_size,
            'step_times_s': step_times,
            'step_time_median_s': float(np.median(step_times)) if step_times else None,
            'step_time_mean_s': float(np.mean(step_times)) if step_times else None,
            'greedy_sequence_sha256': hashlib.sha256(json.dumps(top1_seq).encode()).hexdigest(),
            'top_rows': top_rows,
            'b2_device_audit': {'reset_before_steps': True, 'end': audit_end,
                                'launches_observed': (audit_end[1] if audit_end else None),
                                'blocks_observed': (audit_end[0] if audit_end else None),
                                'gemv_launches_observed': (audit_end[3] if audit_end else None),
                                'steps': len(step_times)},
            'process_isolation': {'b0_extension_in_proc_maps': b0_in_maps, 'b2_extension_in_proc_maps': b2_in_maps},
            'gpu': {'name': res, 'arch': seeded.gcnArchName, 'total_memory_bytes': int(seeded.total_memory)}}
    (out / 'worker_result.json').write_text(json.dumps(meta) + '\n')
    print(json.dumps({k: meta[k] for k in ('arm', 'build_kind', 'sequence_tokens', 'step_time_median_s',
                                             'load_seconds', 'b2_device_audit', 'process_isolation')}), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
