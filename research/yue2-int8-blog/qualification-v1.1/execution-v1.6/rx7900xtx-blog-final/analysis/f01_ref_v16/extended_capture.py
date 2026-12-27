#!/usr/bin/env python3
"""F01.3 extension capture (v16): the four v1.5 extension slots, 2310 calls each.

Slots (v1.5 labels): B_p031_c0 zh_short, B_p022_c0 zh_long, B_p120_c0 en_short,
B_p101_c0 en_long.  Same path as E/analysis/f04/f04_extended_verify.py: 8 abc +
2 transition + 4 semantic steps, 165 Int8H128Linear calls per step = 2310 calls.

For every captured activation x (bf16, 1xK) we compute on GPU and save:
  R_exact   = m._quantize_activation(x, h)               (v1.5 corrected, torch)
  R_legacy  = m._quantize_activation_legacy(x, h)        (v1.4 author path)
  B0        = m._module().quantize_act_h128(x, q, s, hc)  (production extension)
  B1        = clean B1 extension from B1_BUILD_MANIFEST   (same call)
and save the raw x_u16 bits + K/key/phase/step metadata for R_oracle and repro.
"""
from __future__ import annotations
import hashlib
import importlib.util
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

F = Path('/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final')
OUT = F / 'analysis' / 'f01_ref_v16'
RES = OUT / 'results'
TRAJ_ROOT = Path('/home/rocm/yue2-int8-blog-1.4/state-v14/wsb/candidates/B')

SLOTS = ['B_p031_c0', 'B_p022_c0', 'B_p120_c0', 'B_p101_c0']
LABELS = {'B_p031_c0': 'zh_short', 'B_p022_c0': 'zh_long',
          'B_p120_c0': 'en_short', 'B_p101_c0': 'en_long'}


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as fh:
        for b in iter(lambda: fh.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def load_so(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f'cannot load {name} from {path}')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run_quant(mod, x, hc):
    q = torch.empty((1, x.shape[1]), dtype=torch.int8, device=x.device)
    s = torch.empty((x.shape[1] // 128,), dtype=torch.float32, device=x.device)
    mod.quantize_act_h128(x.reshape(1, -1), q, s, hc)
    return q, s


def main():
    os.environ['SGLANG_YUE2_BASE_MODEL'] = '/home/rocm/yue2-int8-blog-1.4/models/YuE2-3B'
    os.environ['SGLANG_YUE2_VAE_DIR'] = '/home/rocm/yue2-int8-blog-1.4/models/YuE2-Vae-legacy'
    os.environ['SGLANG_YUE2_INT8'] = '1'
    os.environ['SGLANG_YUE2_INT8_SCOPE'] = 'all'
    os.environ['SGLANG_YUE2_INT8_LM_HEAD'] = '0'
    os.environ['SGLANG_YUE2_INT8_KEEP_BF16'] = '*.v,17.down,9.down,16.down'
    os.environ['SGLANG_YUE2_INT8_FUSED_QUANT'] = '1'
    os.environ['SGLANG_YUE2_JIT_GEMV'] = '1'
    os.environ.pop('SGLANG_YUE2_INT8_QUANT_REF', None)  # default = exact

    from sglang.srt.model_loader.yue2_loader import Yue2Runtime
    from sglang.srt.models.yue2 import int8_h128 as m
    from sglang.srt.models.yue2.cuda_graph import GraphAR
    from sglang.srt.models.yue2.protocol import (ABC_END, CODEC_OFFSET, MUSIC_START,
                                                 SongRequest, token_prefixes)
    from sglang.srt.models.yue2.tokenization_yue2 import YuE2TextTokenizer

    t0 = time.time()
    man = json.loads((F / 'analysis' / 'f01_v16' / 'B1_BUILD_MANIFEST.json').read_text())
    builds = {b['kind']: b for b in man['builds']}
    clean = builds['clean']
    assert sha256_file(Path(clean['shared_library'])) == clean['shared_library_sha256']
    b1 = load_so(clean['name'], clean['shared_library'])
    b0 = m._module()
    h = m.hadamard(128, device='cuda')
    hc = m._H128_COEFF
    print('b1', b1.__name__, b1.__file__, flush=True)
    print('b0', getattr(b0, '__name__', None), getattr(b0, '__file__', None), flush=True)
    print('hc', hc, flush=True)

    rt = Yue2Runtime.from_paths(Path('/home/rocm/yue2-int8-blog-1.4/models_int8/yue2-3b'),
                                Path('/home/rocm/yue2-int8-blog-1.4/models/YuE2-Vae-legacy'),
                                torch.device('cuda'))
    model = rt.model
    tokenizer = YuE2TextTokenizer(Path('/home/rocm/yue2-int8-blog-1.4/models/YuE2-3B') / 'qwen.tiktoken')
    print('runtime loaded', round(time.time() - t0, 1), flush=True)

    gpu_summary = {'schema': 'yue2-v16-f01-extended-capture-gpu-summary/1', 'slots': {}}

    for slot in SLOTS:
        ts = time.time()
        traj = TRAJ_ROOT / slot
        request = SongRequest(**json.loads((traj / 'request.json').read_text()))
        request = SongRequest(style=request.style, lyrics=request.lyrics, cot='full',
                              seed=831001, abc=None, cfg_scale=1.0, id='num_' + slot)
        prefix = token_prefixes(request, tokenizer)
        abc_ids = [int(x) for x in np.load(traj / 'abc_tokens.npy', allow_pickle=False)][:8]
        sem_rel = [int(x) for x in np.load(traj / 'semantic.npy', allow_pickle=False)][:4]
        phase_box = {'phase': 'abc'}
        step_box = {'i': 0}
        captures = []
        handles = []
        for li, layer in enumerate(model.model.layers):
            for alias, modu in (('q', layer.self_attn.q_proj), ('k', layer.self_attn.k_proj),
                                ('v', layer.self_attn.v_proj), ('o', layer.self_attn.o_proj),
                                ('gate', layer.mlp.gate_proj), ('up', layer.mlp.up_proj),
                                ('down', layer.mlp.down_proj)):
                if isinstance(modu, m.Int8H128Linear):
                    def hook(module, inputs, output, key=f'{li}.{alias}', li=li, alias=alias):
                        x = inputs[0]
                        if x.numel() == x.shape[-1] and getattr(module, '_qw', None) is not None:
                            captures.append({'key': key, 'layer': li, 'alias': alias,
                                             'K': int(x.shape[-1]),
                                             'phase': phase_box['phase'], 'step': step_box['i'],
                                             'x': x.detach().reshape(1, -1).to(torch.bfloat16).cpu()})
                    handles.append(modu.register_forward_hook(hook))
        g = GraphAR(model, [prefix], max_tokens=len(abc_ids) + len(sem_rel) + 8, capture=False)
        with torch.inference_mode():
            g.prefill()
            phase_box['phase'] = 'abc'; step_box['i'] = 0
            for token in abc_ids:
                g.step(token); step_box['i'] += 1
            phase_box['phase'] = 'transition'
            for token in (ABC_END, MUSIC_START):
                g.step(token); step_box['i'] += 1
            phase_box['phase'] = 'semantic'
            for rid in sem_rel:
                g.step(CODEC_OFFSET + rid); step_box['i'] += 1
        torch.cuda.synchronize()
        for hh in handles: hh.remove()
        assert len(captures) == 2310, f'{slot}: captured {len(captures)} != 2310'
        print('captured', slot, len(captures), 't', round(time.time() - ts, 1), flush=True)

        K = np.array([c['K'] for c in captures], dtype=np.int32)
        keya = np.array([c['key'] for c in captures])
        phasea = np.array([c['phase'] for c in captures])
        stepa = np.array([c['step'] for c in captures], dtype=np.int8)
        seqa = np.arange(len(captures), dtype=np.int32)
        offs = np.concatenate([[0], np.cumsum(K)]).astype(np.int64)
        ntot = int(offs[-1])
        x_u16 = np.empty(ntot, dtype=np.uint16)
        qe = np.empty(ntot, dtype=np.int8); se = np.empty(ntot // 128, dtype=np.float32)
        ql = np.empty(ntot, dtype=np.int8); sl = np.empty(ntot // 128, dtype=np.float32)
        q0 = np.empty(ntot, dtype=np.int8); s0 = np.empty(ntot // 128, dtype=np.float32)
        q1 = np.empty(ntot, dtype=np.int8); s1 = np.empty(ntot // 128, dtype=np.float32)
        boff = 0
        for i, c in enumerate(captures):
            a = int(offs[i]); b = int(offs[i + 1]); nb = (b - a) // 128
            xx = c['x'].cuda()
            x_u16[a:b] = c['x'].reshape(-1).view(torch.int16).numpy().view(np.uint16)
            q_e, s_e = m._quantize_activation(xx, h)
            q_l, s_l = m._quantize_activation_legacy(xx, h)
            q_0, s_0 = run_quant(b0, xx, hc)
            q_1, s_1 = run_quant(b1, xx, hc)
            qe[a:b] = q_e.cpu().numpy().reshape(-1); se[boff:boff + nb] = s_e.cpu().numpy().reshape(-1)
            ql[a:b] = q_l.cpu().numpy().reshape(-1); sl[boff:boff + nb] = s_l.cpu().numpy().reshape(-1)
            q0[a:b] = q_0.cpu().numpy().reshape(-1); s0[boff:boff + nb] = s_0.cpu().numpy().reshape(-1)
            q1[a:b] = q_1.cpu().numpy().reshape(-1); s1[boff:boff + nb] = s_1.cpu().numpy().reshape(-1)
            boff += nb
            if i % 500 == 0: print(' ', slot, i, flush=True)
        assert boff == ntot // 128
        np.savez_compressed(OUT / f'extended_captured_{slot}.npz', x_u16=x_u16, K=K, key=keya,
                            phase=phasea, step=stepa, seq=seqa, offset=offs[:-1])
        np.savez_compressed(RES / f'extended_quant_{slot}.npz', q_exact=qe, s_exact=se,
                            q_legacy=ql, s_legacy=sl, q_b0=q0, s_b0=s0, q_b1=q1, s_b1=s1)
        st = {'calls': len(captures), 'codes': ntot, 'blocks': ntot // 128,
              'phase_counts': {p: int((phasea == p).sum()) for p in ('abc', 'transition', 'semantic')},
              'step_counts': [int(x) for x in np.bincount(stepa, minlength=14)],
              'exact_vs_b0_mismatch': int((qe != q0).sum()),
              'exact_vs_b1_mismatch': int((qe != q1).sum()),
              'b0_vs_b1_mismatch': int((q0 != q1).sum()),
              'legacy_vs_b0_mismatch': int((ql != q0).sum()),
              'exact_scale_vs_b0_ne': int((se != s0).sum()),
              'exact_scale_vs_b1_ne': int((se != s1).sum()),
              'b0_scale_vs_b1_ne': int((s0 != s1).sum()),
              'elapsed_s': round(time.time() - ts, 1)}
        gpu_summary['slots'][slot] = st
        print('SLOT DONE', slot, json.dumps(st), flush=True)
        del g, captures
        torch.cuda.empty_cache()

    gpu_summary['total'] = {k: sum(gpu_summary['slots'][s][k] for s in SLOTS) for k in
                            ('calls', 'codes', 'blocks', 'exact_vs_b0_mismatch', 'exact_vs_b1_mismatch',
                             'b0_vs_b1_mismatch', 'legacy_vs_b0_mismatch', 'exact_scale_vs_b0_ne',
                             'exact_scale_vs_b1_ne', 'b0_scale_vs_b1_ne')}
    gpu_summary['b1_build'] = {'name': clean['name'], 'shared_library': clean['shared_library'],
                               'sha256': clean['shared_library_sha256'], 'source_sha256': clean['source_sha256']}
    gpu_summary['hc'] = float(hc)
    gpu_summary['elapsed_s'] = round(time.time() - t0, 1)
    json.dump(gpu_summary, open(RES / 'extended_capture_gpu_summary.json', 'w'), indent=2)
    print('GPU SUMMARY', json.dumps(gpu_summary['total'], indent=1), flush=True)
    print('total elapsed', round(time.time() - t0, 1), flush=True)


if __name__ == '__main__':
    main()
