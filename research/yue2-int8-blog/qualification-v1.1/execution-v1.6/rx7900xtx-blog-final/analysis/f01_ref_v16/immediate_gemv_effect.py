#!/usr/bin/env python3
"""F01: immediate GEMV-output effect of the R_oracle-vs-B0 activation code diffs (10 calls)."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
from safetensors import safe_open

F = Path('/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final')
E = Path('/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.5/rx7900xtx-final-qualification')
OUT = F / 'analysis' / 'f01_ref_v16' / 'results'
SAFE = '/home/rocm/yue2-int8-blog-1.4/models_int8/yue2-3b/ar_int8.safetensors'

ALIAS = {'q': 'self_attn.q_proj', 'k': 'self_attn.k_proj', 'o': 'self_attn.o_proj',
         'gate': 'mlp.gate_proj', 'up': 'mlp.up_proj', 'down': 'mlp.down_proj'}


def f32_to_bf16_bits(x):
    import torch
    return torch.from_numpy(np.asarray(x, dtype=np.float32)).to(torch.bfloat16).view(torch.int16).numpy().view(np.uint16)


def kernel_emulate_gemv(Wq, ws, q, xs):
    """Emulate B0 gemv_int8_block_kernel accumulation order (fp32 lane accum + warp tree + *w_scale -> bf16)."""
    N, K = Wq.shape
    nvec = K // 16
    wq = Wq.astype(np.int32).reshape(N, nvec, 16)
    qq = q.astype(np.int32).reshape(nvec, 16)
    # chunk dot in int32: dp4a grouping is mathematically the same int sum over 16
    cd = (wq * qq[None, :, :]).sum(axis=2).astype(np.float32)   # (N, nvec)
    v = np.zeros((32, N), dtype=np.float32)
    for lane in range(32):
        for i in range(lane, nvec, 32):
            blk = i // 8
            v[lane] = (v[lane] + cd[:, i] * np.float32(xs[blk])).astype(np.float32)
    for off in (16, 8, 4, 2, 1):
        v[:32 - off] = (v[:32 - off] + v[off:32]).astype(np.float32)
    total = (v[0] * ws.astype(np.float32)).astype(np.float32)
    return total


def main():
    z = np.load(OUT / 'b0_b1_quant_2310.npz')
    ref = np.load(OUT / 'oracle_2310_reference.npz')
    rows = [json.loads(l) for l in open(E / 'analysis' / 'f04' / 'per_activation2.jsonl')]
    Ke = np.array([r['K'] for r in rows], dtype=np.int64)
    offsets = np.concatenate([[0], np.cumsum(Ke)])
    bofs = np.concatenate([[0], np.cumsum(Ke // 128)])
    aff = sorted(set(json.loads(l)['seq'] for l in open(OUT / 'oracle_vs_exact_2310_percall.jsonl') if json.loads(l)['code_mismatch']))
    out = []
    for seq in aff:
        r = rows[seq]; K = int(r['K']); N = None
        a = int(offsets[seq]); b = int(offsets[seq + 1])
        q0 = z['codes_b0'][a:b]; s0 = z['scale_b0'][bofs[seq]:bofs[seq + 1]]
        q1 = ref['codes'][a:b]; s1 = ref['scale'][bofs[seq]:bofs[seq + 1]]
        name = f"model.layers.{r['layer']}.{ALIAS[r['alias']]}"
        with safe_open(SAFE, framework='pt', device='cpu') as f:
            Wq = f.get_tensor(name + '.weight_int8').numpy()
            ws = f.get_tensor(name + '.weight_scale').numpy().astype(np.float32)
        y0 = kernel_emulate_gemv(Wq, ws, q0, s0)
        y1 = kernel_emulate_gemv(Wq, ws, q1, s1)
        b0 = f32_to_bf16_bits(y0); b1 = f32_to_bf16_bits(y1)
        nd = int((b0 != b1).sum())
        dd = np.abs(y1.astype(np.float64) - y0.astype(np.float64))
        rec = {'seq': seq, 'key': r['key'], 'layer': r['layer'], 'alias': r['alias'], 'phase': r['phase'],
               'K': K, 'N': int(Wq.shape[0]), 'code_diffs_in_call': int((q0 != q1).sum()),
               'scale_diffs_in_call': int((s0 != s1).sum()),
               'gemv_bf16_outputs_differ': nd, 'N': int(ws.size),
               'max_abs_diff_f32': float(dd.max()), 'rel_l2': float(np.linalg.norm(dd) / max(np.linalg.norm(y0.astype(np.float64)), 1e-30))}
        out.append(rec)
        print(seq, r['key'], r['phase'], 'N', ws.size, '-> bf16 outputs differ', nd, '/', ws.size,
              'maxabs', rec['max_abs_diff_f32'], 'relL2', rec['rel_l2'], flush=True)
    json.dump({'schema': 'yue2-v16-f01-immediate-gemv-effect/1',
               'method': 'B0 kernel accumulation order emulated (fp32 lane accum over i=lane.. step 32, warp_sum tree, *w_scale, bf16 cast); weights from ar_int8.safetensors',
               'calls': out},
              open(OUT / 'immediate_gemv_effect.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
