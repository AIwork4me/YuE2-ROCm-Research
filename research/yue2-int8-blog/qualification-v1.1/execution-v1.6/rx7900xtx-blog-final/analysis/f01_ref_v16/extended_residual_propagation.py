#!/usr/bin/env python3
"""F01.3: immediate GEMV effect of the located R_exact-vs-B0 extended residual."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
from safetensors import safe_open

F = Path('/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final')
OUT = F / 'analysis' / 'f01_ref_v16'
RES = OUT / 'results'
sys.path.insert(0, str(OUT))
from immediate_gemv_effect import kernel_emulate_gemv, f32_to_bf16_bits

SAFE = '/home/rocm/yue2-int8-blog-1.4/models_int8/yue2-3b/ar_int8.safetensors'
ALIAS = {'q': 'self_attn.q_proj', 'k': 'self_attn.k_proj', 'o': 'self_attn.o_proj',
         'gate': 'mlp.gate_proj', 'up': 'mlp.up_proj', 'down': 'mlp.down_proj'}


def blockwise_reference(Wq, ws, q, xs):
    N, K = Wq.shape
    acc = np.zeros(N, dtype=np.float64)
    for b in range(K // 128):
        sl = slice(b * 128, (b + 1) * 128)
        acc += (Wq[:, sl].astype(np.int64) * q[sl].astype(np.int64)[None, :]).sum(axis=1).astype(np.float64) * float(xs[b])
    return acc * ws.astype(np.float64)


def main():
    d = json.loads((RES / 'extended_capture_results.json').read_text())
    el = d.get('residual_R_exact_vs_B0', {}).get('element_0')
    if el is None:
        json.dump({'schema': 'yue2-v16-f01-extended-residual-propagation/1', 'residual': None},
                  open(RES / 'extended_residual_propagation.json', 'w'), indent=2)
        print('no residual element; nothing to propagate'); return 0
    slot = el['slot']; seq = int(el['slot_seq']); key = el['key']; layer = int(el['layer']); alias = el['alias']
    c = np.load(OUT / f'extended_captured_{slot}.npz')
    qz = np.load(RES / f'extended_quant_{slot}.npz')
    a = int(c['offset'][seq]); K = int(c['K'][seq]); b = a + K
    nb = K // 128
    qe = qz['q_exact'][a:b]
    cumblk = np.cumsum(c['K'] // 128)
    lo = 0 if seq == 0 else int(cumblk[seq - 1])
    hi = lo + nb
    se = qz['s_exact'][lo:hi]; s0 = qz['s_b0'][lo:hi]; s1 = qz['s_b1'][lo:hi]
    q0 = qz['q_b0'][a:b]; q1 = qz['q_b1'][a:b]
    name = f'model.layers.{layer}.{ALIAS[alias]}'
    with safe_open(SAFE, framework='pt', device='cpu') as f:
        Wq = f.get_tensor(name + '.weight_int8').numpy()
        ws = f.get_tensor(name + '.weight_scale').numpy().astype(np.float32)
    res = {'schema': 'yue2-v16-f01-extended-residual-propagation/1',
           'residual_element': {k: el[k] for k in ('slot', 'phase', 'step', 'key', 'layer', 'alias',
                                                    'block_in_call', 'channel_in_block', 'ref_code_R_exact',
                                                    'actual_code_B0', 'code_B1', 'oracle_code')},
           'module': name, 'N': int(ws.size), 'K': K}
    ys = {}; ys_bw = {}
    for tag, q, s in (('R_exact', qe, se), ('B0', q0, s0), ('B1', q1, s1)):
        ye = kernel_emulate_gemv(Wq, ws, q, s)
        yb = blockwise_reference(Wq, ws, q, s)
        ys[tag] = (ye, f32_to_bf16_bits(ye)); ys_bw[tag] = (yb, f32_to_bf16_bits(yb))
    for a1, a2 in (('R_exact', 'B0'), ('R_exact', 'B1'), ('B0', 'B1')):
        for meth, yy in (('kernel_emu', ys), ('blockwise_f64', ys_bw)):
            y1, b1 = yy[a1]; y2, b2 = yy[a2]
            dd = np.abs(y1.astype(np.float64) - y2.astype(np.float64))
            res.setdefault(f'{a1} vs {a2}', {})[meth] = {
                'bf16_outputs_differ': int((b1 != b2).sum()), 'N': int(ws.size),
                'max_abs_diff_f32': float(dd.max()),
                'rel_l2': float(np.linalg.norm(dd) / max(np.linalg.norm(y1.astype(np.float64)), 1e-30))}
        print(a1, 'vs', a2, res[f'{a1} vs {a2}'])
    json.dump(res, open(RES / 'extended_residual_propagation.json', 'w'), indent=2)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
