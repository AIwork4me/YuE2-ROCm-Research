#!/usr/bin/env python3
"""F01 oracle: capture B0 and B1 quant outputs on the 2310-call input set (v16q GPU job)."""
from __future__ import annotations
import importlib.util, json, math, time
from pathlib import Path
import numpy as np
import torch

F = Path('/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final')
OUT = F / 'analysis' / 'f01_ref_v16' / 'results'
OUT.mkdir(parents=True, exist_ok=True)


def load_so(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f'cannot load {name} from {path}')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    t0 = time.time()
    man = json.loads((F / 'analysis' / 'f01_v16' / 'B1_BUILD_MANIFEST.json').read_text())
    builds = {b['kind']: b for b in man['builds']}
    clean = builds['clean']
    qv = json.loads((F / 'analysis' / 'f01_v16' / 'B1_QUANT_VERIFY.json').read_text())
    b0_so = qv['extension']['b0_so']
    b1_so = clean['shared_library']
    b0 = load_so('yue2_int8_block_gemv_12c4e7fc6b19df56', b0_so)
    b1 = load_so(clean['name'], b1_so)
    hc = float(torch.tensor(1.0 / math.sqrt(128), dtype=torch.bfloat16).item())
    print('hc', hc, 'b0', b0.__file__, 'b1', b1.__file__, flush=True)
    u = np.load(F / 'analysis' / 'f04' / 'captured_x_u16.npy')
    rows = [json.loads(l) for l in (F / 'analysis' / 'f04' / 'per_activation2.jsonl').open()]
    xall = torch.from_numpy(u.view(np.int16)).view(torch.bfloat16).reshape(-1).cuda()
    q0s = np.empty(u.size, dtype=np.int8); s0s = np.empty(u.size // 128, dtype=np.float32)
    q1s = np.empty(u.size, dtype=np.int8); s1s = np.empty(u.size // 128, dtype=np.float32)
    boff = 0
    for i, r in enumerate(rows):
        off = int(r['offset']); K = int(r['K']); nb = K // 128
        x = xall[off:off + K].reshape(1, K).contiguous()
        q0 = torch.empty((1, K), dtype=torch.int8, device='cuda')
        s0 = torch.empty((nb,), dtype=torch.float32, device='cuda')
        q1 = torch.empty((1, K), dtype=torch.int8, device='cuda')
        s1 = torch.empty((nb,), dtype=torch.float32, device='cuda')
        b0.quantize_act_h128(x, q0, s0, hc)
        b1.quantize_act_h128(x, q1, s1, hc)
        q0s[off:off + K] = q0.cpu().numpy().reshape(-1)
        q1s[off:off + K] = q1.cpu().numpy().reshape(-1)
        s0s[boff:boff + nb] = s0.cpu().numpy()
        s1s[boff:boff + nb] = s1.cpu().numpy()
        boff += nb
        if i % 500 == 0:
            print('row', i, flush=True)
    np.savez_compressed(OUT / 'b0_b1_quant_2310.npz', codes_b0=q0s, scale_b0=s0s,
                        codes_b1=q1s, scale_b1=s1s)
    print('saved', OUT / 'b0_b1_quant_2310.npz', 'elapsed', round(time.time() - t0, 1), flush=True)
    print('b0!=b1 codes', int((q0s != q1s).sum()), 'scales', int((s0s != s1s).sum()), flush=True)


if __name__ == '__main__':
    main()
