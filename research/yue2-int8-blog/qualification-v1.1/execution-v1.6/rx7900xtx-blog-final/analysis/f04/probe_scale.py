import os, json, struct
import numpy as np, torch
from sglang.srt.models.yue2 import int8_h128 as m
def bits(x): return struct.unpack('<I', struct.pack('<f', float(x)))[0]
mod = m._module()
h = m.hadamard(128, device='cuda')
torch.manual_seed(0)
def cmp(x):
    qp, sp = m._quantize_activation(x, h)
    qf, sf = m._quantize_activation_fused(x, h, m._module)
    return qp, sp, qf, sf
# zeros
x = torch.zeros((1, 2048), dtype=torch.bfloat16, device='cuda')
qp, sp, qf, sf = cmp(x)
print('zeros sp bits', hex(bits(sp[0])), 'sf bits', hex(bits(sf[0])), 'vals', sp[0].item(), sf[0].item())
print('zeros all sp', sp.cpu().numpy().view(np.uint32)[:4], 'sf', sf.cpu().numpy().view(np.uint32)[:4])
# random values across scales
for scale in [0.01, 1.0, 10.0, 100.0]:
    x = (torch.randn((1, 6144), device='cuda') * scale).to(torch.bfloat16)
    qp, sp, qf, sf = cmp(x)
    am = sp.cpu().numpy() * np.float32(127.0)
    a = am.astype(np.float64)
    cand_div = (a / 127.0).astype(np.float32)
    cand_recip = (a.astype(np.float32) * np.float32(1.0 / 127.0)).astype(np.float32)
    sfa = sf.cpu().numpy(); spa = sp.cpu().numpy()
    print('scale', scale, 'n', spa.size, 'n_diff_exact_f32div', int((spa != cand_div).sum()), 'n_sf_eq_recip', int((sfa == cand_recip).sum()), 'n_sf_eq_div', int((sfa == cand_div).sum()), 'n_sp_eq_div', int((spa == cand_div).sum()))
    if (spa != sfa).any():
        idx = np.where(spa != sfa)[0][:5]
        for i in idx:
            print('  idx', i, 'sp', hex(bits(spa[i])), 'sf', hex(bits(sfa[i])), 'canddiv', hex(bits(cand_div[i])), 'recip', hex(bits(cand_recip[i])))
    print('  sf diff from sp bits hist', np.bincount(np.abs(sfa.view(np.int32)-spa.view(np.int32)), minlength=5)[:5].tolist())
