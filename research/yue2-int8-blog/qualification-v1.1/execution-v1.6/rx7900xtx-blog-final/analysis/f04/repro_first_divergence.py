#!/usr/bin/env python3
"""Minimal reproducer for the first INT8 H128 activation-quantisation divergence.

Run after activating the ROCm 10.1 runtime and D/env_v14.sh, e.g.:
  source /home/rocm/yue2-int8-blog-1.4/runtime-rocm101/activate_rocm101.sh
  source $D/env_v14.sh
  $YUE2_PYTHON $E/analysis/f04/repro_first_divergence.py

Uses the saved bf16 input vector (K=6144) from the first diverging capture
(B_p187_c0 capture seq 11, 1.down, flat index 4041, block 31 offset 73).
It prints old-reference code, corrected-reference code, fused-kernel code and the
fp64-exact rotation value.  Expected: old -77 vs fused -78; corrected == fused -78.
"""
import json
import math
import os
from pathlib import Path

import numpy as np
import torch

A = Path(__file__).resolve().parent
E = A.parents[1]
raw = json.loads((A / "first_divergence_raw.json").read_text())
K = raw["K"]
idx = raw["flat_index"]

u = np.load(A / "first_divergence_input.npy").astype(np.uint16)
x = torch.from_numpy(u.view(np.int16)).view(torch.bfloat16).reshape(1, K).cuda()

from sglang.srt.models.yue2 import int8_h128 as m

h = m.hadamard(128, device="cuda")

# old reference (v1.4 arithmetic) - always available as _quantize_activation_legacy
q_old, s_old = m._quantize_activation_legacy(x, h)
# corrected reference (exact default; explicit env for clarity)
os.environ["SGLANG_YUE2_INT8_QUANT_REF"] = "exact"
q_new, s_new = m._quantize_activation(x, h)
# fused B0 kernel
q_f, s_f = m._quantize_activation_fused(x, h, m._module)

# fp64-exact rotated value for the element
hh = torch.ones((1, 1), dtype=torch.float32)
while hh.shape[0] < 128:
    hh = torch.cat([torch.cat([hh, hh], 1), torch.cat([hh, -hh], 1)], 0)
hh = (hh / math.sqrt(128)).to(torch.bfloat16)
ex = (x.double().view(1, -1, 128) @ hh.double()).reshape(1, -1)
exv = float(ex[0, idx]); exb = float(ex[0, idx].to(torch.bfloat16))

b = raw["block_index"]
print("first divergence: seq", raw["capture_seq"], raw["key"], "flat", idx,
      "block", b, "offset", idx % 128)
print("code old_ref=%d corrected_ref=%d fused=%d" % (
    int(q_old[0, idx]), int(q_new[0, idx]), int(q_f[0, idx])))
print("scale old=%.17g corrected=%.17g fused=%.17g" % (
    float(s_old[b]), float(s_new[b]), float(s_f[b])))
print("rot_bf16: old=%.11g  fused=%.11g  exact_fp64=%.17g -> bf16 %.11g" % (
    raw["reference"]["rot_bf16"], raw["fused"]["rot_bf16"], exv, exb))
print("quotient rot/scale: old=%.6f (round %d)  fused=%.6f (round %d)  exact=%.6f" % (
    raw["reference"]["rot_bf16"] / float(s_old[b]), int(q_old[0, idx]),
    raw["fused"]["rot_bf16"] / float(s_f[b]), int(q_f[0, idx]), exv / float(s_f[b])))
print("block rot bf16 differences old-vs-fused:", int((torch.tensor(raw["block_ref_rot_bf16"]).float() != torch.tensor(raw["block_fused_rot_bf16"])).sum()))
print("corrected reference == fused on this activation:", bool((q_new == q_f).all()))
print("old reference mismatches on this activation:", int((q_old != q_f).sum()))
