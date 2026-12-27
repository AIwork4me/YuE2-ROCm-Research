#!/usr/bin/env python3
"""F04 B1 (fp64 butterfly) isolated verification vs exact reference and B0.

Loads the isolated B1 kernel module (NOT the production extension) and compares
its quantisation with the corrected exact reference on: (a) the 2310 captured
activations of B_p187_c0, (b) the 4 extended trajectories' captures, and reports
how B1 differs from B0.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import torch

E = Path("/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.5/rx7900xtx-final-qualification")
A = E / "analysis" / "f04"
B1CU = A / "csrc" / "block_int8_gemv_b1.cu"


def build_b1():
    from torch.utils.cpp_extension import load
    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    return load(name="yue2_int8_block_gemv_b1_f04", sources=[str(B1CU)],
                extra_cflags=["-O2"],
                extra_cuda_cflags=["-O3", "-D__HIP_PLATFORM_AMD__=1", "--offload-arch=" + arch],
                verbose=False)


def main() -> int:
    t0 = time.time()
    from sglang.srt.models.yue2 import int8_h128 as m
    b1 = build_b1()
    print("b1 built", round(time.time() - t0, 1), flush=True)
    h = m.hadamard(128, device="cuda")
    hc = m._H128_COEFF
    b0 = m._module()

    def exact_ref(x):
        k = x.shape[-1]; nb = k // 128
        rot64 = x.double().view(1, nb, 128) @ h.double()
        rot = rot64.view(1, k).to(torch.bfloat16)
        rb = rot.view(1, nb, 128).float()
        amax = rb.abs().amax(dim=2, keepdim=True).clamp_min(1e-8)
        scale = (amax.to(torch.float64) / 127.0).float()
        q = torch.round(rb / scale).clamp(-127, 127).to(torch.int8)
        return q.view(1, -1), scale.view(-1).float()

    def run_b1(x):
        k = x.shape[-1]; nb = k // 128
        q = torch.empty((1, k), dtype=torch.int8, device="cuda")
        s = torch.empty((nb,), dtype=torch.float32, device="cuda")
        b1.quantize_act_h128(x.reshape(1, k), q, s, hc)
        return q, s

    def run_b0(x):
        return m._quantize_activation_fused(x, h, m._module)

    def metrics(q, s, qr, sr):
        cm = int((q != qr).sum())
        dq = q.float() * s.repeat_interleave(128)
        dr = qr.float() * sr.repeat_interleave(128)
        return {"code_mismatch": cm, "code_agreement": 1.0 - cm / q.numel(),
                "code_max_abs_diff": int((q.to(torch.int16) - qr.to(torch.int16)).abs().max()),
                "scale_max_rel_diff": float(((s - sr).abs() / sr.clamp_min(1e-30)).max()),
                "dequant_relative_l2": float((dq - dr).norm() / dr.norm().clamp_min(1e-30))}

    # ---------- original 2310 captured activations ----------
    u = np.load(A / "captured_x_u16.npy").astype(np.uint16)
    rows = [json.loads(l) for l in (A / "per_activation2.jsonl").open()]
    rec = {"codes": 0, "b1_vs_exact_mismatch": 0, "b0_vs_exact_mismatch": 0,
           "b1_vs_b0_code_diff": 0, "b1_vs_b0_acts_differ": 0,
           "b1_vs_exact_deq_max": 0.0, "b1_vs_exact_scale_rel_max": 0.0,
           "b1_vs_exact_code_max_abs_diff": 0, "b1_vs_b0_scale_diff": 0}
    for r in rows:
        xa = torch.from_numpy(u[r["offset"]:r["offset"] + r["K"]].view(np.int16)).view(torch.bfloat16).reshape(1, -1).cuda()
        qe, se = exact_ref(xa)
        q1, s1 = run_b1(xa)
        q0, s0 = run_b0(xa)
        me1 = metrics(q1, s1, qe, se)
        m0e = metrics(q0, s0, qe, se)
        m10 = metrics(q1, s1, q0, s0)
        rec["codes"] += xa.numel()
        rec["b1_vs_exact_mismatch"] += me1["code_mismatch"]
        rec["b0_vs_exact_mismatch"] += m0e["code_mismatch"]
        rec["b1_vs_b0_code_diff"] += m10["code_mismatch"]
        rec["b1_vs_b0_acts_differ"] += int(m10["code_mismatch"] > 0)
        rec["b1_vs_exact_deq_max"] = max(rec["b1_vs_exact_deq_max"], me1["dequant_relative_l2"])
        rec["b1_vs_exact_scale_rel_max"] = max(rec["b1_vs_exact_scale_rel_max"], me1["scale_max_rel_diff"])
        rec["b1_vs_exact_code_max_abs_diff"] = max(rec["b1_vs_exact_code_max_abs_diff"], me1["code_max_abs_diff"])
        rec["b1_vs_b0_scale_diff"] += int(m10["scale_max_rel_diff"] > 0)
    print("original", json.dumps(rec), flush=True)

    # ---------- extended captured activations ----------
    ext = {"acts": 0, "codes": 0, "b1_vs_exact_mismatch": 0,
           "b1_vs_exact_deq_max": 0.0, "b1_vs_exact_scale_rel_max": 0.0,
           "bytes_vs_b0": None}
    for slot in ["B_p031_c0", "B_p022_c0", "B_p120_c0", "B_p101_c0"]:
        f = A / f"extended_captured_{slot}.npz"
        if not f.exists():
            print("missing extended capture", slot, flush=True)
            continue
        z = np.load(f)
        xu = z["x_u16"]; ks = z["K"]; off = 0
        for i in range(len(ks)):
            k = int(ks[i])
            xa = torch.from_numpy(xu[off:off + k].view(np.int16)).view(torch.bfloat16).reshape(1, -1).cuda()
            off += k
            qe, se = exact_ref(xa)
            q1, s1 = run_b1(xa)
            me1 = metrics(q1, s1, qe, se)
            ext["acts"] += 1; ext["codes"] += k
            ext["b1_vs_exact_mismatch"] += me1["code_mismatch"]
            ext["b1_vs_exact_deq_max"] = max(ext["b1_vs_exact_deq_max"], me1["dequant_relative_l2"])
            ext["b1_vs_exact_scale_rel_max"] = max(ext["b1_vs_exact_scale_rel_max"], me1["scale_max_rel_diff"])
        print("extended", slot, "acts", len(ks), "cum mismatch", ext["b1_vs_exact_mismatch"], flush=True)

    out = {"schema": "yue2-qual-v15-f04-b1-verify/1",
           "b1_cu": str(B1CU),
           "b1_cu_sha256": "f4036ff93eb2f8d8ef3f34c1ac0f5acdf41148dd4cdff7eba89187a4d14531a3",
           "original_2310": rec, "extended_4traj": ext,
           "elapsed_s": round(time.time() - t0, 1)}
    (A / "b1_verify.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
