#!/usr/bin/env python3
"""Microbenchmark the W7900 YuE2 BF16/INT8 GEMV and fused H128 quant kernels."""
from __future__ import annotations

import argparse
import csv
import json
import os
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from sglang.srt.models.yue2 import gemv_amdgpu as g
from sglang.srt.models.yue2 import int8_h128 as q


def timed_us(fn, iters: int, warm: int = 10) -> float:
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return float(s.elapsed_time(e) / iters * 1000.0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-csv", required=True)
    args = ap.parse_args()
    os.environ.setdefault("SGLANG_YUE2_JIT_GEMV", "1")
    os.environ.setdefault("SGLANG_YUE2_INT8", "1")
    torch.manual_seed(0)
    g._module()
    q._module()
    h = q.hadamard(128, torch.device("cuda"))
    shapes = [("q_o", 2048, 2048), ("k_v", 1024, 2048), ("gate_up", 6144, 2048),
              ("down", 2048, 6144), ("lm_head", 184704, 2048)]
    rows = []
    for name, n, k in shapes:
        w = (torch.randn(n, k, device="cuda", dtype=torch.bfloat16) * 0.02).contiguous()
        x = torch.randn(1, k, device="cuda", dtype=torch.bfloat16)
        qw, sw = q._quantize_weight(w, h)
        xq, xs = q._quantize_activation(x, h)
        out8 = torch.empty((1, n), dtype=torch.bfloat16, device="cuda")
        mod = q._module()
        # correctness vs dequantized reference
        out8.zero_()
        mod.linear(out8, xq, qw, xs, sw)
        torch.cuda.synchronize()
        w_deq = (qw.float() * sw[:, None]).to(torch.bfloat16)
        x_deq = (xq.float() * xs.repeat_interleave(128)).to(torch.bfloat16)
        ref = F.linear(x_deq, w_deq).float()
        rel = float((out8.float() - ref).norm() / ref.norm())
        us_f = timed_us(lambda: F.linear(x, w), args.iters)
        us_g = timed_us(lambda: g.linear(x, w), args.iters)
        us_8 = timed_us(lambda: mod.linear(out8, xq, qw, xs, sw), args.iters)
        row = {
            "shape": name, "n": n, "k": k,
            "bf16_f_linear_us": round(us_f, 3),
            "bf16_jit_gemv_us": round(us_g, 3),
            "int8_block_gemv_us": round(us_8, 3),
            "bf16_f_linear_gbs": round((n * k * 2) / (us_f * 1e3), 2),
            "bf16_jit_gemv_gbs": round((n * k * 2) / (us_g * 1e3), 2),
            "int8_gemv_gbs": round((n * k) / (us_8 * 1e3), 2),
            "speedup_int8_vs_f_linear": round(us_f / us_8, 4),
            "speedup_int8_vs_jit_gemv": round(us_g / us_8, 4),
            "dequant_ref_rel_l2": round(rel, 6),
            "bf16_memory_bytes": n * k * 2,
            "int8_memory_bytes": n * k,
        }
        rows.append(row)
        print(f"{name:8s} {n}x{k}: F={us_f:.1f}us JIT={us_g:.1f}us INT8={us_8:.1f}us "
              f"speedupJIT={row['speedup_int8_vs_jit_gemv']:.2f}x rel={rel:.5f}", flush=True)

    # fused activation quant vs reference, K=2048 and K=6144
    quant_rows = []
    for k in (2048, 6144):
        x = torch.randn(1, k, device="cuda", dtype=torch.bfloat16)
        yr, sr = q._quantize_activation(x, h)
        out = torch.empty((1, k), dtype=torch.int8, device="cuda")
        sc = torch.empty((k // 128,), dtype=torch.float32, device="cuda")
        hc = q._H128_COEFF
        mod = q._module()
        mod.quantize_act_h128(x, out, sc, hc)
        torch.cuda.synchronize()
        q_equal = float((out == yr).float().mean())
        q_maxdiff = int((out.int() - yr.int()).abs().max())
        scale_maxdiff = float((sc - sr).abs().max())
        def run_ref():
            return q._quantize_activation(x, h)
        def run_fast():
            o = torch.empty((1, k), dtype=torch.int8, device="cuda")
            s2 = torch.empty((k // 128,), dtype=torch.float32, device="cuda")
            mod.quantize_act_h128(x, o, s2, hc)
            return o, s2
        us_ref = timed_us(run_ref, args.iters, 10)
        us_fast = timed_us(run_fast, args.iters, 10)
        quant_rows.append({
            "k": k, "python_ref_us": round(us_ref, 3), "fused_kernel_us": round(us_fast, 3),
            "speedup": round(us_ref / us_fast, 4),
            "int8_elements_equal_fraction": round(q_equal, 8),
            "int8_max_abs_diff": q_maxdiff,
            "scale_max_abs_diff": round(scale_maxdiff, 12),
        })
        print(f"quant k={k}: ref={us_ref:.1f}us fused={us_fast:.1f}us speedup={us_ref/us_fast:.2f}x "
              f"q_equal={q_equal:.6f} scale_diff={scale_maxdiff:.3e}", flush=True)

    # profiler kernel-only times (single kernel durations on device)
    kernel_profile = {}
    x = torch.randn(1, 2048, device="cuda", dtype=torch.bfloat16)
    out = torch.empty((1, 2048), dtype=torch.int8, device="cuda")
    sc = torch.empty((16,), dtype=torch.float32, device="cuda")
    hc = q._H128_COEFF
    for _ in range(10):
        q._module().quantize_act_h128(x, out, sc, hc)
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        for _ in range(100):
            q._module().quantize_act_h128(x, out, sc, hc)
        torch.cuda.synchronize()
    for evt in prof.key_averages():
        if "quantize_act_h128_kernel" in evt.key:
            dev_us = float(getattr(evt, "self_device_time_total", getattr(evt, "self_cuda_time_total", 0.0)))
            kernel_profile["quantize_act_h128_kernel_avg_us"] = round(dev_us / max(evt.count, 1), 3)
            kernel_profile["quantize_act_h128_launches"] = int(evt.count)
    w = torch.randn(2048, 2048, device="cuda", dtype=torch.bfloat16) * 0.02
    qw, sw = q._quantize_weight(w, h)
    xq, xs = q._quantize_activation(x, h)
    out8 = torch.empty((1, 2048), dtype=torch.bfloat16, device="cuda")
    for _ in range(10):
        q._module().linear(out8, xq, qw, xs, sw)
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        for _ in range(100):
            q._module().linear(out8, xq, qw, xs, sw)
        torch.cuda.synchronize()
    for evt in prof.key_averages():
        if "gemv_int8_block_kernel" in evt.key:
            dev_us = float(getattr(evt, "self_device_time_total", getattr(evt, "self_cuda_time_total", 0.0)))
            kernel_profile["gemv_int8_block_kernel_2048x2048_avg_us"] = round(dev_us / max(evt.count, 1), 3)
            kernel_profile["gemv_int8_block_kernel_launches"] = int(evt.count)

    # Flash Float AMDGPU radix TopK vs torch.topk on YuE2 vocab shape
    topk_result = {}
    try:
        from sglang.kernels.ops import fast_topk_amdgpu as ft
        logits = torch.randn(1, 184960, device="cuda", dtype=torch.float32)
        ft.topk(logits, 100, sorted=True, indices_type=torch.int64, return_value=True)
        torch.cuda.synchronize()
        vals, idx = ft.topk(logits, 100, sorted=True, indices_type=torch.int64, return_value=True)
        tv, ti = torch.topk(logits, 100, dim=-1)
        torch.cuda.synchronize()
        us_adapter = timed_us(lambda: ft.topk(logits, 100, sorted=True, indices_type=torch.int64, return_value=True), args.iters, 20)
        us_torch = timed_us(lambda: torch.topk(logits, 100, dim=-1), args.iters, 20)
        topk_result = {
            "shape": "1x184960_vocab", "k": 100,
            "adapter_topk_us": round(us_adapter, 3),
            "torch_topk_us": round(us_torch, 3),
            "speedup": round(us_torch / us_adapter, 4),
            "indices_exact_match": bool(torch.equal(idx.long(), ti)),
            "values_exact_match": bool(torch.equal(vals, tv)),
            "backend": "flash-float-jit-kernels AMDGPU radix (padded k=512 bucket)",
        }
        print(f"topk vocab: adapter={us_adapter:.1f}us torch={us_torch:.1f}us "
              f"speedup={us_torch/us_adapter:.2f}x exact={torch.equal(idx.long(), ti)}", flush=True)
    except Exception as exc:
        topk_result = {"error": f"{type(exc).__name__}: {exc}"}
        print("topk benchmark skipped/error:", topk_result["error"], flush=True)
    result = {"schema": 1, "device": torch.cuda.get_device_name(0),
              "gcn_arch": torch.cuda.get_device_properties(0).gcnArchName,
              "gemv_shapes": rows, "activation_quant": quant_rows,
              "kernel_profile": kernel_profile, "topk": topk_result}
    outj, outc = Path(args.out_json), Path(args.out_csv)
    outj.parent.mkdir(parents=True, exist_ok=True)
    outc.parent.mkdir(parents=True, exist_ok=True)
    outj.write_text(json.dumps(result, indent=2), encoding="utf-8")
    with outc.open("w", newline="", encoding="utf-8") as f:
        wtr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wtr.writeheader(); wtr.writerows(rows)
    print("wrote", outj, outc)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
