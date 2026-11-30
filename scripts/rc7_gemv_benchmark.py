#!/usr/bin/env python3
"""RC7 M4 — AMD JIT BF16 GEMV benchmark & numerics on gfx1100.

Kernel-level: real YuE2-3B decode linear shapes (N×K, batch-1 bf16):
  lm_head 184704×2048, q 2048×2048, k/v 1024×2048, o 2048×2048,
  gate/up 6144×2048, down 2048×6144.

Compares torch F.linear (rocBLAS/hipBLASLt path) against the author's JIT
GEMV (sglang.srt.models.yue2.gemv_amdgpu.linear) for latency, effective
bandwidth and numeric error vs an FP32 upcast reference.

Also verifies the contract: fallback on non-contiguous input, K not %8,
multi-row batches, bias path, and real dispatch counters (module patch
coverage) are covered by tests/test_rc7_gemv_contract.py.
"""
from __future__ import annotations

import json
import os
import sys

import torch
import torch.nn.functional as F

SHAPES = [
    ("lm_head", 184704, 2048),
    ("q_proj", 2048, 2048),
    ("k_proj", 1024, 2048),
    ("v_proj", 1024, 2048),
    ("o_proj", 2048, 2048),
    ("gate_proj", 6144, 2048),
    ("up_proj", 6144, 2048),
    ("down_proj", 2048, 6144),
]


def bench(fn, iters=200):
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    for _ in range(20):
        fn()
    torch.cuda.synchronize()
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / iters


def main() -> int:
    assert torch.version.hip is not None, "ROCm GPU required"
    os.environ.setdefault("SGLANG_YUE2_JIT_GEMV", "1")
    from sglang.srt.models.yue2 import gemv_amdgpu

    if not gemv_amdgpu.enabled():
        print("SGLANG_YUE2_JIT_GEMV=1 required")
        return 2

    # Build the module FIRST (JIT compile happens here, never in a request).
    t0 = __import__("time").perf_counter()
    gemv_amdgpu._module()
    build_s = __import__("time").perf_counter() - t0
    print(f"[build] JIT GEMV compiled in {build_s:.1f}s "
          f"(cache: torch cpp_extension default dir)")

    torch.manual_seed(831001)
    rows = []
    for name, N, K in SHAPES:
        w = torch.randn(N, K, device="cuda", dtype=torch.bfloat16) * 0.02
        x = torch.randn(1, K, device="cuda", dtype=torch.bfloat16)
        w32, x32 = w.float(), x.float()

        t_linear = bench(lambda: F.linear(x, w))
        t_gemv = bench(lambda: gemv_amdgpu.linear(x, w))
        bytes_w = N * K * 2
        ref = x32 @ w32.T  # fp32 reference
        out = gemv_amdgpu.linear(x, w).float()
        lin = F.linear(x, w).float()
        d_gemv = (out - ref).abs()
        d_lin = (lin - ref).abs()
        row = dict(
            layer=name, N=N, K=K, bytes=bytes_w,
            linear_ms=round(t_linear, 4), gemv_ms=round(t_gemv, 4),
            speedup=round(t_linear / t_gemv, 3),
            bw_linear_gbs=round(bytes_w / (t_linear * 1e6), 1),
            bw_gemv_gbs=round(bytes_w / (t_gemv * 1e6), 1),
            gemv_max_abs_err=float(d_gemv.max()),
            gemv_mean_abs_err=float(d_gemv.mean()),
            linear_max_abs_err=float(d_lin.max()),
            rel_err_ref=float(d_gemv.max() / (ref.abs().max() + 1e-9)),
            nonfinite=bool((~torch.isfinite(out)).any()),
        )
        rows.append(row)
        print(f"{name:10s} {N}x{K}: F.linear {t_linear:.4f} ms "
              f"({row['bw_linear_gbs']} GB/s) | GEMV {t_gemv:.4f} ms "
              f"({row['bw_gemv_gbs']} GB/s) | x{row['speedup']} | "
              f"max_err {row['gemv_max_abs_err']:.3e} "
              f"(F.linear {row['linear_max_abs_err']:.3e})")

    out_path = os.environ.get("RC7_GEMV_OUT", "/data/yue2/rc7/04_gemv_results.json")
    json.dump(dict(gpu=torch.cuda.get_device_name(0),
                   arch=torch.cuda.get_device_properties(0).gcnArchName,
                   build_seconds=round(build_s, 1), rows=rows),
              open(out_path, "w"), indent=1)
    print(f"[saved] {out_path}")
    bad = [r for r in rows if r["nonfinite"] or r["rel_err_ref"] > 1e-2]
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
