#!/usr/bin/env python3
"""RC7 M2.3 — YuE2-realistic TopK wrapper benchmark on gfx1100.

Benchmarks the FULL SGLang wrapper path (fast_topk_amdgpu.topk: shift
normalization + radix kernel + gather + sort + slice) vs torch.topk, at the
real YuE2 vocab width (184704), batch 1 (batch 2 for CFG), k in
{10,20,50,100} (padded to 512 by the wrapper), with logit distributions that
match the AR phases. Values are gathered from raw scores, so correctness is
checked exactly against torch.topk (set + sorted values + indices valid).

Run under the physical GPU lock:
  FLASH_FLOAT_JIT_ROOT=<kernel path> python scripts/rc7_kernel_topk_benchmark.py
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/data/yue2/rc7/02_topk_wrapper_bench.json")
    ap.add_argument("--vocab", type=int, default=184704)
    ap.add_argument("--iters", type=int, default=100)
    args = ap.parse_args()

    assert torch.version.hip is not None, "ROCm-only benchmark"
    device = torch.device("cuda")
    torch.manual_seed(831001)

    from sglang.kernels.ops import fast_topk_amdgpu as wrapper

    # Real-path availability probe: must BOTH build AND run (M2 contract).
    supported = wrapper.is_deepselect_supported()
    print(f"[probe] is_deepselect_supported() = {supported}")

    def bench(fn, iters=None):
        iters = iters or args.iters
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        for _ in range(10):
            fn()
        torch.cuda.synchronize()
        s.record()
        for _ in range(iters):
            fn()
        e.record()
        torch.cuda.synchronize()
        return s.elapsed_time(e) / iters

    rows = []
    for B in (1, 2):
        for dist in ("logits", "gaussian", "abc"):
            if dist == "logits":       # semantic phase: wide spread post-softmax scores
                x = torch.randn(B, args.vocab, device=device) * 8.0 + 4.0
            elif dist == "gaussian":   # narrow centred spread
                x = torch.randn(B, args.vocab, device=device) * 32.0 + 128.0
            else:                       # abc phase: sharper peak, one hot-ish tail
                x = torch.randn(B, args.vocab, device=device) * 4.0
                x[0, 0] += 30.0
            for k in (10, 20, 50, 100):
                t_torch = bench(lambda: torch.topk(x, k, dim=-1, sorted=True))
                t_wrap = bench(
                    lambda: wrapper.topk(x, k, sorted=True, indices_type=torch.int32,
                                         return_value=True))
                vals, idx = wrapper.topk(x, k, sorted=True, indices_type=torch.int32,
                                         return_value=True)
                rv, ri = torch.topk(x, k, dim=-1, sorted=True)
                exact_vals = torch.allclose(vals, rv, rtol=0, atol=0)
                set_ok = set(idx[0].tolist()) == set(ri[0].tolist())
                idx_ok = bool(((idx >= 0) & (idx < args.vocab)).all())
                row = dict(
                    B=B, dist=dist, k=k, torch_ms=round(t_torch, 4),
                    wrapper_ms=round(t_wrap, 4),
                    speedup=round(t_torch / t_wrap, 3),
                    exact_values=exact_vals, exact_set=set_ok, indices_valid=idx_ok,
                )
                rows.append(row)
                print(f"B={B} {dist:8s} k={k:3d}: torch {t_torch:.4f} ms | "
                      f"wrapper {t_wrap:.4f} ms | x{t_torch / t_wrap:.2f} | "
                      f"vals_exact={exact_vals} set_exact={set_ok} idx_ok={idx_ok}")

    out = {
        "gpu": torch.cuda.get_device_name(0),
        "arch": torch.cuda.get_device_properties(0).gcnArchName,
        "torch": torch.__version__,
        "hip": torch.version.hip,
        "wrapper": "sglang.kernels.ops.fast_topk_amdgpu (full path)",
        "vocab": args.vocab,
        "probe_supported": supported,
        "rows": rows,
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    print(f"[saved] {args.out}")
    bad = [r for r in rows if not (r["exact_values"] and r["exact_set"] and r["indices_valid"])]
    if bad:
        print(f"FAIL: {len(bad)} rows incorrect")
        return 1
    print("ALL rows exact (values, set, indices)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
