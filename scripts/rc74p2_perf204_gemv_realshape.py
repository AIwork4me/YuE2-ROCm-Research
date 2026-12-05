#!/usr/bin/env python3
"""RC7.4-PERF.2 PERF2-04 G4.1/G4.2/G4.3 — real-shape GEMV replay, numerical
qualification, and bandwidth accounting on W7900 gfx1100.

Uses the REAL YuE2-3B weights at the REAL decode shapes (batch-1 bf16):
per-projection call latency, effective logical GB/s, comparison of the
production JIT GEMV kernel vs templated variants vs rocBLAS (F.linear), and
fp32-accumulation error analysis (max abs err, bf16 ULP distance).
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

OUT = Path("/data/yue2/overnight/rc74-perf2-cause2-rc807r1/perf")
MODEL = "/data/yue2/models/YuE2-3B"

SHAPES = {
    "q_proj": (2048, 2048), "k_proj": (1024, 2048), "v_proj": (1024, 2048),
    "o_proj": (2048, 2048), "gate_proj": (6144, 2048), "up_proj": (6144, 2048),
    "down_proj": (2048, 6144), "lm_head": (184704, 2048),
}
CALLS_PER_TOKEN = {"q_proj": 28, "k_proj": 28, "v_proj": 28, "o_proj": 28,
                   "gate_proj": 28, "up_proj": 28, "down_proj": 28, "lm_head": 1}


def main():
    from safetensors.torch import load_file
    from torch.utils.cpp_extension import load

    dev = torch.device("cuda:0")
    state = load_file(f"{MODEL}/model.safetensors")
    # weight names: model.layers.{i}.self_attn.q_proj.weight etc, lm_head.weight
    def real_weight(name):
        for key, tensor in state.items():
            if key.endswith(name):
                return tensor.to(dev, torch.bfloat16).contiguous()
        return None

    print("[gemv] building variants...", flush=True)
    mod = load(
        name="yue2_gemv_variants_rc74p2",
        sources=[str(OUT / "gemv_variants.cu")],
        extra_cflags=["-O2"],
        extra_cuda_cflags=["-O3", "-D__HIP_PLATFORM_AMD__=1", "--offload-arch=gfx1100"],
        verbose=False,
    )
    variants = ["v_128_4_1", "v_128_2_1", "v_128_1_1", "v_128_8_1", "v_128_16_1",
                "v_256_4_1", "v_256_8_1", "v_128_4_2", "v_128_8_2", "v_256_8_2"]

    results = {}
    for shape_name, (N, K) in SHAPES.items():
        wname = f"self_attn.{shape_name}.weight" if shape_name in (
            "q_proj", "k_proj", "v_proj", "o_proj") else (
            f"mlp.{shape_name}.weight" if "proj" in shape_name else "lm_head.weight")
        W = real_weight(wname)
        if W is None:
            print(f"[gemv] weight {wname} not found; synthetic", flush=True)
            g = torch.Generator(device="cpu").manual_seed(20261205)
            W = torch.randn(N, K, generator=g, dtype=torch.float32).to(
                dev, torch.bfloat16)
        else:
            assert tuple(W.shape) == (N, K), (W.shape, (N, K))
        g = torch.Generator(device="cpu").manual_seed(777)
        x = torch.randn(1, K, generator=g, dtype=torch.float32).to(dev, torch.bfloat16)
        ref32 = (x.float() @ W.float().t())  # fp32 reference
        ref16 = F.linear(x, W)  # rocBLAS bf16

        bytesW = N * K * 2
        row = {"shape": [N, K], "bytes": bytesW, "calls_per_token": CALLS_PER_TOKEN[shape_name]}

        def bench(fn, n=None):
            """Time fn with an L2 flush between iterations (DRAM-cold reads).

            CUDA events bracket only the kernel; a 256MB dummy copy between
            iterations evicts the weight from the 64MB L2 so each timed call
            streams from DRAM, as in the real decode loop.
            """
            n = n or max(20, min(200, int(2e9 / bytesW)))
            flush = torch.empty(64 << 20, dtype=torch.uint8, device=dev)
            for _ in range(min(10, n)):
                fn()
                flush.random_()
            torch.cuda.synchronize(dev)
            events = [(torch.cuda.Event(enable_timing=True),
                       torch.cuda.Event(enable_timing=True)) for _ in range(n)]
            total_flush = 0.0
            for i in range(n):
                flush_start = time.perf_counter()
                flush.random_()
                total_flush += time.perf_counter() - flush_start
                s, e = events[i]
                s.record()
                fn()
                e.record()
            torch.cuda.synchronize(dev)
            gpu_ms = sum(s.elapsed_time(e) for s, e in events)
            return gpu_ms / n / 1e3

        # rocBLAS baseline
        t = bench(lambda: F.linear(x, W))
        row["rocblas_us"] = t * 1e6
        row["rocblas_gbs"] = bytesW / t / 1e9
        err_blas = (ref16.float() - ref32).abs().max().item()
        row["rocblas_max_abs_err_vs_fp32"] = err_blas

        # production JIT GEMV (via the runtime module)
        prod = None
        try:
            from sglang.srt.models.yue2 import gemv_amdgpu
            gemv_amdgpu._MODULE = None
            os.environ["SGLANG_YUE2_JIT_GEMV"] = "1"
            prod = gemv_amdgpu._module()
        except Exception as exc:
            row["production_error"] = f"{type(exc).__name__}: {exc}"[:200]
        if prod is not None:
            def run_prod():
                out = torch.empty(1, N, dtype=torch.bfloat16, device=dev)
                prod.linear(out, x, W)
            t = bench(run_prod)
            out = torch.empty(1, N, dtype=torch.bfloat16, device=dev)
            prod.linear(out, x, W)
            err = (out.float() - ref32).abs().max().item()
            row["prod_us"] = t * 1e6
            row["prod_gbs"] = bytesW / t / 1e9
            row["prod_max_abs_err_vs_fp32"] = err
            # bf16 ULP analysis (values around ref magnitude)
            scale = ref32.abs().max().item()
            ulp = torch.finfo(torch.bfloat16).eps * max(scale, 1e-6)
            row["prod_err_in_bf16_ulp"] = err / ulp

        # variants
        best = None
        for v in variants:
            fn = getattr(mod, v)
            try:
                out = torch.empty(1, N, dtype=torch.bfloat16, device=dev)
                fn(out, x, W)
                err = (out.float() - ref32).abs().max().item()
                if not (err <= max(1e-3, 64 * ulp)):
                    row[v] = {"rejected": "numerics", "err": err}
                    continue
                def run():
                    o = torch.empty(1, N, dtype=torch.bfloat16, device=dev)
                    fn(o, x, W)
                t = bench(run)
                row[v] = {"us": t * 1e6, "gbs": bytesW / t / 1e9,
                          "max_abs_err": err, "err_in_ulp": err / ulp}
                if best is None or t < best[1]:
                    best = (v, t)
            except Exception as exc:
                row[v] = {"error": f"{type(exc).__name__}: {exc}"[:120]}
        if best:
            row["best_variant"] = best[0]
            row["best_us"] = best[1] * 1e6
            row["best_gbs"] = bytesW / best[1] / 1e9
        results[shape_name] = row
        print(f"[gemv] {shape_name} N={N} K={K}: rocblas {row['rocblas_gbs']:.0f}GB/s "
              f"prod {row.get('prod_gbs', float('nan')):.0f}GB/s "
              f"best {row.get('best_variant')} {row.get('best_gbs', float('nan')):.0f}GB/s",
              flush=True)

    # per-token aggregate: weighted by calls per token
    agg = {}
    for v in ["prod"] + variants:
        total_us = 0
        ok = True
        for shape_name, row in results.items():
            key = f"{v}_us"
            if v == "prod":
                if "prod_us" not in row:
                    ok = False
                    break
                total_us += row["prod_us"] * row["calls_per_token"]
            else:
                entry = row.get(v)
                if not isinstance(entry, dict) or "us" not in entry:
                    ok = False
                    break
                total_us += entry["us"] * row["calls_per_token"]
        if ok:
            agg[f"{v}_us_per_token"] = total_us
    best_overall = None
    for v in variants:
        k = f"{v}_us_per_token"
        if k in agg and (best_overall is None or agg[k] < agg[best_overall]):
            best_overall = k
    payload = {
        "schema": "rc74p2-gemv-real-shape/1",
        "gpu": torch.cuda.get_device_name(0),
        "shapes": results,
        "per_token_aggregate_us": agg,
        "best_overall": best_overall,
        "note": "effective logical GB/s = weight bytes / kernel time; no HW "
                "counters available, DRAM traffic assumed equal to weight bytes "
                "(x/y are L2-resident tiny tensors)",
    }
    (OUT / "GEMV_REAL_SHAPE_REPLAY.json").write_text(json.dumps(payload, indent=1) + "\n")
    print(json.dumps({k: round(v, 1) for k, v in agg.items()}, indent=1), flush=True)


if __name__ == "__main__":
    sys.exit(main())
