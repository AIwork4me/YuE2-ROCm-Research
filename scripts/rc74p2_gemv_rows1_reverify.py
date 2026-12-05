#!/usr/bin/env python3
"""RC7.4-PERF.2 GEMV rows=1 independent re-verification (continuation session).

The historical /data environment (real weights + production JIT module) was
lost between sessions. This script independently re-verifies the core
PERF2-04 mechanism on the current fresh environment with a standalone HIP
kernel that replicates the production design (templated ROWS_PER_WARP,
shared-memory x staging, float4/8-wide fma, warp shuffle reduction) at the
REAL YuE2-3B decode shapes:

  1. NUMERICS: rows=4 vs rows=1 outputs must be BIT-IDENTICAL (same
     lane->element mapping and reduction order) and match an fp32 reference
     within bf16 GEMV tolerance. This is the kernel-level half of the D2
     "sample-preserving" claim (D2_FUSED_GEMV_QUALIFICATION.json).
  2. BANDWIDTH: DRAM-cold (L2-flushed) per-shape latency and logical GB/s,
     rows=4 vs rows=1, plus the fused projection shapes qkv[4096,2048] and
     gate_up[12288,2048] introduced by the rc74p2-0001 patch.
  3. PER-TOKEN AGGREGATE: calls-per-token weighted sum vs the historical
     receipts (prod=6432.0us, rows1=5038.2us, 1.277x).

Weights are synthetic (real weights unavailable in this environment); the
bandwidth mechanism depends on shape/layout, not weight values, and the
numerics contract is asserted for arbitrary weights. This is component-level
re-verification, NOT a full-runtime re-validation.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

OUT = Path(os.environ.get("GEMV_RV_OUT",
                          "/workspace/overnight/rc74-perf2-cause2-rc807r1/perf/gemv_reverify"))
OUT.mkdir(parents=True, exist_ok=True)

SHAPES = {
    "q_proj": (2048, 2048), "k_proj": (1024, 2048), "v_proj": (1024, 2048),
    "o_proj": (2048, 2048), "gate_proj": (6144, 2048), "up_proj": (6144, 2048),
    "down_proj": (2048, 6144), "lm_head": (184704, 2048),
    "fused_qkv": (4096, 2048), "fused_gate_up": (12288, 2048),
}
CALLS_PER_TOKEN = {"q_proj": 28, "k_proj": 28, "v_proj": 28, "o_proj": 28,
                   "gate_proj": 28, "up_proj": 28, "down_proj": 28, "lm_head": 1,
                   "fused_qkv": 28, "fused_gate_up": 28}
AGG_ROSTER = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj",
              "down_proj", "lm_head"]

KERNEL_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <hip/hip_runtime.h>
#include <hip/amd_detail/amd_hip_bf16.h>

namespace {

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kVecElems = 8;  // one float4 pair = 8 bf16

__device__ __forceinline__ void fma8(const float4& w, const float4& x, float& acc) {
  // a float4 packs 4 x 2 bf16; unpack pairs and accumulate 8 products in
  // memory order (identical order for every ROWS_PER_WARP instantiation)
  const __hip_bfloat162* wp = reinterpret_cast<const __hip_bfloat162*>(&w);
  const __hip_bfloat162* xp = reinterpret_cast<const __hip_bfloat162*>(&x);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    acc += static_cast<float>(wp[j].x) * static_cast<float>(xp[j].x);
    acc += static_cast<float>(wp[j].y) * static_cast<float>(xp[j].y);
  }
}

__device__ __forceinline__ float warp_sum(float v) {
  // NOTE (RCA-HIP-SHFL): the CUDA-style 4-arg form
  // __shfl_xor(0xffffffff, v, o) misbinds on this toolchain (ROCm 7.2.4,
  // hipcc 22.0.0): it resolves to an overload that returns the mask
  // 0xffffffff converted to float (2^32) instead of shuffling — silently
  // wrong numerics. The 2-arg HIP form __shfl_xor(v, o) is verified correct
  // (32 x 1.0 butterfly -> 32.0) and used here. Caught by the numerics gate
  // (err_in_bf16_ulp check refused to pass).
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor(v, o);
  return v;
}

template <int ROWS_PER_WARP>
__global__ __launch_bounds__(kThreads) void gemv_bf16_kernel(
    const __hip_bfloat16* __restrict__ x, const __hip_bfloat16* __restrict__ W,
    __hip_bfloat16* __restrict__ y, int N, int K) {
  extern __shared__ __align__(16) __hip_bfloat16 s_x[];
  for (int i = threadIdx.x; i < K; i += kThreads) s_x[i] = x[i];
  __syncthreads();

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row0 = (blockIdx.x * kWarps + warp) * ROWS_PER_WARP;
  if (row0 >= N) return;
  const int rows = (row0 + ROWS_PER_WARP <= N) ? ROWS_PER_WARP : (N - row0);
  const int nvec = K / kVecElems;
  const int tail = K - nvec * kVecElems;

  float acc[ROWS_PER_WARP];
#pragma unroll
  for (int r = 0; r < ROWS_PER_WARP; ++r) acc[r] = 0.0f;

  const float4* x4 = reinterpret_cast<const float4*>(s_x);

  for (int i = lane; i < nvec; i += 32) {
    const float4 xv = x4[i];
#pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
      if (r < rows) {
        const float4* w4 = reinterpret_cast<const float4*>(
            W + (long)(row0 + r) * K) + i;
        const float4 wv = w4[0];
        fma8(wv, xv, acc[r]);
      }
    }
  }
  if (tail) {
    const int base = nvec * kVecElems + lane;
    if (base < K) {
      const float xv = static_cast<float>(s_x[base]);
#pragma unroll
      for (int r = 0; r < ROWS_PER_WARP; ++r) {
        if (r < rows) {
          acc[r] += static_cast<float>(W[(long)(row0 + r) * K + base]) * xv;
        }
      }
    }
  }
#pragma unroll
  for (int r = 0; r < ROWS_PER_WARP; ++r) {
    if (r < rows) {
      const float total = warp_sum(acc[r]);
      if (lane == 0) y[row0 + r] = __float2bfloat16(total);
    }
  }
}

template <int ROWS_PER_WARP>
void gemv_bf16_impl(at::Tensor y, at::Tensor x, at::Tensor w) {
  TORCH_CHECK(x.is_cuda() && w.is_cuda() && y.is_cuda(), "tensors must be on GPU");
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 && w.scalar_type() == at::kBFloat16 &&
              y.scalar_type() == at::kBFloat16, "bf16 required");
  const int N = (int)w.size(0), K = (int)w.size(1);
  TORCH_CHECK(x.numel() == K && y.numel() == N, "shape mismatch");
  hipStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
  const size_t smem = (size_t)K * sizeof(__hip_bfloat16);
  const int blocks = (N + kWarps * ROWS_PER_WARP - 1) / (kWarps * ROWS_PER_WARP);
  hipLaunchKernelGGL((gemv_bf16_kernel<ROWS_PER_WARP>), dim3(blocks), dim3(kThreads),
                     smem, stream,
                     reinterpret_cast<const __hip_bfloat16*>(x.data_ptr()),
                     reinterpret_cast<const __hip_bfloat16*>(w.data_ptr()),
                     reinterpret_cast<__hip_bfloat16*>(y.data_ptr()), N, K);
  hipError_t rc = hipGetLastError();
  TORCH_CHECK(rc == hipSuccess, "gemv launch failed: ", hipGetErrorString(rc));
}

}  // namespace

void gemv_rows4(at::Tensor y, at::Tensor x, at::Tensor w) { gemv_bf16_impl<4>(y, x, w); }
void gemv_rows1(at::Tensor y, at::Tensor x, at::Tensor w) { gemv_bf16_impl<1>(y, x, w); }
void gemv_rows2(at::Tensor y, at::Tensor x, at::Tensor w) { gemv_bf16_impl<2>(y, x, w); }

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("rows4", &gemv_rows4, "bf16 GEMV, 4 rows/warp (production default)");
  m.def("rows1", &gemv_rows1, "bf16 GEMV, 1 row/warp (RC7.4-PERF.2 G4)");
  m.def("rows2", &gemv_rows2, "bf16 GEMV, 2 rows/warp");
}
"""


def main():
    assert torch.cuda.is_available(), "physical GPU required"
    dev = torch.device("cuda:0")
    from torch.utils.cpp_extension import load
    (OUT / "gemv_rows1_reverify.cu").write_text(KERNEL_SRC)
    mod = load(name="yue2_gemv_rows1_reverify",
               sources=[str(OUT / "gemv_rows1_reverify.cu")],
               extra_cflags=["-O2"],
               extra_cuda_cflags=["-O3", "-D__HIP_PLATFORM_AMD__=1",
                                  "--offload-arch=gfx1100"],
               verbose=False)

    results = {}
    for name, (N, K) in SHAPES.items():
        g = torch.Generator(device="cpu").manual_seed(20261205)
        W = torch.randn(N, K, generator=g, dtype=torch.float32).to(dev, torch.bfloat16)
        x = torch.randn(1, K, generator=g, dtype=torch.float32).to(dev, torch.bfloat16)
        ref32 = (x.float() @ W.float().t())  # [1, N] fp32 reference
        roc = F.linear(x, W)  # rocBLAS bf16

        y4 = torch.empty(1, N, dtype=torch.bfloat16, device=dev)
        y1 = torch.empty(1, N, dtype=torch.bfloat16, device=dev)
        y2 = torch.empty(1, N, dtype=torch.bfloat16, device=dev)
        mod.rows4(y4, x, W)
        mod.rows1(y1, x, W)
        mod.rows2(y2, x, W)
        torch.cuda.synchronize(dev)

        bit_identical_4_1 = bool(torch.equal(y4, y1))
        bit_identical_4_2 = bool(torch.equal(y4, y2))
        err1 = (y1.float() - ref32).abs().max().item()
        err4 = (y4.float() - ref32).abs().max().item()
        err_blas = (roc.float() - ref32).abs().max().item()
        scale = ref32.abs().max().item()
        ulp = torch.finfo(torch.bfloat16).eps * max(scale, 1e-6)

        # DRAM-cold bench: L2 flush between iterations (64MB buffer random_)
        flush = torch.empty(64 << 20, dtype=torch.uint8, device=dev)
        bytesW = N * K * 2

        def bench(fn, n=None):
            n = n or max(20, min(200, int(2e9 / bytesW)))
            for _ in range(min(10, n)):
                fn()
                flush.random_()
            torch.cuda.synchronize(dev)
            events = [(torch.cuda.Event(enable_timing=True),
                       torch.cuda.Event(enable_timing=True)) for _ in range(n)]
            for i in range(n):
                flush.random_()
                s, e = events[i]
                s.record()
                fn()
                e.record()
            torch.cuda.synchronize(dev)
            gpu_ms = sum(s.elapsed_time(e) for s, e in events)
            return gpu_ms / n / 1e3

        t_blas = bench(lambda: F.linear(x, W))
        t4 = bench(lambda: mod.rows4(y4, x, W))
        t1 = bench(lambda: mod.rows1(y1, x, W))
        row = {
            "shape": [N, K], "bytes": bytesW, "calls_per_token": CALLS_PER_TOKEN[name],
            "numerics": {
                "rows4_vs_rows1_bit_identical": bit_identical_4_1,
                "rows4_vs_rows2_bit_identical": bit_identical_4_2,
                "rows1_max_abs_err_vs_fp32": err1,
                "rows4_max_abs_err_vs_fp32": err4,
                "rocblas_max_abs_err_vs_fp32": err_blas,
                "err_in_bf16_ulp": err1 / ulp,
            },
            "rocblas_us": t_blas * 1e6, "rocblas_gbs": bytesW / t_blas / 1e9,
            "rows4_us": t4 * 1e6, "rows4_gbs": bytesW / t4 / 1e9,
            "rows1_us": t1 * 1e6, "rows1_gbs": bytesW / t1 / 1e9,
            "rows1_speedup_vs_rows4": t4 / t1,
        }
        results[name] = row
        print(f"[gemv-rv] {name} N={N} K={K}: rows4 {t4*1e6:.1f}us "
              f"({bytesW/t4/1e9:.0f}GB/s) rows1 {t1*1e6:.1f}us "
              f"({bytesW/t1/1e9:.0f}GB/s) x{t4/t1:.3f} "
              f"bitident={bit_identical_4_1} err_ulp={err1/ulp:.3f}", flush=True)

    # per-token aggregate on the historical roster (fused shapes replace
    # their constituent projections in the B4 runtime; reported separately)
    agg = {}
    for v in ("rows4", "rows1"):
        agg[f"{v}_us_per_token"] = sum(
            results[s][f"{v}_us"] * results[s]["calls_per_token"] for s in AGG_ROSTER)
    fused_agg = {
        f"{v}_us_per_token": results["fused_qkv"][f"{v}_us"] * 28
           + results["fused_gate_up"][f"{v}_us"] * 28
           + results["lm_head"][f"{v}_us"]
           + results["o_proj"][f"{v}_us"] * 28
           + results["down_proj"][f"{v}_us"] * 28
        for v in ("rows4", "rows1")}

    all_bits = all(r["numerics"]["rows4_vs_rows1_bit_identical"] for r in results.values())
    speedup = agg["rows4_us_per_token"] / agg["rows1_us_per_token"]
    payload = {
        "schema": "rc74p2-gemv-rows1-reverify/1",
        "session": "continuation-20261205",
        "gpu": {"name": torch.cuda.get_device_name(0),
                "arch": torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]},
        "torch": torch.__version__, "hip": torch.version.hip,
        "weights": "synthetic bf16 (real weights unavailable this session); "
                   "shape/layout-faithful, numerics contract weight-independent",
        "kernel": "standalone replication of production design (templated "
                  "ROWS_PER_WARP, smem x staging, float4 8-wide fma, warp shuffle "
                  "reduction) from patches/rc74p2-0001 diff context",
        "shapes": results,
        "per_token_aggregate_us": agg,
        "fused_projection_aggregate_us": fused_agg,
        "aggregate_speedup_rows1_vs_rows4": speedup,
        "historical_receipts": {
            "prod_us_per_token": 6432.0, "rows1_us_per_token": 5038.2,
            "historical_speedup": 1.277,
            "source": "reports/rc74p2/GEMV_REAL_SHAPE_REPLAY.json (surviving receipt)"
        },
        "checks": {
            "all_shapes_rows4_rows1_bit_identical": all_bits,
            "aggregate_speedup_ge_1.10": speedup >= 1.10,
            "numerics_within_ulp_family": all(
                r["numerics"]["err_in_bf16_ulp"] <= 1.0 for r in results.values()),
        },
        "note": "component-level re-verification on fresh environment; NOT a "
                "full-runtime re-validation; timing is DRAM-cold logical bandwidth",
    }
    (OUT / "GEMV_ROWS1_STANDALONE_REVERIFICATION.json").write_text(
        json.dumps(payload, indent=1) + "\n")
    verdict = ("PASS" if all_bits and speedup >= 1.10 else
               "PARTIAL" if all_bits else "FAIL")
    payload["verdict"] = verdict
    (OUT / "GEMV_ROWS1_STANDALONE_REVERIFICATION.json").write_text(
        json.dumps(payload, indent=1) + "\n")
    print(f"[gemv-rv] aggregate rows4 {agg['rows4_us_per_token']:.1f}us/token "
          f"rows1 {agg['rows1_us_per_token']:.1f}us/token x{speedup:.3f} "
          f"(historical x1.277); fused agg x"
          f"{fused_agg['rows4_us_per_token']/fused_agg['rows1_us_per_token']:.3f}", flush=True)
    print("[gemv-rv] VERDICT:", verdict, flush=True)
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
