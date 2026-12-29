// SPDX-License-Identifier: Apache-2.0
// int8 dp4a GEMV with per-128-block activation scales.
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>

#include "hip_compat.h"

#include <cstdint>

namespace {
constexpr int kThreads = 128;
constexpr int kWarps = kThreads / 32;
constexpr int kRowsPerWarp = 4;
constexpr int kRowsPerBlock = kWarps * kRowsPerWarp;
constexpr int kVec = 16;       // 16 int8 per vector
constexpr int kBlock = 128;    // activation scale block
constexpr int kVecPerBlock = kBlock / kVec;  // 8

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off, 32);
  return v;
}

__global__ __launch_bounds__(kThreads) void gemv_int8_block_kernel(
    const int8_t* __restrict__ x,
    const int8_t* __restrict__ W,
    const float* __restrict__ x_scale,
    const float* __restrict__ w_scale,
    __nv_bfloat16* __restrict__ y, int N, int K) {
  extern __shared__ __align__(16) int8_t s_x[];
  for (int i = threadIdx.x; i < K; i += kThreads) s_x[i] = x[i];
  __syncthreads();

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row0 = (blockIdx.x * kWarps + warp) * kRowsPerWarp;
  if (row0 >= N) return;
  const int rows = (row0 + kRowsPerWarp <= N) ? kRowsPerWarp : (N - row0);
  const int nvec = K / kVec;
  float acc[kRowsPerWarp] = {0.f, 0.f, 0.f, 0.f};

  for (int i = lane; i < nvec; i += 32) {
    const int block = i / kVecPerBlock;
    const int4 xv = reinterpret_cast<const int4*>(s_x)[i];
    const char4* xc = reinterpret_cast<const char4*>(&xv);
    float d[kRowsPerWarp] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
      if (r < rows) {
        const int4 wv = reinterpret_cast<const int4*>(W + (long)(row0 + r) * K)[i];
        const char4* wc = reinterpret_cast<const char4*>(&wv);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          d[r] = gpu::dp4a(wc[j], xc[j], (int)d[r]);
        }
        acc[r] += d[r] * x_scale[block];
      }
    }
  }
#pragma unroll
  for (int r = 0; r < kRowsPerWarp; ++r) {
    if (r < rows) {
      const float total = warp_sum(acc[r]) * w_scale[row0 + r];
      if (lane == 0) y[row0 + r] = static_cast<__nv_bfloat16>(total);
    }
  }
}

void gemv_int8_block(at::Tensor y, at::Tensor x, at::Tensor w,
                     at::Tensor x_scale, at::Tensor w_scale) {
  TORCH_CHECK(x.is_cuda() && w.is_cuda() && y.is_cuda() && x_scale.is_cuda() && w_scale.is_cuda());
  TORCH_CHECK(x.scalar_type() == at::kChar && w.scalar_type() == at::kChar);
  TORCH_CHECK(x_scale.scalar_type() == at::kFloat && w_scale.scalar_type() == at::kFloat);
  TORCH_CHECK(y.scalar_type() == at::kBFloat16);
  TORCH_CHECK(x.is_contiguous() && w.is_contiguous() && y.is_contiguous());
  const int N = w.size(0), K = w.size(1);
  TORCH_CHECK(K % kBlock == 0 && x.size(0) == 1 && x.size(1) == K);
  TORCH_CHECK(x_scale.numel() >= K / kBlock && y.numel() >= N);
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
  const size_t smem = static_cast<size_t>(K);
  const int blocks = (N + kRowsPerBlock - 1) / kRowsPerBlock;
  gemv_int8_block_kernel<<<blocks, kThreads, smem, stream>>>(
      reinterpret_cast<const int8_t*>(x.data_ptr()),
      reinterpret_cast<const int8_t*>(w.data_ptr()),
      reinterpret_cast<const float*>(x_scale.data_ptr()),
      reinterpret_cast<const float*>(w_scale.data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(y.data_ptr()), N, K);
  const auto rc = cudaGetLastError();
  TORCH_CHECK(rc == cudaSuccess, "gemv_int8_block launch failed: ", cudaGetErrorString(rc));
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffff, v, off, 32));
  return v;
}

// Fused normalized-Hadamard-128 rotation + per-128-block int8 activation
// quantization.  One 128-thread CTA handles one 128-element channel block.
// The butterfly reproduces the exact real-valued Sylvester transform; the
// kernel multiplies by the bf16-rounded 1/sqrt(128) coefficient used by the
// Python reference and rounds the rotated values to bf16 before absmax/quant,
// matching the exported checkpoint's arithmetic contract.
__global__ __launch_bounds__(kThreads) void quantize_act_h128_kernel(
    const __nv_bfloat16* __restrict__ x,
    int8_t* __restrict__ q,
    float* __restrict__ scale_out,
    int K, float hcoeff) {
  // B1 (F04): accumulate the exact Hadamard transform in double; the fp32
  // butterfly can round differently from the exact transform at a bf16
  // boundary (7 of 6,164,480 elements on the standard capture).
  __shared__ double buf[2][kBlock];
  __shared__ float warp_maxes[kWarps];
  const int b = blockIdx.x;
  const int t = threadIdx.x;
  const int base = b * kBlock;
  buf[0][t] = static_cast<double>(x[base + t]);
  int cur = 0;
  for (int stride = 1; stride < kBlock; stride <<= 1) {
    __syncthreads();
    const double self = buf[cur][t];
    const double partner = buf[cur][t ^ stride];
    const int nxt = cur ^ 1;
    buf[nxt][t] = (t & stride) ? (partner - self) : (self + partner);
    cur = nxt;
  }
  __syncthreads();
  const float rotated_bf16 = static_cast<float>(
      static_cast<__nv_bfloat16>(static_cast<float>(
          buf[cur][t] * static_cast<double>(hcoeff))));
  float av = fabsf(rotated_bf16);
  av = warp_max(av);
  const int warp = t >> 5;
  const int lane = t & 31;
  if (lane == 0) warp_maxes[warp] = av;
  __syncthreads();
  float amax = warp_maxes[0];
#pragma unroll
  for (int w = 1; w < kWarps; ++w) amax = fmaxf(amax, warp_maxes[w]);
  const float scale = fmaxf(amax, 1e-8f) / 127.0f;
  if (t == 0) scale_out[b] = scale;
  float qf = rotated_bf16 / scale;
  int qi = __float2int_rn(qf);
  qi = qi < -127 ? -127 : (qi > 127 ? 127 : qi);
  q[base + t] = static_cast<int8_t>(qi);
}

void quantize_act_h128(at::Tensor x, at::Tensor q, at::Tensor scale, double hcoeff) {
  TORCH_CHECK(x.is_cuda() && q.is_cuda() && scale.is_cuda());
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 && q.scalar_type() == at::kChar &&
              scale.scalar_type() == at::kFloat);
  TORCH_CHECK(x.is_contiguous() && q.is_contiguous() && scale.is_contiguous());
  TORCH_CHECK(x.dim() == 2 && x.size(0) == 1);
  const int K = x.size(1);
  TORCH_CHECK(K % kBlock == 0 && q.numel() == K && scale.numel() == K / kBlock);
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
  quantize_act_h128_kernel<<<K / kBlock, kBlock, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
      reinterpret_cast<int8_t*>(q.data_ptr()),
      reinterpret_cast<float*>(scale.data_ptr()),
      K, static_cast<float>(hcoeff));
  const auto rc = cudaGetLastError();
  TORCH_CHECK(rc == cudaSuccess, "quantize_act_h128 launch failed: ", cudaGetErrorString(rc));
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("linear", &gemv_int8_block, "int8 dp4a block-scale GEMV");
  m.def("quantize_act_h128", &quantize_act_h128,
        "fused H128 rotation + block int8 activation quantization");
}
