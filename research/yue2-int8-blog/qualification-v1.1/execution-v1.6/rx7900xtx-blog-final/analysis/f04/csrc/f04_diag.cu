// SPDX-License-Identifier: Apache-2.0
// F04 diagnostic copy of block_int8_gemv.cu quantize_act_h128_kernel.
// Adds debug outputs (pre-bf16 fp32 rotated, post-bf16 rotated, block amax)
// without changing production source.  PRODUCTION SOURCE NOT EDITED HERE.
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>

#include "hip_compat.h"

#include <cstdint>

namespace {
constexpr int kThreads = 128;
constexpr int kBlock = 128;

__device__ __forceinline__ float warp_max_dbg(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffff, v, off, 32));
  return v;
}

// Same butterfly + quant as production quantize_act_h128_kernel, plus debug
// outputs.  Written independently from the production owner's source view.
__global__ __launch_bounds__(kThreads) void quantize_act_h128_dbg_kernel(
    const __nv_bfloat16* __restrict__ x,
    int8_t* __restrict__ q,
    float* __restrict__ scale_out,
    float* __restrict__ rot_f32_out,
    float* __restrict__ rot_bf16_out,
    float* __restrict__ amax_out,
    int K, float hcoeff) {
  __shared__ float buf[2][kBlock];
  __shared__ float warp_maxes[4];
  const int b = blockIdx.x;
  const int t = threadIdx.x;
  const int base = b * kBlock;
  buf[0][t] = static_cast<float>(x[base + t]);
  int cur = 0;
  for (int stride = 1; stride < kBlock; stride <<= 1) {
    __syncthreads();
    const float self = buf[cur][t];
    const float partner = buf[cur][t ^ stride];
    const int nxt = cur ^ 1;
    buf[nxt][t] = (t & stride) ? (partner - self) : (self + partner);
    cur = nxt;
  }
  __syncthreads();
  const float pre = buf[cur][t] * hcoeff;
  const __nv_bfloat16 rb = static_cast<__nv_bfloat16>(pre);
  const float rotated_bf16 = static_cast<float>(rb);
  float av = fabsf(rotated_bf16);
  av = warp_max_dbg(av);
  const int warp = t >> 5;
  const int lane = t & 31;
  if (lane == 0) warp_maxes[warp] = av;
  __syncthreads();
  float amax = warp_maxes[0];
#pragma unroll
  for (int w = 1; w < 4; ++w) amax = fmaxf(amax, warp_maxes[w]);
  const float scale = fmaxf(amax, 1e-8f) / 127.0f;
  if (t == 0) { scale_out[b] = scale; amax_out[b] = amax; }
  float qf = rotated_bf16 / scale;
  int qi = __float2int_rn(qf);
  qi = qi < -127 ? -127 : (qi > 127 ? 127 : qi);
  q[base + t] = static_cast<int8_t>(qi);
  rot_f32_out[base + t] = pre;
  rot_bf16_out[base + t] = rotated_bf16;
}

void quantize_act_h128_dbg(at::Tensor x, at::Tensor q, at::Tensor scale,
                           at::Tensor rot_f32, at::Tensor rot_bf16,
                           at::Tensor amax, double hcoeff) {
  TORCH_CHECK(x.is_cuda() && q.is_cuda() && scale.is_cuda());
  TORCH_CHECK(rot_f32.is_cuda() && rot_bf16.is_cuda() && amax.is_cuda());
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 && q.scalar_type() == at::kChar &&
              scale.scalar_type() == at::kFloat);
  TORCH_CHECK(rot_f32.scalar_type() == at::kFloat && rot_bf16.scalar_type() == at::kFloat &&
              amax.scalar_type() == at::kFloat);
  TORCH_CHECK(x.is_contiguous() && q.is_contiguous() && scale.is_contiguous());
  TORCH_CHECK(x.dim() == 2 && x.size(0) == 1);
  const int K = x.size(1);
  TORCH_CHECK(K % kBlock == 0 && q.numel() == K && scale.numel() == K / kBlock);
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
  quantize_act_h128_dbg_kernel<<<K / kBlock, kBlock, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
      reinterpret_cast<int8_t*>(q.data_ptr()),
      reinterpret_cast<float*>(scale.data_ptr()),
      reinterpret_cast<float*>(rot_f32.data_ptr()),
      reinterpret_cast<float*>(rot_bf16.data_ptr()),
      reinterpret_cast<float*>(amax.data_ptr()),
      K, static_cast<float>(hcoeff));
  const auto rc = cudaGetLastError();
  TORCH_CHECK(rc == cudaSuccess, "quantize_act_h128_dbg launch failed: ", cudaGetErrorString(rc));
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("quantize_act_h128_dbg", &quantize_act_h128_dbg,
        "F04 debug: fused H128 quant + pre/post-bf16 rotated + amax");
}
