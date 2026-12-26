// Controlled INT8 WMMA vs DOT4 probe for YuE2 real K/N shapes (M=1 GEMV
// and M>1 throughput), plus signed boundary verification. Standalone
// experiment only; never mixed into formal arm B artifacts.
// torch's HIP extension flags suppress half conversion constructors, but
// rocwmma's vector registration requires them. Resolve before any includes.
#ifdef __HIP_NO_HALF_CONVERSIONS__
#undef __HIP_NO_HALF_CONVERSIONS__
#endif
#ifdef __HIP_NO_HALF_OPERATORS__
#undef __HIP_NO_HALF_OPERATORS__
#endif
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>
#include <rocwmma/rocwmma.hpp>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cstdint>

namespace {

__device__ __forceinline__ int32_t dp4a_local(char4 a, char4 b, int32_t c) {
  return amd_mixed_dot(a, b, c, false);
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v += __shfl_down(v, off, 32);
  return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_down(v, off, 32));
  return v;
}

// Exact copy of the deployed DOT4 kernel contract (kThreads=128, kRowsPerWarp=4).
__global__ __launch_bounds__(128) void probe_dot4_gemv_kernel(
    const int8_t* __restrict__ x, const int8_t* __restrict__ W,
    const float* __restrict__ x_scale, const float* __restrict__ w_scale,
    __hip_bfloat16* __restrict__ y, int N, int K) {
  constexpr int kThreads = 128, kWarps = 4, kRowsPerWarp = 4, kRowsPerBlock = 16;
  constexpr int kVec = 16, kBlock = 128, kVecPerBlock = 8;
  extern __shared__ __align__(16) int8_t s_x[];
  for (int i = threadIdx.x; i < K; i += kThreads) s_x[i] = x[i];
  __syncthreads();
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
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
        for (int j = 0; j < 4; ++j) d[r] = dp4a_local(wc[j], xc[j], (int)d[r]);
        acc[r] += d[r] * x_scale[block];
      }
    }
  }
#pragma unroll
  for (int r = 0; r < kRowsPerWarp; ++r) {
    if (r < rows) {
      const float total = warp_sum(acc[r]) * w_scale[row0 + r];
      if (lane == 0) y[row0 + r] = static_cast<__hip_bfloat16>(total);
    }
  }
}

// Fused H128 activation quantization (same arithmetic as deployed kernel).
__global__ __launch_bounds__(128) void probe_quant_kernel(
    const __hip_bfloat16* __restrict__ x, int8_t* __restrict__ q,
    float* __restrict__ scale_out, int K, float hcoeff) {
  constexpr int kBlock = 128, kWarps = 4;
  __shared__ float buf[2][kBlock];
  __shared__ float warp_maxes[kWarps];
  const int b = blockIdx.x, t = threadIdx.x, base = b * kBlock;
  buf[0][t] = static_cast<float>(x[base + t]);
  int cur = 0;
  for (int stride = 1; stride < kBlock; stride <<= 1) {
    __syncthreads();
    const float self = buf[cur][t], partner = buf[cur][t ^ stride];
    const int nxt = cur ^ 1;
    buf[nxt][t] = (t & stride) ? (partner - self) : (self + partner);
    cur = nxt;
  }
  __syncthreads();
  const float rb = static_cast<float>(static_cast<__hip_bfloat16>(buf[cur][t] * hcoeff));
  float av = warp_max(fabsf(rb));
  const int warp = t >> 5, lane = t & 31;
  if (lane == 0) warp_maxes[warp] = av;
  __syncthreads();
  float amax = warp_maxes[0];
#pragma unroll
  for (int w = 1; w < kWarps; ++w) amax = fmaxf(amax, warp_maxes[w]);
  const float scale = fmaxf(amax, 1e-8f) / 127.0f;
  if (t == 0) scale_out[b] = scale;
  float qf = rb / scale;
  int qi = __float2int_rn(qf);
  qi = qi < -127 ? -127 : (qi > 127 ? 127 : qi);
  q[base + t] = static_cast<int8_t>(qi);
}

// M=1 padded WMMA GEMV: one wavefront computes one 16x16 output tile.
// Rows 1..15 of A are zero padding; only row 0 is kept. B is W[n0:n0+16,:]^T
// loaded directly as a col_major Kx16 tile (zero repacking copy).
__global__ __launch_bounds__(32) void probe_wmma_gemv_kernel(
    const int8_t* __restrict__ x_padded, const int8_t* __restrict__ W,
    const float* __restrict__ x_scale, const float* __restrict__ w_scale,
    __hip_bfloat16* __restrict__ y, int N, int K) {
  using namespace rocwmma;
  const int lane = threadIdx.x;
  const int n0 = blockIdx.x * 16;
  if (n0 >= N) return;
  __shared__ __align__(16) int8_t a_tile[16 * 16];
  __shared__ __align__(16) int32_t c_tile[16 * 16];
  __shared__ float out[16];
  if (lane < 16) out[lane] = 0.f;
  __syncthreads();
  fragment<matrix_a, 16, 16, 16, int8_t, row_major> a;
  fragment<matrix_b, 16, 16, 16, int8_t, col_major> b;
  fragment<accumulator, 16, 16, 16, int32_t> acc;
  const int kblocks = K / 128;
  for (int kb = 0; kb < kblocks; ++kb) {
    fill_fragment(acc, 0);
    const int k0 = kb * 128;
    for (int kc = 0; kc < 128; kc += 16) {
      // Stage the real 1x16 row plus 15 zero rows into shared A tile.
      for (int idx = lane; idx < 256; idx += 32) {
        const int rr = idx >> 4, cc = idx & 15;
        a_tile[idx] = (rr == 0) ? x_padded[k0 + kc + cc] : 0;
      }
      __syncthreads();
      load_matrix_sync(a, a_tile, 16);
      load_matrix_sync(b, W + (long)n0 * K + (k0 + kc), K);
      mma_sync(acc, a, b, acc);
      __syncthreads();
    }
    store_matrix_sync(c_tile, acc, 16, mem_row_major);
    __syncthreads();
    if (lane < 16 && n0 + lane < N) {
      out[lane] += static_cast<float>(c_tile[lane]) * x_scale[kb];
    }
    __syncthreads();
  }
  if (lane < 16 && n0 + lane < N) {
    y[n0 + lane] = static_cast<__hip_bfloat16>(out[lane] * w_scale[n0 + lane]);
  }
}

// General int8 x int8 -> int32 WMMA matmul for hardware correctness tests
// and M>1 throughput (M, N multiples of 16, K multiple of 16).
__global__ __launch_bounds__(32) void probe_wmma_matmul_kernel(
    const int8_t* __restrict__ A, const int8_t* __restrict__ B,
    int32_t* __restrict__ C, int M, int N, int K) {
  using namespace rocwmma;
  const int m0 = blockIdx.y * 16, n0 = blockIdx.x * 16;
  if (m0 >= M || n0 >= N) return;
  fragment<matrix_a, 16, 16, 16, int8_t, row_major> a;
  fragment<matrix_b, 16, 16, 16, int8_t, col_major> b;
  fragment<accumulator, 16, 16, 16, int32_t> acc;
  fill_fragment(acc, 0);
  for (int k0 = 0; k0 < K; k0 += 16) {
    load_matrix_sync(a, A + (long)m0 * K + k0, K);
    // B is provided as B^T? Contract: B pointer is KxN row-major via col_major
    // interpretation works when callers pass Bt (N x K row-major).
    load_matrix_sync(b, B + (long)n0 * K + k0, K);
    mma_sync(acc, a, b, acc);
  }
  store_matrix_sync(C + (long)m0 * N + n0, acc, N, mem_row_major);
}

void launch_quant(const at::Tensor& x, at::Tensor& q, at::Tensor& scale) {
  const int K = x.size(1);
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
  probe_quant_kernel<<<K / 128, 128, 0, stream>>>(
      reinterpret_cast<const __hip_bfloat16*>(x.data_ptr()),
      reinterpret_cast<int8_t*>(q.data_ptr()),
      reinterpret_cast<float*>(scale.data_ptr()), K, 1.0f / sqrtf(128.0f));
  TORCH_CHECK(hipGetLastError() == hipSuccess);
}

void dot4_linear(at::Tensor x, at::Tensor W, at::Tensor x_scale, at::Tensor w_scale,
                 at::Tensor y) {
  const int N = W.size(0), K = W.size(1);
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
  const int blocks = (N + 15) / 16;
  probe_dot4_gemv_kernel<<<blocks, 128, (size_t)K, stream>>>(
      reinterpret_cast<const int8_t*>(x.data_ptr()),
      reinterpret_cast<const int8_t*>(W.data_ptr()),
      reinterpret_cast<const float*>(x_scale.data_ptr()),
      reinterpret_cast<const float*>(w_scale.data_ptr()),
      reinterpret_cast<__hip_bfloat16*>(y.data_ptr()), N, K);
  TORCH_CHECK(hipGetLastError() == hipSuccess);
}

void dot4_gemv_prepacked(at::Tensor x, at::Tensor W, at::Tensor x_scale,
                         at::Tensor w_scale, at::Tensor y) {
  const int N = W.size(0), K = W.size(1);
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
  const int blocks = (N + 15) / 16;
  probe_dot4_gemv_kernel<<<blocks, 128, (size_t)K, stream>>>(
      reinterpret_cast<const int8_t*>(x.data_ptr()),
      reinterpret_cast<const int8_t*>(W.data_ptr()),
      reinterpret_cast<const float*>(x_scale.data_ptr()),
      reinterpret_cast<const float*>(w_scale.data_ptr()),
      reinterpret_cast<__hip_bfloat16*>(y.data_ptr()), N, K);
  TORCH_CHECK(hipGetLastError() == hipSuccess);
}

void wmma_gemv_prepacked(at::Tensor x, at::Tensor W, at::Tensor x_scale,
                         at::Tensor w_scale, at::Tensor y) {
  const int N = W.size(0), K = W.size(1);
  TORCH_CHECK(N % 16 == 0 && K % 128 == 0);
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
  probe_wmma_gemv_kernel<<<N / 16, 32, 0, stream>>>(
      reinterpret_cast<const int8_t*>(x.data_ptr()),
      reinterpret_cast<const int8_t*>(W.data_ptr()),
      reinterpret_cast<const float*>(x_scale.data_ptr()),
      reinterpret_cast<const float*>(w_scale.data_ptr()),
      reinterpret_cast<__hip_bfloat16*>(y.data_ptr()), N, K);
  TORCH_CHECK(hipGetLastError() == hipSuccess);
}

std::vector<at::Tensor> dot4_linear_fused(at::Tensor x, at::Tensor W,
                                          at::Tensor w_scale) {
  const int N = W.size(0), K = W.size(1);
  auto opts_c = torch::TensorOptions().dtype(torch::kInt8).device(x.device());
  auto opts_f = torch::TensorOptions().dtype(torch::kFloat32).device(x.device());
  auto opts_b = torch::TensorOptions().dtype(torch::kBFloat16).device(x.device());
  auto q = torch::empty({1, K}, opts_c);
  auto xs = torch::empty({K / 128}, opts_f);
  auto y = torch::empty({N}, opts_b);
  launch_quant(x, q, xs);
  dot4_gemv_prepacked(q, W, xs, w_scale, y);
  return {y, q, xs};
}

std::vector<at::Tensor> wmma_linear_fused(at::Tensor x, at::Tensor W,
                                          at::Tensor w_scale) {
  const int N = W.size(0), K = W.size(1);
  auto opts_c = torch::TensorOptions().dtype(torch::kInt8).device(x.device());
  auto opts_f = torch::TensorOptions().dtype(torch::kFloat32).device(x.device());
  auto opts_b = torch::TensorOptions().dtype(torch::kBFloat16).device(x.device());
  auto q = torch::empty({16, K}, opts_c);
  auto xs = torch::empty({K / 128}, opts_f);
  auto y = torch::empty({N}, opts_b);
  launch_quant(x, q, xs);  // writes only row 0; rows 1..15 are masked in kernel
  wmma_gemv_prepacked(q, W, xs, w_scale, y);
  return {y, q, xs};
}

at::Tensor wmma_matmul_ref(at::Tensor A, at::Tensor Bt) {
  const int M = A.size(0), K = A.size(1), N = Bt.size(0);
  TORCH_CHECK(Bt.size(1) == K && M % 16 == 0 && N % 16 == 0 && K % 16 == 0);
  auto opts = torch::TensorOptions().dtype(torch::kInt32).device(A.device());
  auto C = torch::empty({M, N}, opts);
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
  dim3 grid(N / 16, M / 16);
  probe_wmma_matmul_kernel<<<grid, 32, 0, stream>>>(
      reinterpret_cast<const int8_t*>(A.data_ptr()),
      reinterpret_cast<const int8_t*>(Bt.data_ptr()),
      reinterpret_cast<int32_t*>(C.data_ptr()), M, N, K);
  TORCH_CHECK(hipGetLastError() == hipSuccess);
  return C;
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("quantize", &launch_quant);
  m.def("dot4_linear", &dot4_linear);
  m.def("dot4_gemv_prepacked", &dot4_gemv_prepacked);
  m.def("wmma_gemv_prepacked", &wmma_gemv_prepacked);
  m.def("dot4_linear_fused", &dot4_linear_fused);
  m.def("wmma_linear_fused", &wmma_linear_fused);
  m.def("wmma_matmul_ref", &wmma_matmul_ref);
}
