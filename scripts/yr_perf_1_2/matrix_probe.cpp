/* SPDX-License-Identifier: MIT */
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using Clock = std::chrono::steady_clock;

#define HIP(call) check((call), #call)
void check(hipError_t result, const char * call) {
    if (result != hipSuccess) {
        std::fprintf(stderr, "%s: %s\n", call, hipGetErrorString(result));
        std::exit(1);
    }
}

struct Shape { int m, n, k; };
struct Precision {
    const char * name;
    hipDataType inputs;
    hipDataType output;
    hipblasComputeType_t compute;
    int width;
};

template<class Storage>
void fill(void * destination, size_t count, Storage pattern) {
    std::vector<Storage> values(count, pattern);
    HIP(hipMemcpy(destination, values.data(), values.size() * sizeof(Storage), hipMemcpyHostToDevice));
}

template<class Value>
size_t validated(const Value * device, size_t count, int expected) {
    std::vector<Value> values(count);
    HIP(hipMemcpy(values.data(), device, values.size() * sizeof(Value), hipMemcpyDeviceToHost));
    size_t match = 0;
    for (const auto value : values) {
        match += value == static_cast<Value>(expected);
    }
    return match;
}

int benchmark(hipblasHandle_t handle, hipStream_t stream, hipEvent_t begin, hipEvent_t end,
              Precision precision, Shape shape) {
    const auto [m, n, k] = shape;
    const size_t weights = size_t(m) * k;
    const size_t inputs = size_t(n) * k;
    const size_t outputs = size_t(m) * n;
    void * a = nullptr, * b = nullptr, * c = nullptr;
    HIP(hipMalloc(&a, weights * precision.width));
    HIP(hipMalloc(&b, inputs * precision.width));
    HIP(hipMalloc(&c, outputs * sizeof(float)));

    if (precision.inputs == HIP_R_32F) {
        fill(a, weights, 1.0f);
        fill(b, inputs, 0.5f);
    } else if (precision.inputs == HIP_R_16F) {
        fill<unsigned short>(a, weights, 0x3c00);
        fill<unsigned short>(b, inputs, 0x3800);
    } else if (precision.inputs == HIP_R_16BF) {
        fill<unsigned short>(a, weights, 0x3f80);
        fill<unsigned short>(b, inputs, 0x3f00);
    } else {
        fill<signed char>(a, weights, -1);
        fill<signed char>(b, inputs, 2);
    }

    const float alpha_f = 1, beta_f = 0;
    const int alpha_i = 1, beta_i = 0;
    const bool integer = precision.compute == HIPBLAS_COMPUTE_32I;
    const void * alpha = integer ? static_cast<const void *>(&alpha_i) : &alpha_f;
    const void * beta = integer ? static_cast<const void *>(&beta_i) : &beta_f;
    int outcome = 0;
    for (int i = -5; i < 20; ++i) {
        HIP(hipMemsetAsync(c, 0, outputs * sizeof(float), stream));
        HIP(hipStreamSynchronize(stream));
        const auto start = Clock::now();
        HIP(hipEventRecord(begin, stream));
        const auto status = hipblasGemmEx(handle, HIPBLAS_OP_T, HIPBLAS_OP_N, m, n, k, alpha,
            a, precision.inputs, k, b, precision.inputs, k, beta, c, precision.output, m,
            precision.compute, HIPBLAS_GEMM_DEFAULT);
        if (status != HIPBLAS_STATUS_SUCCESS) {
            std::printf("%s,%d,%d,%d,%d,%d,0,0,0,%zu\n",
                precision.name, m, n, k, i, int(status), outputs);
            std::fflush(stdout);
            break;
        }
        HIP(hipEventRecord(end, stream));
        HIP(hipStreamSynchronize(stream));
        const double wall_ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        float gpu_ms = 0;
        HIP(hipEventElapsedTime(&gpu_ms, begin, end));
        const size_t verified = integer ? validated(static_cast<int *>(c), outputs, -2 * k) :
            validated(static_cast<float *>(c), outputs, k / 2);
        if (i >= 0 || verified != outputs) {
            std::printf("%s,%d,%d,%d,%d,%d,%.6f,%.6f,%zu,%zu\n",
                precision.name, m, n, k, i, int(status), gpu_ms, wall_ms, verified, outputs);
            std::fflush(stdout);
        }
        if (verified != outputs) {
            outcome = 2;
            break;
        }
    }

    HIP(hipFree(c));
    HIP(hipFree(b));
    HIP(hipFree(a));
    return outcome;
}

int main() {
    HIP(hipSetDevice(0));
    hipDeviceProp_t device{};
    HIP(hipGetDeviceProperties(&device, 0));
    if (std::strncmp(device.gcnArchName, "gfx1151", 7) || device.warpSize != 32 ||
        !std::strstr(device.name, "8060S") || !device.integrated) {
        std::fprintf(stderr, "Expected Radeon 8060S (gfx1151, Wave32)\n");
        return 1;
    }
    std::fprintf(stderr, "device=%s arch=%s wave=%d\n", device.name, device.gcnArchName, device.warpSize);
    hipblasHandle_t handle{};
    hipStream_t stream{};
    hipEvent_t begin{}, end{};
    HIP(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    HIP(hipEventCreate(&begin));
    HIP(hipEventCreate(&end));
    if (hipblasCreate(&handle) != HIPBLAS_STATUS_SUCCESS ||
        hipblasSetStream(handle, stream) != HIPBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "Could not bind hipBLAS to the timing stream\n");
        return 1;
    }
    std::puts("precision,m,n,k,sample,hipblas_status,event_ms,wall_ms,verified,expected");
    int outcome = 0;
    const Precision precisions[] = {
        {"fp32_fp32", HIP_R_32F, HIP_R_32F, HIPBLAS_COMPUTE_32F, 4},
        {"fp16_fp32", HIP_R_16F, HIP_R_32F, HIPBLAS_COMPUTE_32F, 2},
        {"bf16_fp32", HIP_R_16BF, HIP_R_32F, HIPBLAS_COMPUTE_32F, 2},
        {"int8_int32", HIP_R_8I, HIP_R_32I, HIPBLAS_COMPUTE_32I, 1},
    };
    for (const auto precision : precisions) {
        for (const Shape shape : {Shape{2048, 2048, 2048}, Shape{4096, 4096, 4096}}) {
            outcome |= benchmark(handle, stream, begin, end, precision, shape);
        }
    }
    hipblasDestroy(handle);
    HIP(hipEventDestroy(end));
    HIP(hipEventDestroy(begin));
    HIP(hipStreamDestroy(stream));
    return outcome;
}
