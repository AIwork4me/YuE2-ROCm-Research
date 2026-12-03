// Standalone harness for the author kernel pinned in WP00_SOURCE_PROVENANCE.json.
// Build with the author source directory on the include path after applying
// the AOT wrapper patch. The kernel implementation remains upstream's.
#define YR_PERF_AOT 1
#include "gemv_amdgpu.cu"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static void check(hipError_t status, const char * operation) {
    if (status != hipSuccess) {
        std::fprintf(stderr, "%s: %s (%d)\n", operation, hipGetErrorName(status), int(status));
        std::exit(1);
    }
}

#define HIP_CHECK(call) check(call, #call)

static float next_value(uint32_t & state) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return float(int(state % 33) - 16) / 32.0f;
}

static void probe_shape(int n, int k, hipEvent_t start, hipEvent_t stop) {
    using Bf16 = __hip_bfloat16;
    const size_t weight_count = size_t(n) * k;
    const size_t weight_bytes = weight_count * sizeof(Bf16);
    const size_t input_bytes = size_t(k) * sizeof(Bf16);
    const size_t output_bytes = size_t(n) * sizeof(Bf16);
    std::vector<Bf16> weight(weight_count), input(k), output(n);
    uint32_t state = 61483;
    for (auto & value : input) value = Bf16(next_value(state));
    for (auto & value : weight) value = Bf16(next_value(state));
    Bf16 * device_weight, * device_input, * device_output;
    HIP_CHECK(hipMalloc(&device_weight, weight_bytes));
    HIP_CHECK(hipMalloc(&device_input, input_bytes));
    HIP_CHECK(hipMalloc(&device_output, output_bytes));
    HIP_CHECK(hipMemcpy(device_weight, weight.data(), weight_bytes, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(device_input, input.data(), input_bytes, hipMemcpyHostToDevice));

    auto launch = [&] {
        const int blocks = (n + kRowsPerBlock - 1) / kRowsPerBlock;
        gemv_bf16_kernel<<<blocks, kThreads, input_bytes>>>(device_input, device_weight, device_output, n, k);
        HIP_CHECK(hipGetLastError());
    };
    for (int i = 0; i < 20; ++i) launch();
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipMemcpy(output.data(), device_output, output_bytes, hipMemcpyDeviceToHost));

    double max_absolute = 0;
    double sum_squared = 0;
    size_t rounded_mismatches = 0;
    for (int row = 0; row < n; ++row) {
        double exact = 0;
        for (int col = 0; col < k; ++col) {
            exact += double(float(weight[size_t(row) * k + col])) * double(float(input[col]));
        }
        const float actual = float(output[row]);
        if (actual != float(Bf16(float(exact)))) ++rounded_mismatches;
        const double absolute = std::abs(double(actual) - exact);
        max_absolute = std::max(max_absolute, absolute);
        sum_squared += absolute * absolute;
    }
    if (rounded_mismatches) {
        std::fprintf(stderr, "%dx%d: %zu rows mismatched BF16-rounded FP64 reference\n", n, k, rounded_mismatches);
        std::exit(3);
    }

    const int launches_per_sample = n >= 100000 ? 1 : 32;
    for (int i = 0; i < 100; ++i) {
        const auto host_start = std::chrono::steady_clock::now();
        HIP_CHECK(hipEventRecord(start));
        for (int repeat = 0; repeat < launches_per_sample; ++repeat) launch();
        HIP_CHECK(hipEventRecord(stop));
        HIP_CHECK(hipEventSynchronize(stop));
        const std::chrono::duration<double, std::milli> host_batch = std::chrono::steady_clock::now() - host_start;
        float device_batch;
        HIP_CHECK(hipEventElapsedTime(&device_batch, start, stop));
        std::printf("sample,%d,%d,%d,%d,%.9f,%.9f\n", n, k, i, launches_per_sample,
                    double(device_batch), host_batch.count());
    }
    std::printf("correctness,%d,%d,%zu,%.9f,%.9f,%zu\n", n, k, rounded_mismatches,
                max_absolute, std::sqrt(sum_squared / n), weight_bytes + input_bytes + output_bytes);
    HIP_CHECK(hipFree(device_output));
    HIP_CHECK(hipFree(device_input));
    HIP_CHECK(hipFree(device_weight));
}

int main() {
    if (std::getenv("HSA_OVERRIDE_GFX_VERSION")) return 2;
    hipDeviceProp_t device{};
    HIP_CHECK(hipGetDeviceProperties(&device, 0));
    if (std::strcspn(device.gcnArchName, ":") != 7 ||
        std::strncmp(device.gcnArchName, "gfx1151", 7) != 0 || device.warpSize != 32) return 2;
    HIP_CHECK(hipSetDevice(0));
    hipEvent_t start, stop;
    HIP_CHECK(hipEventCreate(&start));
    HIP_CHECK(hipEventCreate(&stop));
    probe_shape(17, 8, start, stop);
    probe_shape(1024, 2048, start, stop);
    probe_shape(2048, 2048, start, stop);
    probe_shape(6144, 2048, start, stop);
    probe_shape(2048, 6144, start, stop);
    probe_shape(184704, 2048, start, stop);
    HIP_CHECK(hipEventDestroy(stop));
    HIP_CHECK(hipEventDestroy(start));
}
