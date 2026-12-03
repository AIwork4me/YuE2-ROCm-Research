#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static void check(hipError_t status, const char *operation) {
    if (status != hipSuccess) {
        std::fprintf(stderr, "%s: %s\n", operation, hipGetErrorString(status));
        std::exit(1);
    }
}

__global__ void vector_add(const float *x, float *y, int count) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < count) y[index] = x[index] * 2.0f + 1.0f;
}

int main() {
    int count = 0;
    check(hipGetDeviceCount(&count), "hipGetDeviceCount");
    int selected = -1;
    for (int device = 0; device < count; ++device) {
        hipDeviceProp_t properties{};
        check(hipGetDeviceProperties(&properties, device), "hipGetDeviceProperties");
        std::printf("device=%d name=%s arch=%s integrated=%d wave=%d\n", device, properties.name,
                    properties.gcnArchName, properties.integrated, properties.warpSize);
        if (std::strncmp(properties.gcnArchName, "gfx1151", 7) == 0 &&
            (properties.gcnArchName[7] == ':' || properties.gcnArchName[7] == 0)) {
            selected = device;
        }
    }
    if (selected < 0) return 2;
    check(hipSetDevice(selected), "hipSetDevice");
    int runtime = 0;
    std::size_t available = 0, total = 0;
    check(hipRuntimeGetVersion(&runtime), "hipRuntimeGetVersion");
    check(hipMemGetInfo(&available, &total), "hipMemGetInfo");
    std::printf("selected=%d runtime=%d free_bytes=%zu total_bytes=%zu\n", selected, runtime, available, total);

    constexpr int size = 4099;
    std::vector<float> input(size), output(size);
    for (int i = 0; i < size; ++i) input[i] = float(i % 17 - 8) / 8.0f;
    float *x = nullptr, *y = nullptr;
    const auto bytes = input.size() * sizeof(float);
    check(hipMalloc(&x, bytes), "hipMalloc x");
    check(hipMalloc(&y, bytes), "hipMalloc y");
    check(hipMemcpy(x, input.data(), bytes, hipMemcpyHostToDevice), "upload");
    hipLaunchKernelGGL(vector_add, dim3((size + 127) / 128), dim3(128), 0, 0, x, y, size);
    check(hipGetLastError(), "vector_add launch");
    check(hipDeviceSynchronize(), "vector_add synchronize");
    check(hipMemcpy(output.data(), y, bytes, hipMemcpyDeviceToHost), "download");
    check(hipFree(y), "hipFree y");
    check(hipFree(x), "hipFree x");
    float error = 0;
    for (int i = 0; i < size; ++i) {
        if (!std::isfinite(output[i])) return 3;
        error = std::fmax(error, std::fabs(output[i] - (input[i] * 2.0f + 1.0f)));
    }
    std::printf("kernel=vector_add dtype=fp32 count=%d max_abs_error=%g freed_bytes=%zu\n",
                size, error, 2 * bytes);
    return error != 0;
}
