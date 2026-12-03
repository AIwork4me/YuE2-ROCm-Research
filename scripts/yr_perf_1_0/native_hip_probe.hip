#include <hip/hip_runtime.h>

#include <windows.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>

static void check(hipError_t status, const char * operation) {
    if (status != hipSuccess) {
        std::fprintf(stderr, "%s: %s (%d): %s\n", operation,
                     hipGetErrorName(status), int(status), hipGetErrorString(status));
        std::exit(1);
    }
}

#define HIP_CHECK(call) check(call, #call)

__global__ void write_result(unsigned * output) {
    const unsigned index = threadIdx.x;
    output[index] = index * index + 29;
}

int main() {
    if (std::getenv("HSA_OVERRIDE_GFX_VERSION")) {
        std::fputs("Architecture override is present\n", stderr);
        return 2;
    }

    HMODULE runtime = GetModuleHandleW(L"amdhip64_7.dll");
    wchar_t path[32768];
    const DWORD path_length = GetModuleFileNameW(runtime, path, 32768);
    if (!runtime || !path_length || path_length == 32768) {
        std::fputs("Could not identify the loaded HIP runtime\n", stderr);
        return 2;
    }
    std::printf("runtime_dll=%ls\n", path);

    int runtime_version;
    HIP_CHECK(hipRuntimeGetVersion(&runtime_version));
    int device_count;
    HIP_CHECK(hipGetDeviceCount(&device_count));
    int device = -1;
    for (int index = 0; index < device_count; ++index) {
        hipDeviceProp_t properties{};
        HIP_CHECK(hipGetDeviceProperties(&properties, index));
        const auto arch_length = std::strcspn(properties.gcnArchName, ":");
        if (arch_length == 7 && std::strncmp(properties.gcnArchName, "gfx1151", 7) == 0) {
            device = index;
            std::printf("runtime_version=%d device=%s arch=%s pci=%04x:%02x:%02x "
                        "multiprocessors=%d wave=%d integrated=%d\n",
                        runtime_version, properties.name, properties.gcnArchName,
                        properties.pciDomainID, properties.pciBusID, properties.pciDeviceID,
                        properties.multiProcessorCount, properties.warpSize,
                        properties.integrated);
            break;
        }
    }
    if (device < 0) {
        std::fputs("No gfx1151 HIP device\n", stderr);
        return 2;
    }
    HIP_CHECK(hipSetDevice(device));
    size_t free_bytes, total_bytes;
    HIP_CHECK(hipMemGetInfo(&free_bytes, &total_bytes));
    std::printf("hip_free_bytes=%zu hip_total_bytes=%zu\n", free_bytes, total_bytes);
    std::fflush(stdout);

    unsigned values[32]{};
    unsigned * gpu_output;
    HIP_CHECK(hipMalloc(&gpu_output, sizeof values));
    write_result<<<1, 32>>>(gpu_output);
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipMemcpy(values, gpu_output, sizeof values, hipMemcpyDeviceToHost));
    HIP_CHECK(hipFree(gpu_output));

    for (unsigned index = 0; index < 32; ++index) {
        if (values[index] != index * index + 29) {
            std::fprintf(stderr, "Incorrect GPU output at index %u\n", index);
            return 3;
        }
    }
    std::puts("verified_gpu_values=32");
}
