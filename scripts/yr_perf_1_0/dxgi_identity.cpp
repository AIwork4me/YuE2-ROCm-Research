#include <dxgi1_4.h>
#include <wrl/client.h>

#include <cstdio>
#include <initializer_list>

int main() {
    using Microsoft::WRL::ComPtr;
    ComPtr<IDXGIFactory1> factory;
    if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory)))) return 1;

    for (UINT index = 0;; ++index) {
        ComPtr<IDXGIAdapter1> adapter;
        const HRESULT enumerated = factory->EnumAdapters1(index, &adapter);
        if (enumerated == DXGI_ERROR_NOT_FOUND) break;
        if (FAILED(enumerated)) return 2;
        DXGI_ADAPTER_DESC1 desc{};
        if (FAILED(adapter->GetDesc1(&desc))) return 2;
        if (desc.VendorId != 0x1002 || desc.DeviceId != 0x1586 ||
            (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE)) continue;

        std::printf("vendor_device=%04x:%04x subsystem=%08x revision=%x luid=%08x:%08x\n",
                    desc.VendorId, desc.DeviceId, desc.SubSysId, desc.Revision,
                    static_cast<unsigned>(desc.AdapterLuid.HighPart), static_cast<unsigned>(desc.AdapterLuid.LowPart));
        std::printf("dedicated_video_bytes=%zu shared_system_bytes=%zu\n",
                    desc.DedicatedVideoMemory, desc.SharedSystemMemory);
        ComPtr<IDXGIAdapter3> budget;
        if (SUCCEEDED(adapter.As(&budget))) {
            for (const auto group : {DXGI_MEMORY_SEGMENT_GROUP_LOCAL, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL}) {
                DXGI_QUERY_VIDEO_MEMORY_INFO usage{};
                if (SUCCEEDED(budget->QueryVideoMemoryInfo(0, group, &usage))) {
                    std::printf("segment=%d budget_bytes=%llu process_usage_bytes=%llu\n",
                                int(group), usage.Budget, usage.CurrentUsage);
                }
            }
        }
        return 0;
    }
    return 3;
}
