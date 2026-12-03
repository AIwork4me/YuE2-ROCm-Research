/* SPDX-License-Identifier: MIT */
#include <hip/hip_runtime.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using Clock = std::chrono::steady_clock;
constexpr int threads = 256;
constexpr int groups = 256;
constexpr size_t lanes = threads * groups;
constexpr size_t control_count = 2 * 1024 * 1024;
constexpr int warmups = 5;
constexpr int samples = 20;

#define HIP(call) check((call), #call)
void check(hipError_t status, const char * call) {
    if (status != hipSuccess) {
        std::fprintf(stderr, "%s: %s\n", call, hipGetErrorString(status));
        std::exit(1);
    }
}

double elapsed(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

__global__ void add(unsigned * data, size_t n, unsigned amount) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += lanes) {
        data[i] += amount;
    }
}

enum class Access { read, write, copy, update, strided };

template<Access access>
__global__ void memory(unsigned * a, const unsigned * b, size_t n) {
    const size_t lane = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned sum = 0;
    for (size_t i = lane; i < n; i += lanes) {
        if constexpr (access == Access::read || access == Access::strided) {
            // Odd multiplier gives a permutation of the power-of-two workset.
            const size_t index = access == Access::read ? i : (i * 131) & (n - 1);
            sum += b[index];
        } else if constexpr (access == Access::copy) {
            a[i] = b[i];
        } else if constexpr (access == Access::update) {
            a[i] += 1;
        } else {
            a[i] = 9;
        }
    }
    if constexpr (access == Access::read || access == Access::strided) {
        a[lane] = sum;
    }
}

__global__ void mismatch(const unsigned * data, size_t n, unsigned expected, unsigned * failures) {
    unsigned count = 0;
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += lanes) {
        count += data[i] != expected;
    }
    if (count) {
        atomicAdd(failures, count);
    }
}

struct Timer {
    hipStream_t main{}, side{};
    hipEvent_t begin{}, end{}, fork{}, join{};

    Timer() {
        HIP(hipStreamCreateWithFlags(&main, hipStreamNonBlocking));
        HIP(hipStreamCreateWithFlags(&side, hipStreamNonBlocking));
        HIP(hipEventCreate(&begin));
        HIP(hipEventCreate(&end));
        HIP(hipEventCreateWithFlags(&fork, hipEventDisableTiming));
        HIP(hipEventCreateWithFlags(&join, hipEventDisableTiming));
    }

    ~Timer() {
        HIP(hipEventDestroy(join));
        HIP(hipEventDestroy(fork));
        HIP(hipEventDestroy(end));
        HIP(hipEventDestroy(begin));
        HIP(hipStreamDestroy(side));
        HIP(hipStreamDestroy(main));
    }

    template<class Submit, class Verify>
    void sample(const char * name, int index, size_t bytes, size_t traffic, double capture,
                Submit submit, size_t & verified, size_t expected, Verify verify) {
        HIP(hipDeviceSynchronize());
        const auto start = Clock::now();
        HIP(hipEventRecord(begin, main));
        submit();
        HIP(hipGetLastError());
        HIP(hipEventRecord(end, main));
        HIP(hipStreamSynchronize(main));
        const double main_ms = elapsed(start);
        HIP(hipDeviceSynchronize());
        const double device_ms = elapsed(start);
        float event_ms = 0;
        HIP(hipEventElapsedTime(&event_ms, begin, end));
        verified = verify();
        if (index >= 0) {
            std::printf("%s,%d,%zu,%zu,%.6f,%.6f,%.6f,%.6f,%zu,%zu\n",
                name, index, bytes, traffic, event_ms, main_ms, device_ms, capture, verified, expected);
            std::fflush(stdout);
        }
        if (event_ms <= 0) {
            std::fprintf(stderr, "Nonpositive HIP event: %s sample %d %.6f ms\n", name, index, event_ms);
        }
        if (verified != expected) {
            std::fprintf(stderr, "Control %s sample %d readback failed\n", name, index);
            std::exit(2);
        }
    }
};

void controls(Timer & timer) {
    unsigned * a = nullptr;
    unsigned * b = nullptr;
    unsigned * host = nullptr;
    HIP(hipMalloc(&a, control_count * sizeof(unsigned)));
    HIP(hipMalloc(&b, control_count * sizeof(unsigned)));
    HIP(hipHostMalloc(&host, 2 * control_count * sizeof(unsigned)));

    const auto tick = [&](unsigned * data, hipStream_t stream) {
        add<<<groups, threads, 0, stream>>>(data, control_count, 1);
    };
    const auto branch = [&](bool wait_for_fork, bool merge, int side_kernels) {
        if (wait_for_fork) {
            HIP(hipEventRecord(timer.fork, timer.main));
            HIP(hipStreamWaitEvent(timer.side, timer.fork, 0));
        }
        for (int i = 0; i < side_kernels; ++i) {
            tick(b, timer.side);
        }
        if (merge) {
            HIP(hipEventRecord(timer.join, timer.side));
            HIP(hipStreamWaitEvent(timer.main, timer.join, 0));
        }
    };

    for (int test = 0; test < 8; ++test) {
        const char name[] = {'P', char('0' + test), '\0'};
        hipGraph_t graph{};
        hipGraphExec_t executable{};
        double capture_ms = 0;
        const auto capture = [&] {
            const auto start = Clock::now();
            HIP(hipStreamBeginCapture(timer.main, hipStreamCaptureModeGlobal));
            tick(a, timer.main);
            HIP(hipEventRecord(timer.fork, timer.main));
            HIP(hipStreamWaitEvent(timer.side, timer.fork, 0));
            tick(a, timer.side); // data dependence on the main stream's first increment
            tick(b, timer.main);
            HIP(hipEventRecord(timer.join, timer.side));
            HIP(hipStreamWaitEvent(timer.main, timer.join, 0));
            HIP(hipStreamEndCapture(timer.main, &graph));
            HIP(hipGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
            capture_ms = elapsed(start);
        };
        if (test >= 6) {
            capture();
        }
        for (int sample = -warmups; sample < samples; ++sample) {
            HIP(hipMemset(a, 0, control_count * sizeof(unsigned)));
            HIP(hipMemset(b, 0, control_count * sizeof(unsigned)));
            HIP(hipDeviceSynchronize());
            if (test == 5) {
                capture();
            }
            const unsigned want_a[] = {1, 4, 2, 1, 2, 2, 2, 2};
            const unsigned want_b[] = {0, 0, 0, 12, 2, 1, 1, 1};
            const auto submit = [&] {
                switch (test) {
                    case 0: tick(a, timer.main); break;
                    case 1: for (int i = 0; i < 4; ++i) tick(a, timer.main); break;
                    case 2:
                        tick(a, timer.main);
                        HIP(hipEventRecord(timer.fork, timer.main));
                        HIP(hipStreamWaitEvent(timer.side, timer.fork, 0));
                        tick(a, timer.side);
                        HIP(hipEventRecord(timer.join, timer.side));
                        HIP(hipStreamWaitEvent(timer.main, timer.join, 0));
                        break;
                    case 3:
                        branch(false, false, 12);
                        tick(a, timer.main);
                        break;
                    case 4:
                        tick(a, timer.main);
                        branch(true, true, 2);
                        tick(a, timer.main);
                        break;
                    default: HIP(hipGraphLaunch(executable, timer.main)); break;
                }
                if (test == 7) {
                    HIP(hipMemcpyAsync(host, a, control_count * sizeof(unsigned), hipMemcpyDeviceToHost, timer.main));
                    HIP(hipMemcpyAsync(host + control_count, b, control_count * sizeof(unsigned),
                        hipMemcpyDeviceToHost, timer.main));
                }
            };
            const auto verify = [&] {
                if (test != 7) {
                    HIP(hipMemcpy(host, a, control_count * sizeof(unsigned), hipMemcpyDeviceToHost));
                    HIP(hipMemcpy(host + control_count, b, control_count * sizeof(unsigned), hipMemcpyDeviceToHost));
                }
                size_t count = 0;
                for (size_t i = 0; i < control_count; ++i) {
                    count += (host[i] == want_a[test]) + (host[control_count + i] == want_b[test]);
                }
                return count;
            };
            size_t verified = 0;
            timer.sample(name, sample, 2 * control_count * sizeof(unsigned), 0,
                test == 5 ? capture_ms : 0, submit, verified, 2 * control_count, verify);
            if (test == 5) {
                HIP(hipGraphExecDestroy(executable));
                HIP(hipGraphDestroy(graph));
            }
        }
        if (test >= 6) {
            HIP(hipGraphExecDestroy(executable));
            HIP(hipGraphDestroy(graph));
        }
    }
    HIP(hipHostFree(host));
    HIP(hipFree(b));
    HIP(hipFree(a));
}

template<Access access>
void bandwidth(Timer & timer, const char * name, unsigned * a, unsigned * b, unsigned * bad, size_t bytes) {
    constexpr bool read = access == Access::read || access == Access::strided;
    constexpr bool twice = access == Access::copy || access == Access::update;
    const size_t words = bytes / sizeof(unsigned);
    const size_t checked = read ? lanes : words;
    const size_t traffic = bytes * (twice ? 2 : 1) + (read ? lanes * sizeof(unsigned) : 0);
    for (int sample = -warmups; sample < samples; ++sample) {
        // Use a nonzero, exactly representable input and avoid inheriting output state.
        HIP(hipMemset(a, 0, checked * sizeof(unsigned)));
        HIP(hipMemset(bad, 0, sizeof(unsigned)));
        const unsigned want = read ? unsigned(words / lanes) * 0x01010101u :
            access == Access::copy ? 0x01010101u : access == Access::update ? 1 : 9;
        const auto submit = [&] { memory<access><<<groups, threads, 0, timer.main>>>(a, b, words); };
        const auto verify = [&] {
            mismatch<<<groups, threads, 0, timer.main>>>(a, checked, want, bad);
            HIP(hipGetLastError());
            HIP(hipStreamSynchronize(timer.main));
            unsigned failures = 0;
            HIP(hipMemcpy(&failures, bad, sizeof(failures), hipMemcpyDeviceToHost));
            return checked - failures;
        };
        size_t verified = 0;
        timer.sample(name, sample, bytes, traffic, 0, submit, verified, checked, verify);
    }
}

void bandwidths(Timer & timer) {
    for (const size_t mib : {1ull, 32ull, 256ull, 1024ull, 2048ull, 4096ull}) {
        const size_t bytes = mib << 20;
        unsigned * a = nullptr;
        unsigned * b = nullptr;
        unsigned * bad = nullptr;
        HIP(hipMalloc(&a, bytes));
        HIP(hipMalloc(&b, bytes));
        HIP(hipMalloc(&bad, sizeof(unsigned)));
        HIP(hipMemset(b, 1, bytes));
        bandwidth<Access::read>(timer, "read", a, b, bad, bytes);
        bandwidth<Access::write>(timer, "write", a, b, bad, bytes);
        bandwidth<Access::copy>(timer, "copy", a, b, bad, bytes);
        bandwidth<Access::update>(timer, "update", a, b, bad, bytes);
        bandwidth<Access::strided>(timer, "strided131", a, b, bad, bytes);
        HIP(hipFree(bad));
        HIP(hipFree(b));
        HIP(hipFree(a));
    }
}

int main(int argc, char ** argv) {
    if (argc != 2 || (std::strcmp(argv[1], "timing") && std::strcmp(argv[1], "bandwidth"))) {
        std::fprintf(stderr, "Usage: measurement.exe timing|bandwidth\n");
        return 1;
    }
    HIP(hipSetDevice(0));
    hipDeviceProp_t device{};
    HIP(hipGetDeviceProperties(&device, 0));
    if (std::strncmp(device.gcnArchName, "gfx1151", 7) || device.warpSize != 32 ||
        !std::strstr(device.name, "8060S") || !device.integrated) {
        std::fprintf(stderr, "Unexpected device %s %s wave=%d\n", device.name, device.gcnArchName, device.warpSize);
        return 1;
    }
    int runtime = 0;
    HIP(hipRuntimeGetVersion(&runtime));
    size_t free = 0, total = 0;
    HIP(hipMemGetInfo(&free, &total));
    std::fprintf(stderr, "device=%s arch=%s wave=%d compute_units_reported=%d runtime=%d free=%zu total=%zu\n",
        device.name, device.gcnArchName, device.warpSize, device.multiProcessorCount, runtime, free, total);
    if (!std::strcmp(argv[1], "bandwidth") && free < (12ull << 30)) {
        std::fprintf(stderr, "Insufficient memory for the two 4 GiB regions and 4 GiB headroom\n");
        return 1;
    }
    std::puts("case,sample,workset_bytes,logical_bytes,event_ms,main_ms,device_ms,capture_ms,verified_words,expected_words");
    Timer timer;
    if (!std::strcmp(argv[1], "timing")) {
        controls(timer);
    } else {
        bandwidths(timer);
    }
}
