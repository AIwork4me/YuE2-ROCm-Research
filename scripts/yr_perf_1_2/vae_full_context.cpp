/* SPDX-License-Identifier: MIT */
#include "audio-io.h"
#include "ggml-alloc.h"
#include "vae.h"

#include <windows.h>
#include <psapi.h>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>

namespace {
constexpr int channels = 64;
constexpr int hop = 1920;
constexpr int maximum_frames = 7500;
constexpr size_t gpu_headroom = 8ull << 30;
constexpr size_t system_headroom = 12ull << 30;
constexpr int graph_capacity = 8192;

struct Decoder {
    VAEGGML model{};
    explicit Decoder(const char * path) { vae_ggml_load(&model, path); }
    ~Decoder() { vae_ggml_free(&model); }
};

void check(bool predicate, const char * message) {
    if (!predicate) {
        throw std::runtime_error(message);
    }
}

MEMORYSTATUSEX system_memory() {
    MEMORYSTATUSEX status{};
    status.dwLength = sizeof(status);
    check(GlobalMemoryStatusEx(&status), "Failed to query system memory");
    return status;
}

size_t peak_process_working_set() {
    PROCESS_MEMORY_COUNTERS counters{};
    check(GetProcessMemoryInfo(GetCurrentProcess(), &counters, sizeof(counters)),
        "Failed to query process memory");
    return counters.PeakWorkingSetSize;
}
}

int main(int argc, char ** argv) {
    try {
        check(argc == 4, "Usage: vae-full-context.exe VAE.gguf input.vae new-output-directory");
        const size_t latent_bytes = std::filesystem::file_size(argv[2]);
        const size_t frame_bytes = channels * sizeof(float);
        if (latent_bytes == 0 || latent_bytes % frame_bytes || latent_bytes / frame_bytes > maximum_frames) {
            std::fprintf(stderr, "UNSUPPORTED_WORKLOAD: invalid latent dimensions or research frame cap\n");
            return 3;
        }
        const int frames = int(latent_bytes / frame_bytes);
        const int output_frames = frames * hop - 64;
        auto physical = system_memory();
        if (physical.ullAvailPhys < system_headroom) {
            std::fprintf(stderr, "UNSUPPORTED_WORKLOAD: insufficient free system memory before model load\n");
            return 3;
        }
        check(backend_set_device("ROCm0"), "Native ROCm0 is unavailable");
        Decoder decode(argv[1]);
        auto & model = decode.model;
        auto device = ggml_backend_get_device(model.backend);
        check(!std::strcmp(ggml_backend_dev_name(device), "ROCm0") &&
            std::strstr(ggml_backend_dev_description(device), "8060S"), "Expected physical Radeon 8060S");

        ggml_init_params params = {ggml_tensor_overhead() * 1024 + ggml_graph_overhead_custom(graph_capacity, false),
            nullptr, true};
        std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(ggml_init(params), ggml_free);
        check(bool(ctx), "Graph context allocation failed");
        auto * input = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, frames, channels);
        ggml_set_input(input);
        auto * output = vae_ggml_build_graph(ctx.get(), &model, input);
        ggml_set_output(output);
        auto * graph = ggml_new_graph_custom(ctx.get(), graph_capacity, false);
        ggml_build_forward_expand(graph, output);
        check(output->ne[0] == output_frames && output->ne[1] == 2,
            "VAE graph shape violates 48 kHz stereo contract");
        const int nodes = ggml_graph_n_nodes(graph);
        for (int i = 0; i < nodes; ++i) {
            auto * node = ggml_graph_node(graph, i);
            if (!ggml_backend_supports_op(model.backend, node)) {
                std::fprintf(stderr, "UNSUPPORTED_WORKLOAD: ROCm0 does not support %s\n", ggml_op_name(node->op));
                return 3;
            }
        }

        const auto type = ggml_backend_get_default_buffer_type(model.backend);
        std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)> alloc(ggml_gallocr_new(type), ggml_gallocr_free);
        check(bool(alloc), "Graph allocator initialization failed");
        size_t graph_bytes = 0, gpu_free = 0, gpu_total = 0;
        ggml_gallocr_reserve_n_size(alloc.get(), graph, nullptr, nullptr, &graph_bytes);
        ggml_backend_dev_memory(device, &gpu_free, &gpu_total);
        physical = system_memory();
        std::fprintf(stderr, "admission_frames=%d nodes=%d graph_bytes=%zu weights_bytes=%zu "
            "gpu_free_bytes=%zu gpu_total_bytes=%zu available_phys_bytes=%llu\n",
            frames, nodes, graph_bytes, ggml_backend_buffer_get_size(model.buf), gpu_free, gpu_total,
            static_cast<unsigned long long>(physical.ullAvailPhys));
        if (graph_bytes > gpu_free || gpu_free - graph_bytes < gpu_headroom ||
            graph_bytes > physical.ullAvailPhys || physical.ullAvailPhys - graph_bytes < system_headroom) {
            std::fprintf(stderr, "UNSUPPORTED_WORKLOAD: insufficient memory for planned graph and headroom\n");
            return 3;
        }
        // A size-only reservation records a plan but leaves the backing buffer null.
        check(ggml_gallocr_reserve(alloc.get(), graph), "Admitted graph reservation failed");
        check(ggml_gallocr_alloc_graph(alloc.get(), graph), "Admitted graph allocation failed");
        auto requested = std::filesystem::path(argv[3]);
        check(std::filesystem::create_directory(requested), "Output directory must be new");

        std::ifstream latent(argv[2], std::ios::binary);
        std::vector<float> source(size_t(frames) * channels);
        check(bool(latent.read(reinterpret_cast<char *>(source.data()), latent_bytes)), "Latent read failed");
        std::vector<float> input_data(source.size());
        for (int t = 0; t < frames; ++t) {
            for (int c = 0; c < channels; ++c) {
                const float value = source[size_t(t) * channels + c];
                check(std::isfinite(value), "Non-finite latent");
                input_data[size_t(c) * frames + t] = value;
            }
        }
        std::vector<float> audio(size_t(output_frames) * 2);
        std::puts("repeat,latent_frames,output_frames,graph_bytes,gpu_free_before,gpu_free_after_decode,process_peak_working_set,decode_ms");
        for (int repeat = 0; repeat < 2; ++repeat) {
            Timer clock;
            ggml_backend_tensor_set(input, input_data.data(), 0, latent_bytes);
            check(ggml_backend_graph_compute(model.backend, graph) == GGML_STATUS_SUCCESS, "HIP graph failed");
            ggml_backend_tensor_get(output, audio.data(), 0, audio.size() * sizeof(float));
            const double decode_ms = clock.ms();
            check(!float_stats_bad(float_stats(audio.data(), audio.size())), "Audio payload failed validation");
            size_t free_after = 0;
            ggml_backend_dev_memory(device, &free_after, &gpu_total);
            const auto output_path = requested / ("repeat-" + std::to_string(repeat) + ".wav");
            auto incomplete = output_path;
            incomplete += ".partial";
            check(audio_write_wav(incomplete.string().c_str(), audio.data(), output_frames, 48000, WAV_F32),
                "WAV write failed");
            check(std::filesystem::file_size(incomplete) == 44 + audio.size() * sizeof(float),
                "Incomplete F32 WAV");
            std::filesystem::rename(incomplete, output_path);
            std::printf("%d,%d,%d,%zu,%zu,%zu,%zu,%.6f\n", repeat, frames, output_frames, graph_bytes,
                gpu_free, free_after, peak_process_working_set(), decode_ms);
            std::fflush(stdout);
        }
        return 0;
    } catch (const std::exception & error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
