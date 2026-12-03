/* SPDX-License-Identifier: MIT */
#include "nar.h"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>

static void require(bool ok, const char * message) {
    if (!ok) {
        throw std::runtime_error(message);
    }
}

static void write_floats(const std::filesystem::path & path, const float * values, size_t count) {
    std::ofstream stream(path, std::ios::binary);
    require(bool(stream.write(reinterpret_cast<const char *>(values), count * sizeof(float))), "Write failed");
}

static bool all_finite(const float * values, size_t count) {
    return std::all_of(values, values + count, [](float x) { return std::isfinite(x); });
}

struct Fixture {
    Qwen3LM lm{};
    Qw3lmKvCache kv{};
    Yue2NAR nar{};
    bool lm_loaded = false;
    bool nar_loaded = false;
    ~Fixture() {
        if (nar_loaded) {
            nar_free(&nar);
        }
        qw3lm_kv_free(&kv);
        if (lm_loaded) {
            qw3lm_free(&lm);
        }
    }
};

int main(int argc, char ** argv) {
    try {
        require(argc == 4, "Usage: fixed_graphs.exe backbone.gguf ar|nar new-output-directory");
        const std::string mode = argv[2];
        require(mode == "ar" || mode == "nar", "Unknown mode");
        const std::filesystem::path output = argv[3];
        require(std::filesystem::create_directory(output), "Use a new output directory");
        require(backend_set_device("ROCm0"), "Physical ROCm0 unavailable");
        auto holder = std::make_unique<Fixture>();
        auto & fixture = *holder;
        fixture.lm_loaded = qw3lm_load(&fixture.lm, argv[1]);
        require(fixture.lm_loaded, "Backbone load failed");
        auto & lm = fixture.lm;
        auto & kv = fixture.kv;
        const auto device = ggml_backend_get_device(lm.backend);
        require(!std::strcmp(ggml_backend_dev_name(device), "ROCm0") &&
            std::strstr(ggml_backend_dev_description(device), "8060S") && lm.use_flash_attn,
            "Expected physical Radeon 8060S and Flash Attention");
        require(lm.cfg.n_layers == 28 && lm.cfg.hidden_size == 2048, "Unexpected backbone config");

        constexpr int prefix_size = 132;
        constexpr int row0 = 151852;
        constexpr int rows = 32769;
        constexpr int latent_frames = 1872;
        auto cfg = lm.cfg;
        cfg.max_seq_len = 4096;
        qw3lm_kv_init(&kv, cfg, lm.backend);
        require(qw3lm_kv_alloc(&kv, 1), "KV allocation failed");
        std::vector<int> prefix(prefix_size);
        for (int i = 0; i < prefix_size; ++i) {
            prefix[i] = 2048 + (i * 37 + 11) % 4096;
        }
        std::vector<float> logits(rows);
        qw3lm_forward(&lm, &kv, prefix.data(), prefix_size, 0, logits.data(), row0, rows);
        require(kv.pos[0] == prefix_size && all_finite(logits.data(), rows), "Prefill failed");
        write_floats(output / "prefill.bin", logits.data(), logits.size());

        if (mode == "ar") {
            constexpr int decode_tokens = 96;
            constexpr int first_timed_token = 8;
            const int set = 0;
            int cont = 0;
            std::puts("token,context,nodes,cont_nodes,direct,warmed,wall_ms");
            for (int i = 0; i < decode_tokens; ++i) {
                const int id = row0 + (i * 593 + 141) % (rows - 1);
                Timer wall;
                qw3lm_forward_batch(&lm, &kv, &id, &set, 1, logits.data(), row0, rows);
                const double ms = wall.ms();
                const auto & batch = lm.batch_graph;
                const int nodes = ggml_graph_n_nodes(batch.gf);
                require(batch.graph.direct && all_finite(logits.data(), rows) &&
                    kv.pos[0] == prefix_size + i + 1, "Wrong graph backend, decode context or logit result");
                if (i == 0) {
                    for (int node = 0; node < nodes; ++node) {
                        cont += ggml_graph_node(batch.gf, node)->op == GGML_OP_CONT;
                    }
                }
                write_floats(output / ("logits-" + std::to_string(i) + ".bin"), logits.data(), logits.size());
                std::printf("%d,%d,%d,%d,%d,%d,%.6f\n", i, kv.pos[0], nodes, cont,
                    int(batch.graph.direct), i >= first_timed_token, ms);
            }
            for (int l = 0; l < cfg.n_layers; ++l) {
                for (int stream = 0; stream < 2; ++stream) {
                    const auto * cache = stream == 0 ? kv.k4[l] : kv.v4[l];
                    const size_t head_bytes = size_t(kv.pos[0]) * cache->nb[1];
                    std::vector<char> bytes(head_bytes);
                    std::ofstream file(output / ("kv-" + std::to_string(l) + "-" +
                        std::to_string(stream) + ".bin"), std::ios::binary);
                    for (int head = 0; head < cfg.n_kv_heads; ++head) {
                        ggml_backend_tensor_get(cache, bytes.data(), head * cache->nb[2], head_bytes);
                        require(bool(file.write(bytes.data(), head_bytes)), "KV fixture write failed");
                    }
                }
            }
            return 0;
        }

        fixture.nar_loaded = nar_load(&fixture.nar, argv[1]);
        require(fixture.nar_loaded, "NAR load failed");
        auto & nar = fixture.nar;
        require(nar.backend == kv.backend && nar.cfg.n_layers == 28 && nar.latent_dim == 64 &&
            nar.use_flash_attn, "NAR workload/backend mismatch");
        std::vector<float> state(size_t(latent_frames) * nar.latent_dim);
        uint32_t seed = 1321872;
        for (float & value : state) {
            seed = seed * 1664525u + 1013904223u;
            value = float(int32_t(seed >> 16) - 32768) / 16384.0f;
        }
        write_floats(output / "noise.bin", state.data(), state.size());
        int evaluations = 0, steps = 0;
        double capture_io_ms = 0;
        std::puts("evaluation,step,t,latent_frames,prefix_frames,nodes,unsupported_ops,wall_ms");
        const auto velocity = [&](const float * x, float t, float * value) {
            Timer timer;
            if (!nar_velocity(&nar, &kv, x, latent_frames, 1, prefix_size, 0, nar_logit_clamped(t), value)) {
                return false;
            }
            const double ms = timer.ms();
            const int nodes = ggml_graph_n_nodes(nar.graph);
            int unsupported = 0;
            for (int i = 0; i < nodes; ++i) {
                auto * node = ggml_graph_node(nar.graph, i);
                if (!ggml_backend_supports_op(nar.backend, node) ||
                    ggml_backend_sched_get_tensor_backend(nar.sched, node) != nar.backend) {
                    ++unsupported;
                }
            }
            std::printf("%d,%d,%.8f,%d,%d,%d,%d,%.6f\n",
                evaluations, steps, t, latent_frames, prefix_size, nodes, unsupported, ms);
            std::fflush(stdout);
            Timer io;
            write_floats(output / ("velocity-" + std::to_string(evaluations++) + ".bin"), value, state.size());
            capture_io_ms += io.ms();
            return !unsupported && all_finite(value, state.size());
        };
        const auto stepped = [&](int step, const float *) {
            Timer io;
            write_floats(output / ("state-" + std::to_string(step) + ".bin"), state.data(), state.size());
            capture_io_ms += io.ms();
            ++steps;
            return all_finite(state.data(), state.size());
        };
        Timer solve;
        require(yue2_flow_solve(state.data(), state.size(), 32, YUE2_SOLVER_MIDPOINT, velocity, stepped) &&
            evaluations == 64 && steps == 32, "Midpoint replay incomplete");
        std::fprintf(stderr, "midpoint_steps=%d evaluations=%d solve_wall_ms=%.6f capture_io_ms=%.6f\n",
            steps, evaluations, solve.ms(), capture_io_ms);
        return 0;
    } catch (const std::exception & error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
