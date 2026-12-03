/* SPDX-License-Identifier: MIT */
#include "qwen3-lm.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

struct ContextProbe {
    Qwen3LM lm{};
    Qw3lmKvCache kv{};
    bool loaded = false;

    ~ContextProbe() {
        qw3lm_kv_free(&kv);
        if (loaded) qw3lm_free(&lm);
    }
};

int main(int argc, char **argv) {
    const bool stream = argc == 4 && !std::strcmp(argv[3], "stream4500");
    const int branches = argc == 3 || stream ? std::atoi(argv[2]) : 0;
    if (branches != 1 && branches != 2) {
        std::fprintf(stderr, "Usage: ar_context_scaling backbone.gguf 1|2 [stream4500]\n");
        return 2;
    }
    if (!backend_set_device("ROCm0")) return 3;
    auto probe = std::make_unique<ContextProbe>();
    auto &lm = probe->lm;
    auto &kv = probe->kv;
    probe->loaded = qw3lm_load(&lm, argv[1]);
    if (!probe->loaded) return 4;
    const auto device = ggml_backend_get_device(lm.backend);
    if (!std::strstr(ggml_backend_dev_description(device), "8060S") || !lm.use_flash_attn ||
        lm.cfg.n_layers != 28 || lm.cfg.hidden_size != 2048 || lm.cfg.max_seq_len < 4608) return 5;

    const int capacity = stream ? 5632 : 4608;
    if (capacity > lm.cfg.max_seq_len) return 5;
    constexpr int row_start = 151852;
    constexpr int rows = 32769;
    const std::array<int, 18> contexts{
        128, 255, 256, 257, 511, 512, 513, 768, 1023, 1024, 1025,
        1536, 2047, 2048, 2049, 3072, 4096, 4500
    };
    auto cfg = lm.cfg;
    cfg.max_seq_len = capacity;
    qw3lm_kv_init(&kv, cfg, lm.backend);
    if (!qw3lm_kv_alloc(&kv, branches)) return 6;
    std::vector<int> prefix(capacity);
    std::vector<float> logits(rows * branches);
    const int sets[] = {0, 1};
    const int ids[] = {row_start + 141, row_start + 141};
    if (stream) {
        constexpr int prefix_size = 902;
        for (int branch = 0; branch < branches; ++branch) {
            for (int i = 0; i < prefix_size; ++i) prefix[i] = 2048 + (i * 37 + 11 + branch * 7) % 4096;
            qw3lm_forward(&lm, &kv, prefix.data(), prefix_size, branch, logits.data(), row_start, rows);
            if (kv.pos[branch] != prefix_size) return 7;
        }
        std::puts("token,context,padded,capacity,branches,shape_match,direct,wall_ms");
        for (int i = 0; i < 4500; ++i) {
            const int token = row_start + (i * 593 + 141) % (rows - 1);
            const int input[] = {token, token};
            const int context = prefix_size + i + 1;
            const int padded = ((context + 255) / 256) * 256;
            const auto &graph = lm.batch_graph;
            const bool shape_match = graph.built && graph.key_n_kv_pad == padded;
            const auto start = std::chrono::steady_clock::now();
            qw3lm_forward_batch(&lm, &kv, input, sets, branches, logits.data(), row_start, rows);
            const std::chrono::duration<double, std::milli> elapsed = std::chrono::steady_clock::now() - start;
            if (graph.key_n_kv_pad != padded || !graph.graph.direct ||
                kv.pos[0] != context || kv.pos[branches - 1] != context) return 8;
            if (!std::all_of(logits.begin(), logits.end(), [](float value) { return std::isfinite(value); })) return 9;
            std::printf("%d,%d,%d,%d,%d,%d,%d,%.6f\n", i, context, padded, capacity,
                        branches, int(shape_match), int(graph.graph.direct), elapsed.count());
            std::fflush(stdout);
        }
        return 0;
    }
    std::puts("context,padded,capacity,branches,repetition,shape_match,direct,flash_attention,wall_ms,max_abs_delta");
    for (int context : contexts) {
        for (int branch = 0; branch < branches; ++branch) {
            for (int i = 0; i < context - 1; ++i) {
                prefix[i] = 2048 + (i * 37 + 11 + branch * 7) % 4096;
            }
            kv.pos[branch] = 0;
            qw3lm_forward(&lm, &kv, prefix.data(), context - 1, branch, logits.data(), row_start, rows);
            if (kv.pos[branch] != context - 1) return 7;
        }
        std::vector<float> first(logits.size());
        for (int repetition = 0; repetition < 13; ++repetition) {
            for (int branch = 0; branch < branches; ++branch) kv.pos[branch] = context - 1;
            const int padded = ((context + 255) / 256) * 256;
            const auto &graph = lm.batch_graph;
            const bool shape_match = graph.built && graph.key_n_kv_pad == padded && graph.key_N == branches;
            const auto start = std::chrono::steady_clock::now();
            qw3lm_forward_batch(&lm, &kv, ids, sets, branches, logits.data(), row_start, rows);
            const std::chrono::duration<double, std::milli> elapsed = std::chrono::steady_clock::now() - start;
            if (graph.key_n_kv_pad != padded || !graph.graph.direct ||
                kv.pos[0] != context || kv.pos[branches - 1] != context) return 8;
            if (repetition == 0) first = logits;
            float delta = 0;
            for (size_t i = 0; i < logits.size(); ++i) {
                if (!std::isfinite(logits[i])) return 9;
                delta = std::max(delta, std::fabs(logits[i] - first[i]));
            }
            std::printf("%d,%d,%d,%d,%d,%d,%d,%d,%.6f,%.9g\n", context, padded, capacity,
                        branches, repetition, int(shape_match), int(graph.graph.direct),
                        int(lm.use_flash_attn), elapsed.count(), delta);
            std::fflush(stdout);
        }
    }
}
