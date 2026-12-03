/* SPDX-License-Identifier: MIT */
#include "qwen3-lm.h"
#include "timer.h"

#include <cmath>
#include <cstring>
#include <memory>
#include <stdexcept>

static void check(bool ok, const char * reason) {
    if (!ok) {
        throw std::runtime_error(reason);
    }
}

int main(int argc, char ** argv) {
    try {
        check(argc == 2, "Usage: block_probe.exe backbone.gguf");
        check(backend_set_device("ROCm0"), "Native ROCm0 unavailable");
        Qwen3LM lm{};
        check(qw3lm_load(&lm, argv[1]), "Could not load model");
        const auto device = ggml_backend_get_device(lm.backend);
        check(std::strstr(ggml_backend_dev_description(device), "8060S") && lm.use_flash_attn,
            "Expected Radeon 8060S and Flash Attention");
        const auto & cfg = lm.cfg;
        auto cache_cfg = cfg;
        cache_cfg.max_seq_len = 256;
        Qw3lmKvCache kv{};
        qw3lm_kv_init(&kv, cache_cfg, lm.backend);
        check(qw3lm_kv_alloc(&kv, 1), "Could not allocate KV");
        constexpr int prefix_count = 132;
        constexpr int row0 = 151852;
        constexpr int head_rows = 32769;
        std::vector<int> prefill(prefix_count);
        for (int t = 0; t < prefix_count; ++t) {
            prefill[t] = 2048 + (t * 37 + 11) % 4096;
        }
        std::vector<float> logits(head_rows);
        qw3lm_forward(&lm, &kv, prefill.data(), prefix_count, 0, logits.data(), row0, head_rows);
        check(kv.pos[0] == prefix_count, "Could not prepare real KV");

        ggml_init_params params = {1024 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true};
        std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(ggml_init(params), ggml_free);
        auto * graph = ggml_new_graph(ctx.get());
        auto * token = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, 1);
        auto * position = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, 1);
        auto * row = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I64, 1);
        auto * mask = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F16, 256, 1);
        for (auto * input : {token, position, row, mask}) {
            ggml_set_input(input);
        }
        auto * hidden = ggml_get_rows(ctx.get(), lm.embed_tokens, token);
        auto * layer = &lm.layers[0];
        auto * norm = qwen3_rms_norm(ctx.get(), hidden, layer->input_layernorm, cfg.rms_norm_eps);
        auto * attention = qw3lm_build_attn(ctx.get(), graph, cfg, layer, norm, position, mask, row,
            kv.k[0][0], kv.v[0][0], 256, 1, lm.use_flash_attn, lm.clamp_fp16);
        auto * residual = ggml_add(ctx.get(), hidden, attention);
        norm = qwen3_rms_norm(ctx.get(), residual, layer->post_attn_layernorm, cfg.rms_norm_eps);
        auto * output = ggml_add(ctx.get(), residual, qwen3_build_mlp(ctx.get(), layer, norm, 1));
        ggml_set_output(output);
        ggml_build_forward_expand(graph, output);
        check(static_graph_backend_supports(lm.backend, graph), "Block requires a fallback backend");
        std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)> alloc(
            ggml_gallocr_new(ggml_backend_get_default_buffer_type(lm.backend)), ggml_gallocr_free);
        check(ggml_gallocr_alloc_graph(alloc.get(), graph), "Block graph allocation failed");

        const int token_id = row0 + 141;
        const int64_t cache_position = prefix_count;
        std::vector<ggml_fp16_t> mask_values(256, ggml_fp32_to_fp16(-INFINITY));
        std::fill_n(mask_values.begin(), prefix_count + 1, ggml_fp32_to_fp16(0));
        ggml_backend_tensor_set(token, &token_id, 0, sizeof(token_id));
        ggml_backend_tensor_set(position, &prefix_count, 0, sizeof(prefix_count));
        ggml_backend_tensor_set(row, &cache_position, 0, sizeof(cache_position));
        ggml_backend_tensor_set(mask, mask_values.data(), 0, ggml_nbytes(mask));
        std::vector<float> values(cfg.hidden_size);
        std::vector<float> anchor(cfg.hidden_size);
        std::puts("sample,layer,valid_kv,padded_kv,nodes,graph_wall_ms,readback_wall_ms,verified_values");
        for (int sample = -5; sample < 20; ++sample) {
            Timer timer;
            check(ggml_backend_graph_compute(lm.backend, graph) == GGML_STATUS_SUCCESS, "Block compute failed");
            const auto graph_ms = timer.ms();
            Timer readback;
            ggml_backend_tensor_get(output, values.data(), 0, ggml_nbytes(output));
            const auto readback_ms = readback.ms();
            if (sample == -5) {
                anchor = values;
            }
            check(!std::memcmp(anchor.data(), values.data(), ggml_nbytes(output)), "Nonrepeatable block");
            check(std::all_of(values.begin(), values.end(), [](float x) { return std::isfinite(x); }),
                "Non-finite block output");
            if (sample >= 0) {
                std::printf("%d,0,133,256,%d,%.6f,%.6f,%zu\n",
                    sample, ggml_graph_n_nodes(graph), graph_ms, readback_ms, values.size());
            }
        }
        alloc.reset();
        ctx.reset();
        qw3lm_kv_free(&kv);
        qw3lm_free(&lm);
        return 0;
    } catch (const std::exception & error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
