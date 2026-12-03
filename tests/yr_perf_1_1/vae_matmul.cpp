/* SPDX-License-Identifier: MIT */
#include "vae.h"

#include <cstdio>
#include <fstream>
#include <vector>

int main(int argc, char ** argv) {
    if (argc != 6 || !backend_set_device("ROCm0")) {
        fprintf(stderr, "usage: vae-matmul <VAE GGUF> <activation bin> <frames> <default|f32> <output bin>\n");
        return 1;
    }
    const int time = atoi(argv[3]);
    const bool f32 = strcmp(argv[4], "f32") == 0;
    if ((time != 29 && time != 525) || (!f32 && strcmp(argv[4], "default") != 0)) {
        return 1;
    }

    VAEGGML vae = {};
    vae_ggml_load(&vae, argv[1]);
    auto * weights = vae.blk[0].ctw;
    auto params = ggml_init_params{ 8 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    auto * ctx = ggml_init(params);
    auto * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, weights->ne[0], time);
    auto * output = ggml_mul_mat(ctx, weights, input);
    if (f32) {
        ggml_mul_mat_set_prec(output, GGML_PREC_F32);
    }
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, output);

    auto * buffer = ggml_backend_alloc_ctx_tensors(ctx, vae.backend);
    if (!buffer) {
        return 1;
    }
    std::vector<float> activation(ggml_nelements(input));
    std::ifstream source(argv[2], std::ios::binary | std::ios::ate);
    if (!source || source.tellg() != (std::streamoff) ggml_nbytes(input)) {
        return 1;
    }
    source.seekg(0);
    if (!source.read(reinterpret_cast<char *>(activation.data()), ggml_nbytes(input))) {
        return 1;
    }
    ggml_backend_tensor_set(input, activation.data(), 0, ggml_nbytes(input));
    if (ggml_backend_graph_compute(vae.backend, graph) != GGML_STATUS_SUCCESS) {
        return 1;
    }
    std::vector<float> result(ggml_nelements(output));
    ggml_backend_tensor_get(output, result.data(), 0, ggml_nbytes(output));
    fprintf(stderr, "[YR11-VAE-MAT] %s,%s,K=%lld,rows=%lld,columns=%d,precision=%s,weight_stride=%zu,input_stride=%zu\n",
            ggml_type_name(weights->type), ggml_type_name(input->type),
            (long long) weights->ne[0], (long long) weights->ne[1], time, argv[4], weights->nb[1], input->nb[1]);
    std::ofstream sink(argv[5], std::ios::binary);
    sink.write(reinterpret_cast<const char *>(result.data()), ggml_nbytes(output));
    sink.close();

    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    vae_ggml_free(&vae);
    return sink ? 0 : 1;
}
