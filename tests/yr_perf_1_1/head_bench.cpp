/* SPDX-License-Identifier: MIT */
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "gguf.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

static void require(bool condition, const char * message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

int main(int argc, char ** argv) {
    try {
        require(argc == 4, "usage: head-bench <BF16 GGUF> <abc|semantic> <output csv>");
        constexpr int k = 2048;
        const std::string phase = argv[2];
        require(phase == "abc" || phase == "semantic", "invalid phase");
        const int row0 = phase == "abc" ? 0 : 151852;
        const int rows = phase == "abc" ? 151849 : 32769;

        gguf_init_params gp = {};
        gp.no_alloc = true;
        auto * metadata = gguf_init_from_file(argv[1], gp);
        require(metadata != nullptr, "cannot open GGUF metadata");
        const int64_t index = gguf_find_tensor(metadata, "lm_head.weight");
        require(index >= 0 && gguf_get_tensor_type(metadata, index) == GGML_TYPE_BF16, "expected BF16 LM Head");
        const size_t row_bytes = k * sizeof(uint16_t);
        const size_t offset = gguf_get_data_offset(metadata) + gguf_get_tensor_offset(metadata, index) + row0 * row_bytes;
        require(gguf_get_tensor_size(metadata, index) >= (size_t) (row0 + rows) * row_bytes, "LM Head slice out of bounds");
        gguf_free(metadata);

        std::vector<uint16_t> weights((size_t) rows * k);
        std::ifstream model(argv[1], std::ios::binary);
        model.seekg((std::streamoff) offset);
        model.read(reinterpret_cast<char *>(weights.data()), (std::streamsize) (row_bytes * rows));
        require(model.good(), "cannot read LM Head slice");

        std::vector<float> input(k);
        for (int i = 0; i < k; ++i) {
            // This includes F32 values between neighboring BF16 numbers.
            input[i] = float((i * 149 + 187) % 4093 - 2046) / 32768.0f;
        }

        ggml_backend_load_all();
        auto backend = ggml_backend_init_by_name("ROCm0", nullptr);
        require(backend != nullptr, "physical ROCm0 backend unavailable");
        ggml_init_params params = {8 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true};
        auto * ctx = ggml_init(params);
        require(ctx != nullptr, "context allocation failed");
        auto * w = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, k, rows);
        auto * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, 1);
        auto * y = ggml_mul_mat(ctx, w, x);
        ggml_set_name(y, "logits");
        ggml_set_output(y);
        auto * graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, y);
        auto buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
        require(buffer != nullptr, "ROCm0 test tensor allocation failed");
        ggml_backend_tensor_set(w, weights.data(), 0, row_bytes * rows);
        ggml_backend_tensor_set(x, input.data(), 0, k * sizeof(float));

        for (int i = 0; i < 20; ++i) {
            require(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS, "warmup failed");
        }
        std::vector<float> output(rows);
        ggml_backend_tensor_get(y, output.data(), 0, rows * sizeof(float));
        double max_abs = 0, square_sum = 0;
        for (int row = 0; row < rows; ++row) {
            double ref = 0, absolute_terms = 0;
            for (int col = 0; col < k; ++col) {
                double term = double(ggml_bf16_to_fp32({weights[(size_t) row * k + col]})) * input[col];
                ref += term;
                absolute_terms += std::abs(term);
            }
            const double error = std::abs(output[row] - ref);
            require(std::isfinite(error) && error <= 1e-6 + 5e-6 * absolute_terms,
                    "outside frozen FP64 error contract");
            max_abs = std::max(max_abs, error);
            square_sum += error * error;
        }
        fprintf(stderr, "[Head numerical] rows=%d max_abs=%.9g rmse=%.9g\n",
                rows, max_abs, std::sqrt(square_sum / rows));

        std::ofstream csv(argv[3], std::ios::binary);
        require(csv.good(), "cannot write timing samples");
        csv << "sample,synchronized_host_ns\n";
        for (int i = 0; i < 100; ++i) {
            auto start = std::chrono::steady_clock::now();
            require(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS, "timed execution failed");
            auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start);
            csv << i << ',' << ns.count() << '\n';
        }
        require(csv.good(), "timing write failed");
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
        ggml_backend_free(backend);
        return 0;
    } catch (const std::exception & error) {
        fprintf(stderr, "[Head benchmark] %s\n", error.what());
        return 1;
    }
}
