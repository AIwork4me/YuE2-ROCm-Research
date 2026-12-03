"""Stage stream-ordered direct AR I/O in a disposable pinned engine."""
import argparse
import hashlib
from pathlib import Path

from instrument_ar import replace_once

LM_SHA256 = "3bda8609b75d739969b5f8f7af2745e0062ce4d33ba014e7d264524c7a65c3c7"


def instrument(path):
    source = path.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(source).hexdigest() != LM_SHA256:
        raise ValueError("Qwen3 source differs from the frozen engine")
    text = source.decode("utf-8")
    text = replace_once(text, "#pragma once", "#pragma once\n#include <cstdlib>\n#include <cstring>")
    text = replace_once(text,
        """    // Set token IDs
    ggml_backend_tensor_set(token_ids_t, token_ids, 0, N * sizeof(int));""",
        """    // Only the direct ROCm graph owns its tensors on one backend stream.
    static const char *const yr14_mode = std::getenv("YR14_AR_DIRECT_IO");
    const bool yr14_semantic_head = row0 == 151852 && rows == 32769;
    const bool yr14_direct = yr14_mode && yr14_semantic_head && m->batch_graph.graph.direct &&
        std::strcmp(ggml_backend_name(m->backend), "ROCm0") == 0;
    const bool yr14_async_inputs = yr14_direct && std::strcmp(yr14_mode, "all") == 0;
    const bool yr14_async_output = yr14_direct &&
        (yr14_async_inputs || std::strcmp(yr14_mode, "output") == 0);
    if (yr14_mode && yr14_semantic_head && need_build) {
        fprintf(stderr, "[YR14] Semantic AR I/O requested=%s actual=%s\\n", yr14_mode,
                yr14_async_inputs ? "all" : yr14_async_output ? "output" : "stock");
    }
    auto upload = [&](ggml_tensor * tensor, const void * data, size_t bytes) {
        if (yr14_async_inputs) {
            ggml_backend_tensor_set_async(m->backend, tensor, data, 0, bytes);
        } else {
            ggml_backend_tensor_set(tensor, data, 0, bytes);
        }
    };
    upload(token_ids_t, token_ids, N * sizeof(int));""")
    text = replace_once(text,
        """    ggml_backend_tensor_set(positions, m->batch_graph.pos_data.data(), 0, (size_t) N * sizeof(int));
    ggml_backend_tensor_set(kv_rows, m->batch_graph.rows_data.data(), 0, (size_t) N * sizeof(int64_t));""",
        """    upload(positions, m->batch_graph.pos_data.data(), (size_t) N * sizeof(int));
    upload(kv_rows, m->batch_graph.rows_data.data(), (size_t) N * sizeof(int64_t));""")
    text = replace_once(text,
        """    ggml_backend_tensor_set(attn_mask, m->batch_graph.mask_data.data(), 0,
                            m->batch_graph.mask_data.size() * sizeof(uint16_t));
    static_graph_compute(&m->batch_graph.graph, m->backend, m->sched, gf);

    // Read logits [rows, N]
    ggml_backend_tensor_get(lgt, logits, 0, (size_t) rows * N * sizeof(float));""",
        """    upload(attn_mask, m->batch_graph.mask_data.data(), m->batch_graph.mask_data.size() * sizeof(uint16_t));
    const size_t logits_bytes = (size_t) rows * N * sizeof(float);
    if (yr14_async_output) {
        const auto status = ggml_backend_graph_compute_async(m->backend, gf);
        if (status != GGML_STATUS_SUCCESS) {
            ggml_backend_synchronize(m->backend);
            fprintf(stderr, "[YR14] Direct AR graph failed (%d)\\n", (int) status);
            std::exit(1);
        }
        ggml_backend_tensor_get_async(m->backend, lgt, logits, 0, logits_bytes);
        // All uploads, graph and output share the CUDA/HIP backend stream.
        // Wait before the host reuses inputs, graph storage or sampled logits.
        ggml_backend_synchronize(m->backend);
    } else {
        static_graph_compute(&m->batch_graph.graph, m->backend, m->sched, gf);
        ggml_backend_tensor_get(lgt, logits, 0, logits_bytes);
    }""")
    path.write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("qwen3_lm", type=Path)
    args = parser.parse_args()
    instrument(args.qwen3_lm)
