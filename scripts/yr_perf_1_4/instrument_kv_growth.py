"""Separate the physical KV reservation from the frozen generation limits."""

import argparse
import hashlib
from pathlib import Path

from instrument_ar import replace_once

PINS = {
    "qwen3-lm.h": "3bda8609b75d739969b5f8f7af2745e0062ce4d33ba014e7d264524c7a65c3c7",
    "generate.h": "fbf6c9e43ff2d507a2ec46cefd0360f3227de3cb7f09ae92c4d12e7298fa9a64",
    "pipeline.h": "20172727bc4bd9ca6435621dcd3519ee2ca218828180bd57fc80a30c45185fc2",
}


def load(source, filename):
    data = (source / filename).read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(data).hexdigest() != PINS[filename]:
        raise ValueError(f"{filename} differs from the pinned source")
    return data.decode("utf-8")


def modify_qwen(text):
    text = replace_once(text, "#pragma once", "#pragma once\n#include <memory>\n#include <utility>")
    return replace_once(text, "// Set the capacity of every set, dropping the sets on a change.", r'''
// Research path: one ROCm set, F16 storage, no CPU staging. Preserve every
// written row and zero the new masked tail before any decoder sees it.
static bool yr14_kv_grow(Qwen3LM * lm, Qw3lmKvCache * kv, int capacity) {
    if (capacity <= kv->cfg.max_seq_len) return true;
    if (kv->n_sets != 1 || kv->type != GGML_TYPE_F16 ||
        std::strcmp(ggml_backend_name(kv->backend), "ROCm0") != 0 ||
        ggml_backend_buffer_is_host(kv->buf)) return false;

    auto next = std::make_unique<Qw3lmKvCache>();
    auto config = kv->cfg;
    config.max_seq_len = capacity;
    qw3lm_kv_init(next.get(), config, kv->backend);
    if (!qw3lm_kv_alloc(next.get(), 1)) {
        qw3lm_kv_free(next.get());
        return false;
    }

    int live = kv->pos[0];
    if (live) {
        for (int layer = 0; layer < config.n_layers; ++layer) {
            for (int which = 0; which < 2; ++which) {
                const ggml_tensor * from = which ? kv->v4[layer] : kv->k4[layer];
                const ggml_tensor * to = which ? next->v4[layer] : next->k4[layer];
                for (int head = 0; head < config.n_kv_heads; ++head) {
                    ggml_tensor src = *from;
                    ggml_tensor dst = *to;
                    src.data = static_cast<char *>(from->data) + head * from->nb[2];
                    dst.data = static_cast<char *>(to->data) + head * to->nb[2];
                    src.ne[1] = dst.ne[1] = live;
                    src.ne[2] = dst.ne[2] = src.ne[3] = dst.ne[3] = 1;
                    src.nb[2] = dst.nb[2] = src.nb[3] = dst.nb[3] = src.nb[1] * live;
                    ggml_backend_tensor_copy_async(kv->backend, kv->backend, &src, &dst);
                }
            }
        }
        ggml_backend_synchronize(kv->backend);
    }
    next->pos[0] = live;
    next->prompt_bias = std::move(kv->prompt_bias);
    static_graph_release(&lm->batch_graph.graph, lm->sched);
    lm->batch_graph.built = false;
    fprintf(stderr, "[YR14] KV expanded %d -> %d rows, %d live rows preserved on device\n",
            kv->cfg.max_seq_len, capacity, live);
    qw3lm_kv_free(kv);
    *kv = std::move(*next);
    return true;
}

// Set the capacity of every set, dropping the sets on a change.'''.lstrip("\n"))


def modify_generate(text):
    text = replace_once(text, "const Yue2HarmonyPlan * harmony    = nullptr) {",
        "const Yue2HarmonyPlan * harmony    = nullptr,\n"
        "                          int logical_context = 0) {")
    text = replace_once(text, "    const int context = kv->cfg.max_seq_len;",
        "    const int context = logical_context ? logical_context : kv->cfg.max_seq_len;")
    return replace_once(text,
        "        qw3lm_forward_batch(lm, kv, tokens.data(), kv_sets.data(), N, batched.data(), row0, rows);",
        """        if (logical_context && kv->pos[0] >= kv->cfg.max_seq_len &&
            !yr14_kv_grow(lm, kv, std::min(context, 2 * kv->cfg.max_seq_len))) {
            fprintf(stderr, "[YR14] Unable to grow Semantic AR KV\\n");
            return false;
        }
        qw3lm_forward_batch(lm, kv, tokens.data(), kv_sets.data(), N, batched.data(), row0, rows);""")


def modify_pipeline(text):
    text = replace_once(text, "#pragma once", "#pragma once\n#include <cstdlib>")
    text = replace_once(text, "    std::vector<Yue2Generation> codes(B);",
        "    std::vector<Yue2Generation> codes(B);\n    int yr14_logical_kv_context = 0;")
    text = replace_once(text,
        "        pipeline_kv_capacity(p, need);\n        Yue2PromptMask lyric_mask;",
        """        const char * initial = std::getenv("YR14_KV_INITIAL_ROWS");
        if (initial) {
            const int requested = std::atoi(initial);
            if (B != 1 || guidance != 1.0f || resume || r.lyric_schedule.on ||
                requested < 1024 || requested > 16384 || requested % 256 != 0 ||
                std::strcmp(ggml_backend_name(p->kv.backend), "ROCm0") != 0) {
                fprintf(stderr, "[YR14] KV growth experiment requires one unconstrained ROCm0 sequence\\n");
                return false;
            }
            yr14_logical_kv_context = std::min(p->context, (int) GGML_PAD(need, 256));
            const int prefix_room = (int) GGML_PAD((int) prefixes[0].size() + 1, 256);
            const int start = std::min(yr14_logical_kv_context, std::max(requested, prefix_room));
            pipeline_kv_capacity(p, start);
            fprintf(stderr, "[YR14] KV initial capacity=%d, logical context=%d, requested budget=%d\\n",
                    p->kv.cfg.max_seq_len, yr14_logical_kv_context, semantic.max_tokens);
        } else {
            pipeline_kv_capacity(p, need);
        }
        Yue2PromptMask lyric_mask;""")
    text = replace_once(text, "                           resume ? &carried : nullptr)) {",
        "                           resume ? &carried : nullptr, nullptr, yr14_logical_kv_context)) {")
    text = replace_once(text, "    const int context = p->kv.cfg.max_seq_len;",
        "    const int context = yr14_logical_kv_context ? yr14_logical_kv_context : p->kv.cfg.max_seq_len;")
    return replace_once(text,
        "    // A generated song spanning several chunks has its first one sealed while",
        """    if (yr14_logical_kv_context) {
        const int frames = std::min(chunk_sizes[0], (int) codes[0].tokens.size());
        const int needed = (int) prefixes[0].size() + 2 * frames + 3;
        if (!yr14_kv_grow(lm, &p->kv, std::min(context, (int) GGML_PAD(needed, 256)))) return false;
    }

    // A generated song spanning several chunks has its first one sealed while""")


def make_fixed_fixture(path, destination):
    data = path.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(data).hexdigest() != "276202041efbaec7a170da7de12176fa84cffb94eb90febb506db451ab9d9646":
        raise ValueError("Fixed replay fixture differs from pinned research source")
    text = data.decode("utf-8")
    text = replace_once(text, 'require(mode == "ar" || mode == "nar", "Unknown mode");',
                        'require(mode == "ar", "Fixed KV growth requires AR mode");')
    text = replace_once(text, "        constexpr int prefix_size = 132;",
                        "        constexpr int prefix_size = 252;")
    text = replace_once(text, "        cfg.max_seq_len = 4096;",
                        '        const bool grow = std::getenv("YR14_FIXED_KV_GROW") != nullptr;\n'
                        "        cfg.max_seq_len = grow ? 256 : 4096;")
    text = replace_once(text, "                Timer wall;",
                        """                if (grow && kv.pos[0] >= kv.cfg.max_seq_len) {
                    require(yr14_kv_grow(&lm, &kv, 512), "KV migration failed");
                }
                Timer wall;""")
    destination.write_text(text, encoding="utf-8", newline="\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--fixture", nargs=2, type=Path)
    args = parser.parse_args()
    src = args.source / "src"
    edits = {"qwen3-lm.h": modify_qwen, "generate.h": modify_generate, "pipeline.h": modify_pipeline}
    rewritten = {filename: edit(load(src, filename)) for filename, edit in edits.items()}
    if args.fixture:
        make_fixed_fixture(*args.fixture)
    for filename, content in rewritten.items():
        (src / filename).write_text(content, encoding="utf-8", newline="\n")
