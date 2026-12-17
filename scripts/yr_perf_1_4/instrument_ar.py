"""Instrument only a disposable checkout of the pinned YuE2 engine."""
import argparse
import hashlib
from pathlib import Path

GENERATE_SHA256 = "fbf6c9e43ff2d507a2ec46cefd0360f3227de3cb7f09ae92c4d12e7298fa9a64"


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError("Source anchor is absent or ambiguous")
    return text.replace(old, new, 1)


def instrument(path):
    source = path.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(source).hexdigest() != GENERATE_SHA256:
        raise ValueError("generate.h differs from the pinned engine")
    text = source.decode("utf-8")
    text = replace_once(text, "#pragma once\n", "#pragma once\n#include <cstdlib>\n#include <fstream>\n")
    text = replace_once(text, "    Timer prefill_timer;",
        """    const char *trace_path = phase == YUE2_PHASE_SEMANTIC ? std::getenv("YR14_AR_TRACE") : nullptr;
    const char *force_path = phase == YUE2_PHASE_SEMANTIC ? std::getenv("YR14_AR_TEACHER") : nullptr;
    if ((trace_path || force_path) && (B != 1 || guided || carried_n || mask)) {
        fprintf(stderr, "[YR14] Expected one sequence, CFG=1, and no carried stream or prompt bias\\n");
        return false;
    }
    std::vector<int> teacher;
    if (force_path) {
        std::ifstream stream(force_path);
        int id;
        while (stream >> id) {
            if (id < row0 || id >= row0 + rows || id == end || teacher.size() >= (size_t) s.max_tokens) {
                return false;
            }
            teacher.push_back(id);
        }
        if (!stream.eof() || teacher.empty() || teacher.size() >= (size_t) s.max_tokens) {
            return false;
        }
        teacher.push_back(end);
    }
    struct TraceRow {
        int position;
        int padded;
        bool rebuilt;
        bool direct;
        double sampler_ms;
        double forward_ms;
    };
    std::vector<TraceRow> trace;
    if (trace_path) {
        trace.reserve((size_t) s.max_tokens + 1);
    }
    Timer prefill_timer;""")
    text = replace_once(text, "        bool pending = false;",
        """        Timer sampling_timer;
        bool pending = false;""")
    text = replace_once(text,
        """                yue2_distribution(logits, s, g.tokens, step, phase, candidates);
                int token = yue2_draw(candidates, seed + i, step);""",
        """                int token;
                if (force_path) {
                    if ((size_t) step >= teacher.size()) return false;
                    token = teacher[(size_t) step];
                } else {
                    yue2_distribution(logits, s, g.tokens, step, phase, candidates);
                    token = yue2_draw(candidates, seed + i, step);
                }""")
    text = replace_once(text, "        if (!pending) {",
        """        const double sampling_ms = sampling_timer.ms();
        if (!pending) {""")
    text = replace_once(text,
        "        qw3lm_forward_batch(lm, kv, tokens.data(), kv_sets.data(), N, batched.data(), row0, rows);",
        """        const int position = trace_path ? kv->pos[kv_sets[0]] : 0;
        const auto &graph = lm->batch_graph;
        const int padded = std::min((int) GGML_PAD(position + 1, 256), context);
        const bool rebuilt = !graph.built || graph.key_n_kv_pad != padded || graph.key_N != N ||
                             graph.key_s0 != kv_sets[0] || graph.key_row0 != row0 ||
                             graph.key_rows != rows || graph.key_kv != kv->epoch;
        Timer forward_timer;
        qw3lm_forward_batch(lm, kv, tokens.data(), kv_sets.data(), N, batched.data(), row0, rows);
        if (trace_path) {
            trace.push_back({position, graph.key_n_kv_pad, rebuilt, graph.graph.direct,
                             sampling_ms, forward_timer.ms()});
        }""")
    text = replace_once(text, "    kv->prompt_bias.clear();\n    size_t total",
        """    if (trace_path) {
        std::ofstream stream(trace_path);
        stream << "position,padded,rebuilt,direct,sampler_ms,forward_ms\\n";
        for (const auto &row : trace) {
            stream << row.position << ',' << row.padded << ',' << row.rebuilt << ',' << row.direct << ','
                   << row.sampler_ms << ',' << row.forward_ms << '\\n';
        }
        stream.close();
        if (!stream) return false;
    }
    kv->prompt_bias.clear();
    size_t total""")
    path.write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", type=Path)
    args = parser.parse_args()
    instrument(args.engine / "src" / "generate.h")
