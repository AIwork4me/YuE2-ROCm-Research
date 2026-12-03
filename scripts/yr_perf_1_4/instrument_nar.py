"""Prepare a disposable fixed-input NAR scheduler reuse experiment."""
import argparse
import hashlib
from pathlib import Path

from instrument_ar import replace_once

NAR_SHA256 = "d35f2e1dc82090a7ec4c193eb4319fe86356f1fa6c0473e6d757543b0fe910d1"
FIXTURE_SHA256 = "276202041efbaec7a170da7de12176fa84cffb94eb90febb506db451ab9d9646"


def read_pinned(path, digest):
    data = path.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Unexpected {path.name} input SHA-256")
    return data.decode("utf-8")


def instrument(nar, fixture, output):
    text = read_pinned(nar, NAR_SHA256)
    text = replace_once(text,
        "                         float *              v_out) {",
        "                         float *              v_out,\n"
        "                         bool                 reuse_allocation = false) {")
    text = replace_once(text, """    if (!nar_build_graph(n, kv, T_lat, M, ar_len, kv_set)) {
        return false;
    }

    // Every evaluation allocates the graph before uploading and computing:
    // the topology is identical so the allocation is stable and the backend
    // graph cache stays hot.
    ggml_backend_sched_reset(n->sched);
    if (!ggml_backend_sched_alloc_graph(n->sched, n->graph)) {
        fprintf(stderr, "[NAR] FATAL: graph alloc failed for T_lat=%d\\n", T_lat);
        return false;
    }""", """    // The caller limits reuse to mutually identical evaluations during one solve.
    if (reuse_allocation) {
        if (!n->graph || n->graph_T != T_lat || n->graph_M != M ||
            n->graph_ar != ar_len || n->graph_set != kv_set) return false;
    } else {
        if (!nar_build_graph(n, kv, T_lat, M, ar_len, kv_set)) return false;
        ggml_backend_sched_reset(n->sched);
        if (!ggml_backend_sched_alloc_graph(n->sched, n->graph)) {
            fprintf(stderr, "[NAR] FATAL: graph alloc failed for T_lat=%d\\n", T_lat);
            return false;
        }
    }""")
    fixture_src = read_pinned(fixture, FIXTURE_SHA256)
    fixture_src = replace_once(fixture_src, 'require(argc == 4, "Usage: fixed_graphs.exe backbone.gguf ar|nar new-output-directory");',
        'require(argc == 6, "Usage: nar_fixture backbone.gguf nar new-output-directory frames rebuild|reuse");')
    fixture_src = replace_once(fixture_src, 'mode == "ar" || mode == "nar"', 'mode == "nar"')
    fixture_src = replace_once(fixture_src, "        constexpr int latent_frames = 1872;",
        """        const int latent_frames = std::stoi(argv[4]);
        const std::string allocation = argv[5];
        require(latent_frames >= 512 && latent_frames <= 4500, "Fixture frame count out of range");
        require(allocation == "rebuild" || allocation == "reuse", "Unknown allocation mode");""")
    fixture_src = replace_once(fixture_src, "        cfg.max_seq_len = 4096;",
        "        cfg.max_seq_len = std::max(4096, 256 * ((latent_frames + prefix_size + 257) / 256));\n"
        '        require(cfg.max_seq_len <= lm.cfg.max_seq_len, "KV context exceeds the model");')
    fixture_src = replace_once(fixture_src, "nar_logit_clamped(t), value))", "nar_logit_clamped(t), value,\n"
        '                              allocation == "reuse" && evaluations > 0))')
    output.write_text(fixture_src, encoding="utf-8", newline="\n")
    nar.write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("nar", type=Path)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    instrument(args.nar, args.fixture, args.output)
