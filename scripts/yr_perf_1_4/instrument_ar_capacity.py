"""Adapt the inherited synthetic replay to vary only KV capacity."""
import argparse
import hashlib
from pathlib import Path

from instrument_ar import replace_once

REPLAY_SHA256 = "97e85e062cf902930e6eeaa91d7fec260ddb9e1be8424b4e13c760623f149b94"


def prepare(source, destination):
    content = source.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(content).hexdigest() != REPLAY_SHA256:
        raise ValueError("Historical replay source differs from its frozen input")
    text = content.decode("utf-8")
    text = replace_once(text, '    const bool stream = argc == 4 && !std::strcmp(argv[3], "stream4500");',
        "    const bool stream = argc == 4;")
    text = replace_once(text, '        std::fprintf(stderr, "Usage: ar_context_scaling backbone.gguf 1|2 [stream4500]\\n");',
        '        std::fprintf(stderr, "Usage: ar_context_capacity backbone.gguf 1|2 capacity\\n");')
    text = replace_once(text, "    const int capacity = stream ? 5632 : 4608;",
        "    if (!stream) return 2;\n    const int capacity = std::atoi(argv[3]);\n"
        "    if (capacity < 3072 || capacity % 256 != 0) return 2;")
    text = replace_once(text, "        for (int i = 0; i < 4500; ++i) {",
        "        for (int i = 0; i < 1873; ++i) {")
    destination.write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    prepare(args.replay, args.out)
