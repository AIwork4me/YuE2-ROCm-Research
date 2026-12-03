"""Read GGUF v3 tensor descriptors without loading weights or printing tokenizer text."""

import argparse
import hashlib
import json
import struct
from collections import Counter
from pathlib import Path


SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f",
           7: "?", 10: "Q", 11: "q", 12: "d"}
METADATA_KEYS = {
    "general.architecture", "general.name", "general.file_type",
    "general.quantization_version", "general.alignment", "tokenizer.ggml.model",
    "tokenizer.ggml.pre", "tokenizer.ggml.bos_token_id", "tokenizer.ggml.eos_token_id",
}


class Reader:
    def __init__(self, file):
        self.file = file
        self.tokenizer = hashlib.sha256()
        self.record_tokenizer = False

    def read(self, size):
        data = self.file.read(size)
        if len(data) != size:
            raise ValueError("truncated GGUF header")
        if self.record_tokenizer:
            self.tokenizer.update(data)
        return data

    def scalar(self, fmt):
        return struct.unpack("<" + fmt, self.read(struct.calcsize("<" + fmt)))[0]

    def string(self):
        length = self.scalar("Q")
        if length > 16 * 1024 * 1024:
            raise ValueError(f"oversized GGUF header string: {length}")
        return self.read(length).decode("utf-8")

    def value(self, kind):
        if kind in SCALARS:
            return self.scalar(SCALARS[kind])
        if kind == 8:
            return self.string()
        if kind != 9:
            raise ValueError(f"unrecognized GGUF metadata type: {kind}")
        element_type, length = self.scalar("I"), self.scalar("Q")
        if element_type == 9 or length > 4_000_000:
            raise ValueError("unsupported nested or oversized metadata array")
        for _ in range(length):
            self.value(element_type)
        return {"array_length": length, "element_type": element_type}


def inventory(path):
    with path.open("rb") as file:
        r = Reader(file)
        if r.read(4) != b"GGUF" or r.scalar("I") != 3:
            raise ValueError("expected little-endian GGUF v3")
        tensors, keys = r.scalar("Q"), r.scalar("Q")
        if tensors > 100_000 or keys > 100_000:
            raise ValueError("oversized GGUF header")
        metadata, descriptors = {}, []
        tokenizer_fields = 0
        for _ in range(keys):
            key = r.string()
            r.record_tokenizer = key.startswith("tokenizer.")
            if r.record_tokenizer:
                tokenizer_fields += 1
                key_bytes = key.encode("utf-8")
                r.tokenizer.update(struct.pack("<Q", len(key_bytes)) + key_bytes)
            value = r.value(r.scalar("I"))
            r.record_tokenizer = False
            if key in METADATA_KEYS or key.startswith(("yue2.", "vae.")):
                if not isinstance(value, str) or key in METADATA_KEYS:
                    metadata[key] = value
        for _ in range(tensors):
            name, rank = r.string(), r.scalar("I")
            if rank == 0 or rank > 4:
                raise ValueError(f"invalid tensor rank: {rank}")
            shape = [r.scalar("Q") for _ in range(rank)]
            kind, offset = r.scalar("I"), r.scalar("Q")
            descriptors.append({"name": name, "shape_ggml_order": shape, "ggml_type": kind, "offset": offset})
        result = {
            "input_bytes": path.stat().st_size,
            "header_bytes": file.tell(),
            "metadata": metadata,
            "type_counts": dict(sorted(Counter(t["ggml_type"] for t in descriptors).items())),
            "tensors": descriptors,
        }
        if tokenizer_fields:
            result["tokenizer_metadata_sha256"] = r.tokenizer.hexdigest()
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gguf", type=Path)
    args = parser.parse_args()
    print(json.dumps(inventory(args.gguf), indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
