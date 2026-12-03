"""Model logical decode weight traffic and inventory historical NAR projection shapes."""
import argparse
from collections import Counter
import csv
import math
from pathlib import Path
import re
import json

from scripts.yr_perf_1_0.gguf_inventory import inventory

PROJECTIONS = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
               "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")
NORM = ("input_layernorm", "post_attention_layernorm", "self_attn.q_norm", "self_attn.k_norm")


def tensor_bytes(shape, kind):
    count = math.prod(shape)
    if kind == 8:
        if shape[0] % 32:
            raise ValueError("Q8_0 row violates block alignment")
        return (count // 32) * 34
    return count * {0: 4, 1: 2, 30: 2}[kind]


def model(path):
    contents = inventory(path)
    by_name = {t["name"]: t for t in contents["tensors"]}
    layer_names = sorted({int(match[1]) for name in by_name
                          if (match := re.fullmatch(r"model.layers.(\d+).input_layernorm.weight", name))})
    if layer_names != list(range(28)):
        raise ValueError("Unexpected AR layer set")

    def info(name):
        tensor = by_name[name]
        shape, kind = tensor["shape_ggml_order"], tensor["ggml_type"]
        return {"shape_ggml_order": shape, "ggml_type": kind, "logical_weight_bytes": tensor_bytes(shape, kind)}

    layers = []
    for idx in layer_names:
        layers.append({"layer": idx, "tensors": {name: info(f"model.layers.{idx}.{name}.weight")
                                                for name in PROJECTIONS + NORM}})
    head = by_name["lm_head.weight"]
    embedding = by_name["model.embed_tokens.weight"]
    norm = info("model.norm.weight")["logical_weight_bytes"]
    projected_ops = 2 * sum(math.prod(layer["tensors"][name]["shape_ggml_order"])
                           for layer in layers for name in PROJECTIONS)
    layer_bytes = sum(t["logical_weight_bytes"] for layer in layers for t in layer["tensors"].values())
    result = {
        "weight_file_bytes": contents["input_bytes"],
        "tokenizer_metadata_sha256": contents["tokenizer_metadata_sha256"],
        "weight_traffic_scope": "unique logical weight rows per token without assuming DRAM misses; projections and norms",
        "excluded_traffic": ["F32 intermediates and copies", "Q8_1 activation writes/reads",
                             "KV traffic, attention math and temporary workspace", "dispatch and graph overhead"],
        "per_layer": layers,
        "phases": {},
    }
    for phase, start, rows in (("abc", 0, 151849), ("semantic", 151852, 32769)):
        k = head["shape_ggml_order"][0]
        head_bytes = tensor_bytes((k, rows), head["ggml_type"])
        embed = tensor_bytes((embedding["shape_ggml_order"][0], 1), embedding["ggml_type"])
        logical = layer_bytes + head_bytes + norm + embed
        ops = projected_ops + 2 * k * rows
        result["phases"][phase] = {
            "head_first_row": start, "head_rows": rows, "head_weight_bytes": head_bytes,
            "unique_logical_weight_bytes_per_token": logical,
            "matrix_ops_per_token": ops, "matrix_ops_per_logical_weight_byte": ops / logical,
        }
    return result


def nar_shapes(path):
    counts = Counter()
    with path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["graph_output"] != "nar_velocity" or row["route"] not in {"MMQ", "BLAS"}:
                continue
            m, n, k = (int(row[key]) for key in ("out_ne0", "out_ne1", "a_ne0"))
            if not all((m, n, k)):
                continue
            key = (row["slot"], row["route"], row["a_type"], row["b_type"], m, n, k)
            counts[key] += 1
    for (slot, route, a, b, m, n, k), count in sorted(counts.items()):
        a_kind = {"q8_0": 8, "bf16": 30, "f16": 1, "f32": 0}[a]
        b_kind = {"bf16": 30, "f16": 1, "f32": 0}[b]
        logical_bytes = tensor_bytes((k, m), a_kind) + tensor_bytes((k, n), b_kind) + 4 * m * n
        yield (slot, route, a, b, m, n, k, count, 2 * m * n * k, logical_bytes,
               2 * m * n * k / logical_bytes)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("bf16", type=Path)
    ap.add_argument("q8", type=Path)
    ap.add_argument("operator_csv", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    data = {"BF16": model(args.bf16), "Q8_0": model(args.q8)}
    (args.output / "W12_01_TRANSFORMER_WEIGHT_TRAFFIC.json").write_text(
        json.dumps(data, indent=2) + "\n", encoding="utf-8", newline="\n")
    with (args.output / "W12_01_NAR_OPERATOR_ROOFLINE.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(("historical_slot", "route", "weight_dtype", "src1_dtype", "m", "n", "k",
                         "historical_dispatch_groups", "matrix_ops", "logical_tensor_bytes", "ops_per_byte"))
        writer.writerows(nar_shapes(args.operator_csv))


if __name__ == "__main__":
    main()
