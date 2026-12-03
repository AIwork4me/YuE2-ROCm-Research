"""Summarize fixed-workload raw CSV, retaining timing and context boundaries."""

import argparse
import csv
import json
import math
import statistics
from pathlib import Path


def latency(rows):
    values = sorted(float(row["wall_ms"]) for row in rows)
    if not values or any(not math.isfinite(value) or value < 0 for value in values):
        raise ValueError("Missing or invalid host timing")
    return {"samples": len(values), "p50_ms": statistics.median(values),
            "p95_ms": values[math.ceil(0.95 * len(values)) - 1]}


def read_rows(path):
    with path.open(encoding="utf-8-sig") as stream:
        return list(csv.DictReader(line for line in stream if not line.startswith("HIP Library Path:")))


def summarize(path):
    rows = read_rows(path)
    if not rows or any(row["direct"] != "1" for row in rows):
        raise ValueError("The fixed workload did not use the direct backend path")
    if "token" in rows[0]:
        if [int(row["token"]) for row in rows] != list(range(4500)):
            raise ValueError("Expected all 4500 ordered decode calls")
        if [int(row["context"]) for row in rows] != list(range(903, 5403)):
            raise ValueError("Unexpected context trajectory")
        hits = [row for row in rows if row["shape_match"] == "1"]
        misses = [row for row in rows if row["shape_match"] == "0"]
        return {
            "scope": "FIXED_WORKLOAD", "overall": latency(rows), "shape_hits": latency(hits),
            "shape_misses": latency(misses), "sum_wall_s": sum(float(r["wall_ms"]) for r in rows) / 1000,
            "natural_length_control": latency(rows[:1873]),
            "natural_length_control_sum_wall_s": sum(float(r["wall_ms"]) for r in rows[:1873]) / 1000,
        }

    expected = {128, 255, 256, 257, 511, 512, 513, 768, 1023, 1024, 1025,
                1536, 2047, 2048, 2049, 3072, 4096, 4500}
    contexts = {}
    for row in rows:
        contexts.setdefault(int(row["context"]), []).append(row)
    if contexts.keys() != expected:
        raise ValueError("Missing context in sweep")
    result = []
    for context, group in sorted(contexts.items()):
        if [int(row["repetition"]) for row in group] != list(range(13)):
            raise ValueError(f"Missing call at context {context}")
        result.append({"context": context, "padded": int(group[0]["padded"]),
                       "branches": int(group[0]["branches"]), "capacity": int(group[0]["capacity"]),
                       "shape_match_first_call": bool(int(group[0]["shape_match"])),
                       "first_call_ms": float(group[0]["wall_ms"]),
                       "max_repeated_logit_delta": max(float(row["max_abs_delta"]) for row in group),
                       **latency(group[3:])})
    return {"scope": "FIXED_WORKLOAD", "contexts": result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, nargs="+")
    args = parser.parse_args()
    print(json.dumps({path.stem: summarize(path) for path in args.inputs}, indent=2))


if __name__ == "__main__":
    main()
