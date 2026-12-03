"""Independently validate the captured fixed-input AR and NAR workloads."""
import argparse
from array import array
import csv
import ctypes
import hashlib
import json
import math
from pathlib import Path
from statistics import median


class Violation(ValueError):
    pass


def require(condition, code):
    if not condition:
        raise Violation(code)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(line for line in stream if not line.startswith("HIP Library Path:")))


def digest(path):
    require(path.is_file(), "E_MISSING_OUTPUT")
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def bundle_digest(paths):
    h = hashlib.sha256()
    for name, value in sorted(paths.items()):
        h.update(name.encode("utf-8"))
        h.update(bytes.fromhex(value))
    return h.hexdigest()


def timing(ms):
    require(ms and all(math.isfinite(x) and x > 0 for x in ms), "E_HOST_WALL")
    return {"p50_ms": median(ms), "p95_ms": sorted(ms)[math.ceil(0.95 * len(ms)) - 1],
            "sum_ms": math.fsum(ms), "samples": len(ms)}


def device_log(path):
    log = path.read_text(encoding="utf-8", errors="replace")
    require("gfx1151 (0x1151)" in log and "8060S" in log, "E_DEVICE")
    require("[Load] LM backend: ROCm0" in log and "[Load] Self-test on ROCm0: ok" in log, "E_BACKEND")
    require("[LM-Config] 28L, H=2048" in log, "E_TRANSFORMER_LAYERS")
    return log


def checked_payload(folder, name, count):
    path = folder / name
    fingerprint = digest(path)
    require(path.stat().st_size == count, "E_PAYLOAD_SIZE")
    return fingerprint


def ar(path):
    device_log(path.with_suffix(".log"))
    rows = read_csv(path.with_suffix(".csv"))
    require([int(row["token"]) for row in rows] == list(range(96)), "E_DECODE_COUNT")
    require([int(row["context"]) for row in rows] == list(range(133, 229)), "E_CONTEXT")
    require(all(row["direct"] == "1" for row in rows), "E_BACKEND")
    require([int(row["warmed"]) for row in rows] == [0] * 8 + [1] * 88, "E_WARMUP")
    require(len({(r["nodes"], r["cont_nodes"]) for r in rows}) == 1, "E_GRAPH_TOPOLOGY")
    names = {"prefill.bin": 32769 * 4}
    names.update({f"logits-{i}.bin": 32769 * 4 for i in range(96)})
    names.update({f"kv-{i}-{k}.bin": 228 * 128 * 8 * 2 for i in range(28) for k in range(2)})
    payloads = {name: checked_payload(path, name, size) for name, size in names.items()}
    return {
        "nodes": int(rows[0]["nodes"]),
        "cont_nodes": int(rows[0]["cont_nodes"]),
        "timing": timing([float(r["wall_ms"]) for r in rows if r["warmed"] == "1"]),
        "output_bundle_sha256": bundle_digest(payloads),
        "payloads": payloads,
    }


def stage_times(rows):
    evaluations = [int(row["evaluation"]) for row in rows]
    require(evaluations == list(range(64)), "E_VELOCITY_COUNT")
    require([int(row["step"]) for row in rows] == [i // 2 for i in range(64)], "E_MIDPOINT_STEPS")
    require([float(row["t"]) for row in rows] == [1 - i / 64 for i in range(64)], "E_MIDPOINT_TIME")
    require(all(int(row["latent_frames"]) == 1872 and int(row["prefix_frames"]) == 132 for row in rows),
            "E_NAR_SHAPE")
    require(all(int(row["unsupported_ops"]) == 0 for row in rows), "E_BACKEND")
    return timing([float(row["wall_ms"]) for row in rows])


def read_state(path):
    result = array("f")
    result.frombytes(path.read_bytes())
    require(len(result) == 1872 * 64 and all(map(math.isfinite, result)), "E_NAR_STATE")
    return result


def validate_noise(values):
    seed = 1321872
    for actual in values:
        seed = (seed * 1664525 + 1013904223) & 0xFFFFFFFF
        require(actual == ((seed >> 16) - 32768) / 16384, "E_NAR_NOISE")


def nar(path):
    log = device_log(path.with_suffix(".log"))
    result = stage_times(read_csv(path.with_suffix(".csv")))
    require("[NAR] Loaded: 28 layers, latent_dim=64" in log and
            "midpoint_steps=32 evaluations=64 " in log, "E_NAR_COMPLETION")
    files = {"prefill.bin": checked_payload(path, "prefill.bin", 32769 * 4),
             "noise.bin": checked_payload(path, "noise.bin", 1872 * 64 * 4)}
    state = read_state(path / "noise.bin")
    validate_noise(state)
    f32 = ctypes.c_float
    for step in range(32):
        first = f"velocity-{step * 2}.bin"
        second = f"velocity-{step * 2 + 1}.bin"
        next_state = f"state-{step}.bin"
        for filename in (first, second, next_state):
            files[filename] = checked_payload(path, filename, 1872 * 64 * 4)
        read_state(path / first)
        velocity = read_state(path / second)
        observed = read_state(path / next_state)
        require(all(f32(a - f32(b / 32).value).value == c
                    for a, b, c in zip(state, velocity, observed, strict=True)), "E_MIDPOINT_STATE")
        state = observed
    return {"timing": result, "output_bundle_sha256": bundle_digest(files), "payloads": files}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("ar", "nar"))
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--require-match", action="store_true")
    args = parser.parse_args()
    try:
        audit = ar if args.mode == "ar" else nar
        results = {p.name: audit(p) for p in args.paths}
        first = next(iter(results.values()))
        for result in results.values():
            payloads = result.pop("payloads")
            if result is first:
                reference = payloads
            result["different_payloads_vs_first"] = [name for name, h in payloads.items() if h != reference[name]]
            require(not args.require_match or not result["different_payloads_vs_first"], "E_PAYLOAD_MISMATCH")
        print(json.dumps(results, indent=2, allow_nan=False))
    except (Violation, OSError, KeyError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
