"""Summarize native KV capacity, roofline, and VAE controls."""
import argparse
import json
from collections import defaultdict
from pathlib import Path
import statistics
import struct

from scripts.yr_perf_1_4.audit_song import file_sha256, require
from scripts.yr_perf_1_4.summarize_controls import csv_rows, p95


def capacity(work, directory):
    published = []
    folder = work / directory
    for name in ("5632_before", "18944_change", "5632_restore"):
        log = folder / (name + ".csv")
        rows = csv_rows(log)
        require([int(row["context"]) for row in rows] == list(range(903, 2776)), "capacity workload")
        require(all(row["direct"] == "1" for row in rows), "capacity GPU route")
        require({int(row["capacity"]) for row in rows} == {int(name.split("_")[0])}, "capacity switch")
        wall = [float(row["wall_ms"]) for row in rows]
        published.append({"arm": name, "tokens": len(rows),
                          "shape_misses": sum(row["shape_match"] == "0" for row in rows),
                          "wall_seconds": sum(wall) / 1000,
                          "p50_ms": statistics.median(wall), "p95_ms": p95(wall),
                          "trace_sha256": file_sha256(log)})
    return published


def roofline(work):
    path = work / "roofline-bandwidth.csv"
    bandwidth = defaultdict(list)
    for row in csv_rows(path):
        require(row["verified_words"] == row["expected_words"], "bandwidth correctness")
        if int(row["workset_bytes"]) == 4 * 1024**3:
            bandwidth[row["case"]].append(float(row["logical_bytes"]) / float(row["main_ms"]) / 1e6)
    matrix = defaultdict(list)
    path_mat = work / "roofline-matrix.csv"
    for row in csv_rows(path_mat):
        require(row["hipblas_status"] == "0" and row["verified"] == row["expected"], "matrix correctness")
        shape = [int(row[dim]) for dim in ("m", "n", "k")]
        matrix[(row["precision"], *shape)].append(2 * shape[0] * shape[1] * shape[2] /
                                                  float(row["wall_ms"]) / 1e9)
    return {"working_set_bytes": 4 * 1024**3,
            "logical_gb_per_sec": {case: statistics.median(samples) for case, samples in bandwidth.items()},
            "matrix_wall_tops_by_shape": [
                {"precision": key[0], "m": key[1], "n": key[2], "k": key[3],
                 "samples": len(samples), "logical_tops": statistics.median(samples)}
                for key, samples in matrix.items()],
            "bandwidth_trace_sha256": file_sha256(path), "matrix_trace_sha256": file_sha256(path_mat)}


def read_float_wave_frames(path):
    file_size = path.stat().st_size
    with path.open("rb") as stream:
        riff, payload, kind = struct.unpack("<4sI4s", stream.read(12))
        require(riff == b"RIFF" and kind == b"WAVE" and payload + 8 == file_size, "float WAV RIFF")
        fmt = None
        data = None
        while stream.tell() < file_size:
            chunk, size = struct.unpack("<4sI", stream.read(8))
            end = stream.tell() + size + size % 2
            require(end <= file_size, "float WAV chunk length")
            if chunk == b"fmt ":
                require(size >= 16 and fmt is None, "float WAV format chunk")
                fmt = struct.unpack("<HHIIHH", stream.read(16))
            if chunk == b"data":
                require(data is None, "duplicate WAV data")
                data = size
            stream.seek(end)
    require(fmt == (3, 2, 48000, 384000, 8, 32), "expected stereo IEEE F32 WAV")
    require(data is not None and data > 0 and data % 8 == 0, "float WAV data")
    return data // 8

def vae(work):
    results = []
    for tag in ("vae-4500", "vae-4500-restore"):
        raw = work / (tag + ".csv")
        rows = csv_rows(raw)
        require(len(rows) == 2, "VAE repeat count")
        wavs = sorted((work / tag).glob("*.wav"))
        require(len(wavs) == 2 and all(read_float_wave_frames(wav) == 8639936 for wav in wavs), "VAE WAVs")
        require(all(int(row["output_frames"]) == 8639936 for row in rows), "VAE frame claim")
        results.append({"arm": tag, "metrics": rows, "wav_sha256": [file_sha256(wav) for wav in wavs],
                        "trace_sha256": file_sha256(raw)})
    exits = (work / "supporting-exits.txt").read_text(encoding="utf-8-sig").splitlines()
    require("vae7501 exit=3" in exits and "vae4500_restore exit=0" in exits, "VAE rejection or recovery")
    return {"arm_results": results, "over_cap_exit": 3,
            "over_cap_log_sha256": file_sha256(work / "vae-7501.log")}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    for name, collect in (("YR14_02_KV_CAPACITY_CONTROL", lambda work: capacity(work, "native-ar-capacity")),
                          ("YR14_07_ROOFLINE_NATIVE_CONTROL", roofline),
                          ("YR14_08_VAE_FIXED_REPLAY", vae)):
        (args.out / (name + ".json")).write_text(
            json.dumps(collect(args.work), indent=2) + "\n", encoding="utf-8")
    if (args.work / "wsl-capacity-worker-exit.txt").is_file():
        data = capacity(args.work, "wsl-ar-capacity")
        (args.out / "YR14_02_WSL_KV_CAPACITY_CONTROL.json").write_text(
            json.dumps(data, indent=2) + "\n", encoding="utf-8")
