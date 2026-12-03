"""Export only public measurements from the local Wave 0 and full-context controls."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

from .audit_fixed import digest, read_csv, timing
from .measurement import summarize, validate_suite
from scripts.yr_perf_1_1.compare_vae import read_wave, wave_compare


def write_table(path, rows):
    if not rows:
        raise ValueError(f"Empty results for {path.name}")
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def json_file(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False, ensure_ascii=False) + "\n",
                    encoding="utf-8", newline="\n")


def measurements(local, output):
    source = local / "native-controls-v2"
    for mode, name in (
        ("timing", "W12_00_PROFILING_CONTROL_SAMPLES.csv"),
        ("bandwidth", "W12_01_HARDWARE_BANDWIDTH_SAMPLES.csv"),
    ):
        cases = []
        for process in range(1, 4):
            cases.extend({"process": process, **row} for row in read_csv(source / f"{mode}-{process}.csv"))
        validate_suite(cases, mode)
        write_table(output / name, cases)
        summary = summarize(cases, retain_bad_events=True)
        write_table(output / name.replace("_SAMPLES", "_MATRIX"), summary)

    matrix = []
    for process in range(1, 4):
        path = local / "physical-v2" / f"matrix-{process}.csv"
        matrix.extend({"process": process, **row} for row in read_csv(path))
    if any(int(r["hipblas_status"]) or r["verified"] != r["expected"] for r in matrix):
        raise ValueError("Unvalidated hipBLAS matrix")
    counter = Counter((r["precision"], r["m"], r["n"], r["k"]) for r in matrix)
    if len(counter) != 8 or set(counter.values()) != {60}:
        raise ValueError("Incomplete hipBLAS sample set")
    write_table(output / "W12_01_NATIVE_COMPUTE_MICROBENCH.csv", matrix)
    roof = []
    for precision, m, n, k in sorted(counter):
        rows = [r for r in matrix if (r["precision"], r["m"], r["n"], r["k"]) == (precision, m, n, k)]
        vals = timing([float(r["wall_ms"]) for r in rows])
        roof.append({"precision": precision, "m": int(m), "n": int(n), "k": int(k), **vals,
                     "effective_tops_from_wall_p50": 2 * int(m) * int(n) * int(k) / 1e9 / vals["p50_ms"]})
    return roof


def vae(local, output):
    source = local / "vae-direct-v2"
    historic = local / "vae-525-controls"
    rows = []
    for frames in (525, 750, 1500, 3000, 4500, 7500):
        artifacts = source / f"vae-{frames}"
        runs = read_csv(source / f"vae-{frames}.csv")
        if len(runs) != 2:
            raise ValueError("Missing VAE attempt")
        try:
            line = next(x for x in (source / f"vae-{frames}.log").read_text().splitlines()
                        if x.startswith("admission_frames="))
            info = dict(word.split("=") for word in line.split())
        except StopIteration:
            raise ValueError("Missing VAE admission") from None
        for index, row in enumerate(runs):
            path = artifacts / f"repeat-{index}.wav"
            values = read_wave(path)
            rendered = frames * 1920 - 64
            if len(values) != 2 * rendered or int(row["latent_frames"]) != frames or not any(values):
                raise ValueError("Invalid VAE PCM")
            rows.append({**row, "duration_s": rendered / 48000,
                         "available_phys_before_bytes": info["available_phys_bytes"],
                         "weight_bytes": info["weights_bytes"],
                         "gpu_delta_after_decode_bytes": int(row["gpu_free_before"]) - int(row["gpu_free_after_decode"]),
                         "wav_sha256": digest(path)})
            del values
        if rows[-1]["wav_sha256"] != rows[-2]["wav_sha256"]:
            raise ValueError("VAE repeat mismatch")
    write_table(output / "W12_08_LONG_AUDIO_MEMORY_MATRIX.csv", rows)

    first = source / "vae-525" / "repeat-0.wav"
    pair = lambda a, b: wave_compare(a, b)
    result = {
        "tiled_vs_untiled_default": pair(historic / "tiled.wav", historic / "untiled-a.wav"),
        "runtime_untiled_repeat": pair(historic / "untiled-a.wav", historic / "untiled-b.wav"),
        "direct_vs_runtime_untiled": pair(first, historic / "untiled-a.wav"),
        "direct_vs_cpu_untiled": pair(first, historic / "cpu-reference.wav"),
        "long_latent_scope": "Repeated frozen 525-frame sequence truncated to requested lengths",
        "planned_frame_cap": 7500,
        "oversize_control_frames": 7501,
        "oversize_rejected": "UNSUPPORTED_WORKLOAD" in (source / "vae-7501.log").read_text().strip()
                             and not (source / "vae-7501").exists(),
    }
    json_file(output / "W12_08_FULL_CONTEXT_NUMERICAL_REFERENCE.json", result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("local", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    roof = measurements(args.local, args.output)
    json_file(args.output / "W12_01_MATRIX_THROUGHPUT_SUMMARY.json", roof)
    vae(args.local, args.output)


if __name__ == "__main__":
    main()
