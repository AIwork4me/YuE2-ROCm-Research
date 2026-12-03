"""Summarize matched AR and fixed NAR diagnostics from private receipts."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics

from scripts.yr_perf_1_4.audit_song import file_sha256, require


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(line for line in stream if not line.startswith("HIP Library Path:")))


def p95(values):
    return sorted(values)[math.ceil(0.95 * len(values)) - 1]


def ar_rows(work):
    for name, directory, attempt in (("Windows Native HIP", "native-ar", 1),
                                     ("WSL2", "wsl-ar", 1), ("WSL2", "wsl-ar-retry", 2)):
        for arm in ("natural", "teacher", "natural_graph_off", "natural_restore"):
            folder = work / directory / arm
            summary = folder / "exit.txt"
            if not summary.exists() or not summary.stat().st_size:
                continue
            result = json.loads(summary.read_text(encoding="utf-8-sig"))
            row = {"environment": name, "arm": arm, "attempt": attempt,
                   "process_seconds": result["process_seconds"],
                   "return_code": result["return_code"]}
            if result["return_code"]:
                yield dict(row, status="FAILED")
                continue
            trace = csv_rows(folder / "ar.csv")
            contexts = [int(r["position"]) for r in trace]
            require(contexts == list(range(902, 2775)), "Unexpected semantic trajectory")
            require(all(int(r["padded"]) >= int(r["position"]) + 1 for r in trace),
                    "Invalid padded context")
            times = [float(r["forward_ms"]) for r in trace]
            rebuild = [float(r["forward_ms"]) for r in trace if r["rebuilt"] == "1"]
            textural = [float(r["sampler_ms"]) for r in trace]
            require(all(math.isfinite(ms) and ms >= 0 for ms in times + textural), "Invalid timing")
            require(result["hashes"]["ar.csv"] == file_sha256(folder / "ar.csv"), "AR trace hash")
            yield dict(row, status="OBSERVED", forwards=len(trace), graph_rebuilds=len(rebuild),
                       graph_rebuild_step_wall_seconds=sum(rebuild) / 1000,
                       ggml_direct_forwards=sum(r["direct"] == "1" for r in trace),
                       forward_wall_seconds=sum(times) / 1000,
                       forward_p50_ms=statistics.median(times), forward_p95_ms=p95(times),
                       sampling_wall_seconds=sum(textural) / 1000,
                       abc_sha256=result["hashes"]["score.abc"],
                       semantic_sha256=result["hashes"]["tokens.csv"],
                       wav_sha256=result["hashes"]["song.wav"],
                       trace_sha256=result["hashes"]["ar.csv"])


def nar_rows(work):
    base = work / "native-nar"
    for trace in sorted(base.glob("*.csv")):
        label = trace.stem
        frame_string, arm = label.split("_", 1)
        frames = int(frame_string)
        finished = work / "native-nar-exits.txt"
        if not finished.exists() or f"{label} exit=" not in finished.read_text(encoding="utf-8-sig"):
            continue
        if f"{label} exit=0" not in finished.read_text(encoding="utf-8-sig"):
            yield {"frames": frames, "arm": arm, "status": "FAILED"}
            continue
        rows = csv_rows(trace)
        require([int(r["evaluation"]) for r in rows] == list(range(64)), "Velocity count")
        require([int(r["step"]) for r in rows] == [i // 2 for i in range(64)], "Step sequence")
        require(all(int(r["latent_frames"]) == frames and int(r["prefix_frames"]) == 132 for r in rows),
                "Unexpected NAR shape")
        unsupported = sum(int(r["unsupported_ops"]) for r in rows)
        require(unsupported == 0, "NAR unsupported or CPU placement")
        times = [float(r["wall_ms"]) for r in rows]
        require(all(math.isfinite(ms) and ms > 0 for ms in times), "Invalid elapsed time")
        folder = base / label
        names = ["noise.bin", "prefill.bin"] + [f"state-{i}.bin" for i in range(32)] + [
            f"velocity-{i}.bin" for i in range(64)]
        require(all((folder / n).stat().st_size == frames * 64 * 4 for n in names if n != "prefill.bin"),
                "Incomplete NAR payload")
        digests = "".join(file_sha256(folder / filename) for filename in names)
        yield {"frames": frames, "arm": arm, "status": "OBSERVED", "steps": 32, "velocity_evaluations": 64,
               "prefix_frames": 132, "unsupported_ops": unsupported,
               "wall_seconds": sum(times) / 1000, "p50_ms": statistics.median(times), "p95_ms": p95(times),
               "payload_manifest_sha256": hashlib.sha256(digests.encode("ascii")).hexdigest(),
               "trace_sha256": file_sha256(trace)}


def write(path, rows):
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as stream:
        fields = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    write(args.out / "YR14_02_CAUSAL_EXPERIMENT_MATRIX.csv", list(ar_rows(args.work)))
    write(args.out / "YR14_06_NAR_OPTIMIZATION_SCOREBOARD.csv", list(nar_rows(args.work)))
