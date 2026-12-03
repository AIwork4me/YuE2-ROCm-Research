"""Audit Native stream-ordered I/O and adaptive KV research runs."""

import argparse
import json
from pathlib import Path
import re
import statistics

from scripts.yr_perf_1_4.audit_roster import stage_data
from scripts.yr_perf_1_4.audit_song import read_pcm, file_sha256, require
from scripts.yr_perf_1_4.summarize_controls import csv_rows, p95


def summarize_stream(work):
    fixed = work / "native-ar-sync-fixed"
    files = sorted(p.name for p in (fixed / "baseline").glob("*.bin"))
    require(len(files) == 153, "fixed AR fixture file count")
    reference = [file_sha256(fixed / "baseline" / name) for name in files]
    rows = []
    for arm in ("baseline", "output", "all", "restore"):
        counts = csv_rows(fixed / (arm + ".csv"))
        require(len(counts) == 96 and all(row["direct"] == "1" for row in counts),
                "fixed AR decode count or GPU placement")
        samples = [float(row["wall_ms"]) for row in counts if row["warmed"] == "1"]
        log = (fixed / (arm + ".log")).read_text(encoding="utf-8")
        if arm in ("output", "all"):
            require(f"Semantic AR I/O requested={arm} actual={arm}" in log, "requested I/O path inactive")
        observed = [file_sha256(fixed / arm / name) for name in files]
        row = {"arm": arm, "warmed_samples": len(samples), "p50_ms": statistics.median(samples),
               "p95_ms": p95(samples), "fixed_payloads_bitwise_equal": observed == reference}
        full = work / "native-ar-sync-full" / arm
        if (full / "exit.txt").exists():
            receipt = json.loads((full / "exit.txt").read_text(encoding="utf-8-sig"))
            trace = csv_rows(full / "ar.csv")
            require(len(trace) == 1873 and all(r["direct"] == "1" for r in trace), "real AR forward count")
            row.update(wall_seconds=receipt["process_seconds"], wav_sha256=receipt["hashes"]["song.wav"],
                       semantic_forward_seconds=sum(float(r["forward_ms"]) for r in trace) / 1000)
        rows.append(row)
    return rows


def summarize_growth(work):
    rows = []
    for arm in ("stock", "grow1024", "grow5632", "stock_restore", "grow5632_zh"):
        path = work / "native-kv-growth" / arm
        receipt_file = path / "exit.txt"
        if not receipt_file.exists() or receipt_file.stat().st_size == 0:
            continue
        receipt = json.loads(receipt_file.read_text(encoding="utf-8-sig"))
        log_file = path / "engine.log"
        log = log_file.read_text(encoding="utf-8")
        row = {"arm": arm, "status": "FAILED" if receipt["return_code"] else "OBSERVED",
               "return_code": receipt["return_code"], "process_wall_seconds": receipt["process_seconds"],
               "log_sha256": file_sha256(log_file)}
        if receipt["return_code"]:
            rows.append(row)
            continue
        wave = path / "song.wav"
        frames = read_pcm(wave)
        abc = re.findall(r"^\[AR\] Score song 0: end token at step (\d+)$", log, re.MULTILINE)
        semantic = re.findall(r"^\[AR\] Semantic song 0: end token at step (\d+)$", log, re.MULTILINE)
        require(len(abc) == len(semantic) == 1, "no natural end token")
        require(frames == int(semantic[0]) * 1920 - 64, "KV arm WAV length")
        steps = re.findall(r"^\[NAR\] Step (\d+)/(\d+),", log, re.MULTILINE)
        solve = re.findall(r"^\[NAR\] Solved: T_lat=(\d+), 1 variations, 32 steps \(midpoint, (\d+) evaluations\),",
                           log, re.MULTILINE)
        require(steps == [(str(i), "32") for i in range(1, 33)]
                and solve == [(semantic[0], "64")], "KV arm NAR workload")
        file_hash = file_sha256(wave)
        require(file_hash == receipt["hashes"]["song.wav"], "KV arm waveform identity")
        reservation = re.search(r"^\[YR14\] KV initial capacity=(\d+), logical context=(\d+), requested budget=(\d+)$",
                                log, re.MULTILINE)
        require(bool(reservation) == arm.startswith("grow"), "KV mode was not observed")
        expansions = [dict(from_rows=int(a), to_rows=int(b), preserved_rows=int(c)) for a, b, c in
                      re.findall(r"^\[YR14\] KV expanded (\d+) -> (\d+) rows, (\d+) live rows preserved on device$",
                                 log, re.MULTILINE)]
        row.update(stage_data(log))
        row.update(audio_seconds=frames / 48000, abc_tokens=int(abc[0]),
                   semantic_tokens=int(semantic[0]), wav_sha256=file_hash,
                   ode_steps=32, velocity_evaluations_accepted=64,
                   rtf=receipt["process_seconds"] / (frames / 48000),
                   expansions=expansions)
        if reservation:
            initial, logical, budget = map(int, reservation.groups())
            row.update(initial_physical_rows=initial, logical_rows=logical, semantic_budget=budget,
                       peak_kv_resident_rows=max([initial] + [e["from_rows"] + e["to_rows"] for e in expansions]))
        rows.append(row)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    for name, summarize in (("YR14_03_AR_STREAM_IO_CONTROL", summarize_stream),
                             ("YR14_03_ADAPTIVE_KV_CONTROL", summarize_growth)):
        data = summarize(args.work)
        if data:
            (args.out / (name + ".json")).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
