"""Export numeric receipts from local CLI and loopback runs, with independent checks."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import re

from audit_observations import validate_observations


def stage_times(log):
    return {
        "load_ms": {stage: int(ms) for stage, ms in re.findall(r"\[Store\] Load (LM|NAR|VAE): (\d+) ms", log)},
        "ar_prefill_ms": {stage: int(ms) for stage, ms in re.findall(r"\[AR\] (Score|Semantic) prefill: (\d+) ms", log)},
        "ar_total_seconds_including_prefill": {stage: float(seconds) for stage, seconds in re.findall(
            r"\[AR\] (Score|Semantic): \d+ tokens over \d+ songs, \d+ steps, ([\d.]+) s", log)},
        "nar_chunk_seconds": [float(s) for s in re.findall(r"\[NAR\] Song \d+ chunk .*?, ([\d.]+) s", log)],
        "nar_solve_ms": [int(ms) for ms in re.findall(r"\[NAR\] Solved: .*?\), (\d+) ms", log)],
        "vae_decode_ms": [int(ms) for ms in re.findall(r"\[VAE\] (?:Tiled decode done|Decoded): .*?\), (\d+) ms", log)],
    }


def export(run_file):
    r = json.loads(run_file.read_text(encoding="utf-8"))
    if r.get("experiment_id") == "AD_HOC":
        return None
    record = {}
    formats = {
        "mission_id": r"YR-PERF-1\.0", "experiment_id": r"WP01-(?:cold-cli|loopback-server)|WP05-graph-off",
        "run_id": r"[0-9a-f]{32}", "attempt_id": r"[0-9a-f]{32}(?:-\d+)?",
        "roster_slot_id": r"A[01]-(?:en|zh)", "source_commit": r"[0-9a-f]{40}",
        "previous_attempt": r"[0-9a-f]{32}(?:-\d+)?",
        "thermals": r"fresh_process(?:_traced)?|server_(?:first_request|warm_process)",
        "status": r"OUTPUT_OBSERVED|FAILED|STARTED",
    }
    formats.update({name: r"[0-9a-f]{64}" for name in ("binary_hash", "model_hash", "vae_hash", "input_hash", "audio_sha256")})
    for key, pattern in formats.items():
        value = r.get(key)
        if value is None:
            continue
        if not isinstance(value, str) or not re.fullmatch(pattern, value):
            raise ValueError(f"Invalid public receipt value for {key}")
        record[key] = value
    for key in ("client_generation_seconds", "server_ready_seconds", "return_code"):
        if key in r:
            value = r[key]
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"Invalid public numeric receipt value for {key}")
            record[key] = value
    if run_file.name == "started.json":
        record["status"] = "INTERRUPTED_OR_UNFINISHED"
    local_trace = run_file.parent / "engine.log"
    audio = run_file.parent / "song.wav"
    if not local_trace.is_file():
        return record
    raw = local_trace.read_bytes()
    log = raw.decode("utf-8", errors="replace")
    # Warm job logs begin after server initialization. Attach only device lines
    # from that same server's immutable startup portion for architecture checks.
    if r["experiment_id"] == "WP01-loopback-server" and r["thermals"] == "server_warm_process":
        startup = (run_file.parents[1] / "0" / "engine.log").read_text(encoding="utf-8", errors="replace")
        device_lines = re.findall(r"^\s*Device \d+:[^\n]*$", startup, re.MULTILINE)
        log = "\n".join(device_lines) + "\n" + log
    record["private_engine_log_sha256"] = hashlib.sha256(raw).hexdigest()
    record["stage_wall"] = stage_times(log)
    audit = validate_observations(log, audio)
    if r["experiment_id"] == "WP01-loopback-server":
        jobs = re.findall(r"^\[Server\] Job ([0-9a-f]+):", log, re.MULTILINE)
        if jobs != [r.get("server_job_id")]:
            audit["violations"].append("SERVER_JOB_TRACE_MISMATCH")
    if record.get("audio_sha256") != audit.get("audio_sha256"):
        audit["violations"].append("PCM_HASH_MISMATCH")
    record["audit"] = audit
    if audit.get("audio_seconds") and record.get("client_generation_seconds"):
        record["rtf"] = record["client_generation_seconds"] / audit["audio_seconds"]
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--graph-root", action="append", type=Path, default=[],
                        help="Mark attempts from this root as the explicitly paired Graph comparison")
    args = parser.parse_args()
    graph_roots = [path.resolve() for path in args.graph_root]
    directories = {path.parent.resolve() for root in args.roots + graph_roots for name in ("receipt.json", "started.json")
                   for path in root.rglob(name)}
    attempts = set()
    for directory in sorted(directories):
        path = directory / "receipt.json"
        record = export(path if path.exists() else directory / "started.json")
        if record is None:
            continue
        if any(directory.is_relative_to(root) for root in graph_roots):
            record["comparison"] = "WP05-graph-toggle"
        attempt = record["attempt_id"]
        if attempt in attempts:
            raise ValueError(f"Duplicate attempt ID: {attempt}")
        attempts.add(attempt)
        print(json.dumps(record, ensure_ascii=True, allow_nan=False))


if __name__ == "__main__":
    main()
