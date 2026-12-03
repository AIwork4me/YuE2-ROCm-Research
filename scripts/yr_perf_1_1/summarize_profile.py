"""Extract validated W11 graph, decode and velocity observations from private logs."""

import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
import statistics


FIELDS = {
    "HIP-GRAPH": ("tensor", "mode", "nodes", "ne0", "ne1", "device_ms", "hip_status"),
    "LM": ("kv_position", "batch", "row0", "rows", "logits_bytes", "input_ms", "compute_ms", "read_ms"),
    "SAMPLE": ("phase", "step", "song", "candidates", "distribution_ms", "draw_ms"),
    "NAR": ("latent_frames", "variations", "prefix", "raw_time", "build_ms", "allocation_ms",
            "input_ms", "compute_ms", "read_ms"),
}
TEXT = {"tensor", "mode", "phase"}


def parse(log):
    rows = {key: [] for key in FIELDS}
    for line in log.splitlines():
        if not line.startswith("[YR11-"):
            continue
        marker, sep, raw = line.removeprefix("[YR11-").partition("] ")
        if not sep or marker not in FIELDS:
            continue
        keys = FIELDS[marker]
        # Graph tensor names can contain commas; the timing and shape fields
        # are fixed-width as a group at the end of the line.
        values = raw.rsplit(",", len(keys) - 1)
        row = {key: value if key in TEXT else float(value) if key.endswith("_ms") or key == "raw_time" else int(value)
               for key, value in zip(keys, values, strict=True)}
        rows[marker].append(row)
    return rows


def select_lm(rows, row0):
    return [row for row in rows["LM"] if bool(row["row0"]) == bool(row0)]


def paired_checks(rows, workload, profile=None):
    if profile in ("host", "host-device", "host-operators") and any(not rows[k] for k in ("LM", "NAR", "SAMPLE")):
        raise ValueError("Missing required host profiling rows")
    if profile in ("host-device", "host-operators") and not rows["HIP-GRAPH"]:
        raise ValueError("Missing required native profiling rows")
    if profile == "off" and any(rows.values()):
        raise ValueError("Unexpected profiling output in off control")
    if any(not math.isfinite(value) for group in rows.values() for row in group for value in row.values()
           if isinstance(value,float)):
        raise ValueError("Nonfinite profile number")
    if rows["HIP-GRAPH"]:
        if any(row["hip_status"] != 0 for row in rows["HIP-GRAPH"]):
            raise ValueError("At least one native timer reported an error")
        for row0, stage in ((0, "abc_tokens"), (151852, "semantic_tokens")):
            host = select_lm(rows, row0)
            expected = workload[stage] + 1
            expected_rows = 151849 if row0 == 0 else 32769
            if len(host) != expected or any(
                    row["row0"] != row0 or row["batch"] != 1 or row["rows"] != expected_rows
                    or row["logits_bytes"] != row["rows"] * 4 for row in host):
                raise ValueError("Host decode row contract mismatch")
            device = [row for row in rows["HIP-GRAPH"]
                      if row["tensor"] == "logits" and row["ne0"] == host[0]["rows"]]
            if len(device) != expected + 1:
                raise ValueError("Expected one prefill and one native graph per decode")
        if len([row for row in rows["HIP-GRAPH"] if row["tensor"] == "nar_velocity"]) != len(rows["NAR"]):
            raise ValueError("One native graph was expected per measured velocity")
    if rows["NAR"] and len(rows["NAR"]) != sum(workload["velocity_evaluations_per_chunk"]):
        raise ValueError("Unexpected NAR evaluation count")


def metrics(rows, keys):
    return {
        key: {"sum": sum(row[key] for row in rows), "p50": statistics.median(row[key] for row in rows)}
        for key in keys
    } if rows else {}


def device_metrics(rows):
    valid = [row for row in rows if row["device_ms"] > 0 and row["hip_status"] == 0]
    return {
        "count": len(rows), "nonpositive_or_failed_count": len(rows) - len(valid),
        "mode_counts": dict(Counter(row["mode"] for row in rows)),
        **metrics(valid, ["device_ms"]),
    }


def run_summary(rows, receipt):
    result = {}
    for phase, row0 in (("Score", 0), ("Semantic", 151852)):
        host = select_lm(rows, row0)
        if not host:
            continue
        device = [row for row in rows["HIP-GRAPH"]
                  if row["tensor"] == "logits" and row["ne0"] == host[0]["rows"]]
        samples = [row for row in rows["SAMPLE"] if row["phase"] == phase]
        result[phase] = {
            "host_decode_count": len(host), "sample_count": len(samples),
            "rows": host[0]["rows"], "row0": row0,
            "logits_bytes": sum(row["logits_bytes"] for row in host),
            "logits_bytes_per_decode": host[0]["logits_bytes"],
            "host": metrics(host, ("input_ms", "compute_ms", "read_ms")),
            "sampling": metrics(samples, ("distribution_ms", "draw_ms")),
            "device_decode": device_metrics(device[1:]),  # Exclude the one prefill graph.
        }
    result["NAR"] = {
        "velocity_count": len(rows["NAR"]),
        "host": metrics(rows["NAR"], ("build_ms", "allocation_ms", "input_ms", "compute_ms", "read_ms")),
        "device": device_metrics([row for row in rows["HIP-GRAPH"] if row["tensor"] == "nar_velocity"]),
    }
    return {
        "attempt_id": receipt["attempt_id"], "slot": receipt["roster_slot_id"], "profile": receipt["profile"],
        "status": receipt["status"], "client_generation_seconds": receipt.get("client_generation_seconds"),
        "audio_hash": receipt.get("output_hash"), "tokens_hash": receipt.get("token_hash"),
        "model_hash": receipt.get("model_hash"), "vae_hash": receipt.get("vae_hash"),
        "source_sha": receipt["source_sha"], "ggml_sha": receipt["ggml_sha"],
        "patch_manifest_hash": receipt.get("patch_manifest_hash"), "input_hash": receipt.get("input_hash"),
        "binary_sha256": receipt.get("binary_sha256"), "runtime_manifest_hash": receipt.get("runtime_manifest_hash"),
        "workload": receipt.get("actual_workload"), **result,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("attempts", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    artifacts = {
        "HIP-GRAPH": "W11_01_DEVICE_TIMELINE.csv",
        "LM": "W11_01_SEMANTIC_TOKEN_BREAKDOWN.csv",
        "SAMPLE": "W11_02_SAMPLING_HOST_PROFILE.csv",
        "NAR": "W11_01_NAR_VELOCITY_PROFILE.csv",
    }
    summaries = []
    combined = {key: [] for key in FIELDS}
    for receipt in sorted(args.attempts.glob("*/receipt.json")):
        data = json.loads(receipt.read_text(encoding="utf-8"))
        if data["status"] != "PASS":
            summaries.append({"attempt_id": data["attempt_id"], "slot": data["roster_slot_id"],
                              "profile": data["profile"], "status": data["status"]})
            continue
        log = receipt.with_name("engine.log").read_text(encoding="utf-8", errors="strict")
        rows = parse(log)
        paired_checks(rows, data["actual_workload"], data["profile"])
        summaries.append(run_summary(rows, data))
        for key, observations in rows.items():
            combined[key].extend(dict(attempt_id=data["attempt_id"], slot=data["roster_slot_id"],
                                      ordinal=index + 1, **row) for index, row in enumerate(observations))
    if not summaries:
        raise ValueError("No finished attempts")
    args.report.mkdir(parents=True, exist_ok=True)
    for key, filename in artifacts.items():
        with (args.report / filename).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, ("attempt_id", "slot", "ordinal", *FIELDS[key]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(combined[key])
    (args.report / "W11_01_DEVICE_PROFILE_SUMMARY.json").write_text(
        json.dumps(summaries, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
