"""Audit a fixed baseline roster and export path-free receipts and stage data."""
import argparse
import csv
import json
from pathlib import Path
import re

from scripts.yr_perf_1_4.audit_song import audit, file_sha256, require


def freeze(historical, roster):
    with historical.open(encoding="utf-8", newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if r["status"] == "OUTPUT_OBSERVED"]
    by_slot = {r["slot"]: r for r in rows if r["execution_environment"] == "Windows Native HIP"}
    by_arm = {environment: next(r for r in rows if r["execution_environment"] == environment
                                and r["slot"] == "A1-en")
              for environment in ("Windows Native HIP", "WSL2")}
    bundle = [{"environment": environment, "slot": slot, "timing": "T-COLD",
               "source_commit": "81f3200e8b138b9a20077422d40bcfaaf204b353",
               "binary_hash": arm["engine_sha256"], "model_hash": arm["backbone_sha256"],
               "vae_hash": arm["vae_sha256"], "input_hash": by_slot[slot]["request_sha256"],
               "abc_tokens": int(by_slot[slot]["abc_tokens"]),
               "semantic_tokens": int(by_slot[slot]["semantic_tokens"])}
              for environment, arm in by_arm.items() for slot in ("A1-en", "C-Q8-zh", "C-Q8-en")]
    with roster.open("x", encoding="utf-8") as stream:
        json.dump(bundle, stream, indent=2)
        stream.write("\n")


def stage_data(log):
    result = {}
    for label, key in (("Score", "abc"), ("Semantic", "semantic")):
        phase = re.findall(rf"^\[AR\] {label}: .*?, (\d+(?:\.\d+)?) s ", log, re.MULTILINE)
        if len(phase) == 1:
            result[key + "_ar_seconds"] = float(phase[0])
        prefill = re.findall(rf"^\[AR\] {label} prefill: (\d+) ms", log, re.MULTILINE)
        if len(prefill) == 1:
            result[key + "_prefill_seconds"] = int(prefill[0]) / 1000
    v = re.findall(r"^\[VAE\] Tiled decode done: .*?, (\d+) ms$", log, re.MULTILINE)
    if len(v) == 1:
        result["vae_seconds"] = int(v[0]) / 1000
    return result


def inspect_roster(work, identities):
    for platform_name, dirname in (("Windows Native HIP", "native"), ("WSL2", "wsl")):
        plan = {row["slot"]: row for row in identities if row["environment"] == platform_name}
        attempts = {}
        for marker in sorted((work / dirname).glob("*/started.json")):
            start = json.loads(marker.read_text(encoding="utf-8"))
            slot = start["roster_slot_id"]
            require(slot in plan, f"unregistered slot {platform_name} {slot}")
            require(slot not in attempts, f"duplicate slot {platform_name} {slot}")
            for key in ("attempt_id", "run_id"):
                require(start[key] == marker.parent.name, "started marker identity")
            require(start["status"] == "STARTED" and start["experiment_id"] == "AD_HOC",
                    "started marker status or arm")
            attempts[slot] = (marker.parent, start)
        for slot, expected in plan.items():
            row = {"environment": platform_name, "slot": slot, "timing": expected["timing"]}
            if slot not in attempts:
                yield dict(row, status="MISSING")
                continue
            attempt, start = attempts[slot]
            receipt_file = attempt / "receipt.json"
            if not receipt_file.exists():
                yield dict(row, status="STARTED_OR_INTERRUPTED", attempt_id=attempt.name)
                continue
            receipt = json.loads(receipt_file.read_text(encoding="utf-8"))
            for key in ("run_id", "attempt_id", "roster_slot_id", "experiment_id", "command", "thermals"):
                require(receipt[key] == start[key], f"started marker differs in {key}")
            row["receipt_sha256"] = file_sha256(receipt_file)
            if receipt["status"] != "OUTPUT_OBSERVED":
                yield dict(row, status="FAILED", attempt_id=attempt.name, return_code=receipt.get("return_code"))
                continue
            details = audit(attempt, receipt, expected)
            log = (attempt / "engine.log").read_text(encoding="utf-8")
            details.update(stage_data(log))
            if slot.startswith("C-Q8-"):
                details["in_180s_window"] = 162 <= details["audio_seconds"] <= 198
            yield row | details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roster", type=Path)
    parser.add_argument("--freeze-from", type=Path)
    parser.add_argument("--work", type=Path)
    parser.add_argument("--output", type=Path)
    opts = parser.parse_args()
    if opts.freeze_from:
        freeze(opts.freeze_from, opts.roster)
        return
    if not opts.work or not opts.output:
        parser.error("Supply --work and --output")
    identities = json.loads(opts.roster.read_text(encoding="utf-8"))
    required = {(slot, env) for slot in ("A1-en", "C-Q8-zh", "C-Q8-en")
                for env in ("Windows Native HIP", "WSL2")}
    require(len(identities) == len(required) and {(r["slot"], r["environment"]) for r in identities} == required,
            "Baseline identity roster must cover the frozen six slots")
    rows = list(inspect_roster(opts.work, identities))
    with (opts.output / "YR14_00_BASELINE_RECEIPTS.jsonl").open("w", encoding="utf-8", newline="\n") as out:
        out.writelines(json.dumps(row, allow_nan=False) + "\n" for row in rows)
    fields = list(dict.fromkeys(field for row in rows for field in row))
    with (opts.output / "YR14_00_BASELINE_SCOREBOARD.csv").open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
