import csv
import json
import math
from pathlib import Path
import statistics
import sys

report = Path(sys.argv[1])
rows = [json.loads(line) for line in (report / "WP01_NATIVE_HIP_BASELINE_RECEIPTS.jsonl").read_text().splitlines()]

with (report / "WP01_BASELINE_PERFORMANCE.csv").open("w", encoding="utf-8", newline="") as stream:
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(("experiment", "comparison", "slot", "attempt", "thermal", "generation_seconds", "audio_seconds", "rtf",
                     "realtime_multiplier", "abc_tokens", "semantic_tokens", "ode_per_chunk", "natural_eos_both", "violations"))
    for row in rows:
        audit = row.get("audit", {})
        rtf = row.get("rtf")
        has_eos = all(code not in audit.get("violations", ()) for code in (
            "ABC_EOS_MISSING", "SEMANTIC_EOS_MISSING", "ABC_TRUNCATED", "SEMANTIC_TRUNCATED",
            "ABC_MISSING", "SEMANTIC_MISSING"
        )) if audit else None
        writer.writerow([row["experiment_id"], row.get("comparison")]
                        + [row[key] for key in ("roster_slot_id", "attempt_id", "thermals")]
                        + [row.get("client_generation_seconds"), audit.get("audio_seconds"), rtf,
                           1 / rtf if rtf else None, audit.get("abc_tokens"), audit.get("semantic_tokens"),
                           ";".join(map(str, audit.get("actual_steps_per_chunk", ()))), has_eos,
                           ";".join(audit.get("violations", ()))])

with (report / "WP02_STAGE_PROFILE.csv").open("w", encoding="utf-8", newline="") as stream:
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(("slot", "attempt", "thermal", "stage", "seconds", "boundary"))
    for row in rows:
        if row.get("comparison") or row["experiment_id"] != "WP01-cold-cli" or row["thermals"] != "fresh_process":
            continue
        p = row.get("stage_wall", {})
        samples = []
        for stage, ms in p.get("load_ms", {}).items():
            samples.append((f"load_{stage}", ms / 1000, "store model load"))
        for phase, seconds in p.get("ar_total_seconds_including_prefill", {}).items():
            prefill = p.get("ar_prefill_ms", {}).get(phase)
            if prefill is not None:
                samples.append((f"{phase}_prefill", prefill / 1000, "AR log wall"))
                samples.append((f"{phase}_decode_approx", round(seconds - prefill / 1000, 3), "rounded AR total minus prefill, includes host sampling"))
        for i, ms in enumerate(p.get("nar_solve_ms", ())):
            samples.append((f"NAR_solve_chunk_{i + 1}", ms / 1000, "actual 32 integrator steps, includes host work"))
        for i, ms in enumerate(p.get("vae_decode_ms", ())):
            samples.append((f"VAE_decode_{i + 1}", ms / 1000, "VAE decode wall"))
        samples.append(("client_generation", row.get("client_generation_seconds"), "subprocess launch through output and exit"))
        for stage, seconds, boundary in samples:
            writer.writerow((row["roster_slot_id"], row["attempt_id"], row["thermals"], stage, seconds, boundary))

for arm in ("A0", "A1"):
    for regime in ("fresh_process", "server_first_request", "server_warm_process"):
        group = [r for r in rows if not r.get("comparison") and r["experiment_id"].startswith("WP01") and r["roster_slot_id"].startswith(arm)
                 and r["thermals"] == regime]
        completed = sorted(r["client_generation_seconds"] for r in group if r["status"] == "OUTPUT_OBSERVED")
        if completed:
            print(arm, regime, "n", len(completed), "failures", len(group) - len(completed),
                  "p50", statistics.median(completed), "p95", completed[math.ceil(0.95 * len(completed)) - 1],
                  "min", min(completed), "max", max(completed), "mean", statistics.mean(completed))
