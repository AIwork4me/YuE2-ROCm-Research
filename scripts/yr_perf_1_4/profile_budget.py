"""Export auditable host-time performance budgets from the frozen scoreboard."""
import argparse
import csv
import json
from pathlib import Path


def export(scoreboard, output):
    with scoreboard.open(encoding="utf-8", newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if r["status"] == "BASELINE_OBSERVED"]
    stages = {"ABC AR": "abc_ar_seconds", "Semantic AR": "semantic_ar_seconds",
              "NAR step callbacks": "nar_step_wall_seconds", "VAE decode": "vae_seconds"}
    budgets = []
    for row in rows:
        measured = {stage: float(row[key]) for stage, key in stages.items()}
        wall = float(row["wall_seconds"])
        remaining = wall - sum(measured.values())
        if remaining < 0:
            raise ValueError("Disjoint host time exceeds the process boundary")
        budgets.append({"environment": row["environment"], "slot": row["slot"],
                        "process_wall_seconds": wall, "disjoint_host_seconds": measured,
                        "remaining_host_seconds": remaining, "device_scope": "UNMEASURED",
                        "audio_seconds": float(row["audio_seconds"])})
    selected = next(row for row in budgets if row["slot"] == "C-Q8-zh"
                    and row["environment"] == "Windows Native HIP")
    top = sorted(selected["disjoint_host_seconds"].items(), key=lambda item: item[1], reverse=True)
    frame = {"scope": "Frozen cold process, start to exit after WAV write",
             "samples_per_platform_and_request": 1, "budgets": budgets}
    (output / "YR14_01_PERFORMANCE_BUDGET.json").write_text(
        json.dumps(frame, indent=2) + "\n", encoding="utf-8")

    pending = ("Model pre-load and startup", "GPU weight upload", "Logits readback/synchronization",
               "Weight GEMV", "KV cache management", "HIP graph capture and launch", "NAR conditioning",
               "NAR attention", "NAR MMQ", "NAR FFN", "NAR ODE host update", "GPU idle gap",
               "Transfers excluding logits", "WAV encoding/write", "Process teardown")
    with (output / "YR14_01_TOP20_BOTTLENECKS.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("rank", "scope", "host_seconds", "status", "limiting_resource"))
        for rank, (stage, seconds) in enumerate(top, 1):
            writer.writerow((rank, stage, seconds, "MEASURED_HOST", "UNIDENTIFIED"))
        writer.writerow(("", "Remaining mutually exclusive host time", selected["remaining_host_seconds"],
                         "PARENT_RESIDUAL", "UNIDENTIFIED"))
        for stage in pending:
            writer.writerow(("", stage, "", "UNMEASURED_OR_UNSEPARATED", "UNIDENTIFIED"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scoreboard", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export(args.scoreboard, args.output)
