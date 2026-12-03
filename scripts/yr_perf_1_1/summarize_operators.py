"""Summarize sampled eager dispatches, without extrapolating to the native timeline."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import re


FIELDS = ("graph_output", "graph_ne0", "operator", "consumed_nodes", "route", "a_type", "b_type",
          "a_ne0", "a_ne1", "b_ne1", "out_ne0", "out_ne1", "device_ms", "synchronized_host_ms", "hip_status")


def operators(log):
    graph_id = 1
    pending = []
    for line in log.splitlines():
        if line.startswith("[YR11-OP]\t"):
            values = line.split("\t")[1:]
            row = dict(zip(FIELDS, values, strict=True))
            row.update(device_ms=float(row["device_ms"]), synchronized_host_ms=float(row["synchronized_host_ms"]),
                       hip_status=int(row["hip_status"]))
            pending.append(row)
        if line.startswith("[YR11-HIP-GRAPH] ") and pending:
            for row in pending:
                yield {"graph_sample": graph_id, **row}
            graph_id += 1
            pending.clear()
    if pending:
        raise ValueError("Incomplete operator sample")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("attempts", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    rows = []
    for receipt in sorted(args.attempts.glob("*/receipt.json")):
        data = json.loads(receipt.read_text(encoding="utf-8"))
        if data["status"] != "PASS":
            continue
        log = receipt.with_name("engine.log").read_text(encoding="utf-8")
        rows.extend({"attempt_id": data["attempt_id"], "slot": data["roster_slot_id"], **r} for r in operators(log))
    if not rows:
        raise ValueError("No completed operator samples")
    with (args.report / "W11_01_OPERATOR_SAMPLES.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, ("attempt_id", "slot", "graph_sample", *FIELDS), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    grouping = defaultdict(list)
    for row in rows:
        key = (row["attempt_id"], row["slot"], row["graph_sample"], row["graph_output"], row["graph_ne0"],
               row["route"], row["operator"] if row["route"] == "dispatch" else "",
               row["a_type"] if row["route"] not in ("fused", "dispatch") else "")
        grouping[key].append(row)
    fields = ("attempt_id", "slot", "graph_sample", "graph_output", "graph_ne0", "route", "operator", "a_type",
              "dispatch_groups", "valid_event_groups", "sum_valid_device_ms", "sum_synchronized_host_ms")
    with (args.report / "W11_01_KERNEL_HOTSPOT_MATRIX.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(fields)
        for key, group in sorted(grouping.items()):
            valid = [r for r in group if r["hip_status"] == 0 and r["device_ms"] > 0]
            writer.writerow([*key, len(group), len(valid), sum(r["device_ms"] for r in valid),
                             sum(r["synchronized_host_ms"] for r in group)])


if __name__ == "__main__":
    main()
