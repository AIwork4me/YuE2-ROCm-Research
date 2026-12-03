"""Validate and summarize synchronized native HIP controls and bandwidth samples."""
import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
from statistics import median


def percentile_95(values):
    return sorted(values)[math.ceil(0.95 * len(values)) - 1]


def validate_suite(rows, mode):
    if mode == "timing":
        expected = {(f"P{i}", 16 << 20): (0, 4194304) for i in range(8)}
    elif mode == "bandwidth":
        expected = {}
        for mib in (1, 32, 256, 1024, 2048, 4096):
            size = mib << 20
            for case in ("read", "write", "copy", "update", "strided131"):
                if case in ("read", "strided131"):
                    expected[(case, size)] = (size + 262144, 65536)
                else:
                    expected[(case, size)] = (size * (2 if case in ("copy", "update") else 1), size // 4)
    else:
        raise ValueError("unknown suite")
    roster = {(p, case, size, sample)
              for p in (1, 2, 3) for case, size in expected for sample in range(20)}
    observed = set()
    for row in rows:
        key = row["case"], int(row["workset_bytes"])
        if key not in expected or expected[key] != (int(row["logical_bytes"]), int(row["expected_words"])):
            raise ValueError("invalid suite case or byte/word accounting")
        observed.add((int(row["process"]), *key, int(row["sample"])))
    if observed != roster or len(rows) != len(roster):
        raise ValueError("incorrect suite roster")


def summarize(rows, *, retain_bad_events=False):
    groups = defaultdict(list)
    seen = set()
    for row in rows:
        case = row["case"]
        process = row.get("process", "single")
        size = int(row["workset_bytes"])
        key = (case, size, process, int(row["sample"]))
        if key in seen:
            raise ValueError("duplicate sample")
        seen.add(key)
        expected = int(row["expected_words"])
        if expected <= 0 or int(row["verified_words"]) != expected:
            raise ValueError("incomplete readback")
        event, main, device, capture = (float(row[k]) for k in (
            "event_ms", "main_ms", "device_ms", "capture_ms"))
        if (not math.isfinite(event) or event <= 0) and not retain_bad_events:
            raise ValueError("invalid event duration")
        if not all(map(math.isfinite, (main, device, capture))) or not 0 < main <= device or capture < 0:
            raise ValueError("invalid host duration")
        traffic = int(row["logical_bytes"])
        if size <= 0 or traffic < 0:
            raise ValueError("invalid byte count")
        groups[(case, size)].append((event, main, device, capture, traffic))
    if not groups:
        raise ValueError("no samples")
    result = []
    for (case, size), values in sorted(groups.items()):
        event, main, device, capture, traffic = zip(*values, strict=True)
        if len(set(traffic)) != 1:
            raise ValueError("inconsistent logical byte count")
        output = {
            "case": case,
            "workset_bytes": size,
            "samples": len(values),
            "event_scope": "main_stream_only" if case == "P3" else "joined_submission",
            "logical_bytes": traffic[0],
        }
        valid_event = [ms for ms in event if math.isfinite(ms) and ms > 0]
        output["nonpositive_or_nonfinite_event_samples"] = len(event) - len(valid_event)
        for metric, series in (("event_ms", valid_event), ("main_ms", main), ("device_ms", device),
                               ("capture_ms", capture)):
            output[f"{metric}_p50"] = median(series) if series else None
            output[f"{metric}_p95"] = percentile_95(series) if series else None
        if traffic[0]:
            rates = [traffic[0] / (ms * 1e6) for ms in valid_event]
            output["logical_gb_s_p50"] = median(rates) if rates else None
            output["logical_gb_s_p95"] = percentile_95(rates) if rates else None
            output["logical_gb_s_from_device_wall_p50"] = median(traffic[0] / (ms * 1e6) for ms in device)
        result.append(output)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="+", type=Path)
    parser.add_argument("--retain-bad-events", action="store_true")
    args = parser.parse_args()
    rows = []
    for process, path in enumerate(args.csv):
        with path.open(newline="", encoding="utf-8-sig") as stream:
            rows.extend({**row, "process": process} for row in
                        csv.DictReader(line for line in stream if not line.startswith("HIP Library Path:")))
    print(json.dumps(summarize(rows, retain_bad_events=args.retain_bad_events), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
