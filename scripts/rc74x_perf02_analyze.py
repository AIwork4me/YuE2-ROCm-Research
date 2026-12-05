#!/usr/bin/env python3
"""RC807-R successor trace analyzer; CPU-only, explicit identity and clock window.

Full raw trace validation requires authorized local files and an independently
verified request window in the GPU trace clock. No wall-clock interpolation,
hardcoded token counts, or device-busy claims from summed kernel durations.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def require(ok, why):
    if not ok:
        raise ValueError(why)


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def get_path(obj, path):
    require(isinstance(path, list) and path, "explicit nonempty JSON field path required")
    for part in path:
        obj = obj[part]
    return obj


def resolve_identity(manifest, receipt):
    fields = manifest["receipt_fields"]
    values = {k: get_path(receipt, fields[k]) for k in ("arm", "request_id", "abc_tokens", "semantic_tokens")}
    require(values["arm"] == manifest["arm"] and values["request_id"] == manifest["request_id"], "receipt arm/request mismatch")
    require(all(type(values[k]) is int and values[k] >= 0 for k in ("abc_tokens", "semantic_tokens")), "invalid token counts")
    values["steps"] = values["abc_tokens"] + values["semantic_tokens"]
    require(values["steps"] > 0, "zero steps")
    return values


def summarize_dispatches(records, window, agent_id, steps):
    require(len(window) == 2 and all(type(x) is int for x in window) and window[0] < window[1], "invalid trace window")
    require(agent_id is not None and type(steps) is int and steps > 0, "agent and steps required")
    lo, hi = window
    intervals = []
    kernels = {}
    for row in records:
        info = row["dispatch_info"]
        require("agent_id" in info, "dispatch agent identity missing")
        if info["agent_id"] != agent_id:
            continue
        start, end = row["start_timestamp"], row["end_timestamp"]
        require(type(start) is int and type(end) is int and end >= start, "invalid GPU timestamps")
        start, end = max(lo, start), min(hi, end)
        if end <= start:
            continue
        kid = str(info["kernel_id"])
        count, ns = kernels.get(kid, (0, 0))
        kernels[kid] = (count + 1, ns + end - start)
        intervals.append((start, end))
    require(bool(intervals), "no dispatches for requested device/window")
    intervals.sort()
    union_ns = 0
    left, right = intervals[0]
    first = left
    for start, end in intervals[1:]:
        if start > right:
            union_ns += right - left
            left, right = start, end
        else:
            right = max(right, end)
    union_ns += right - left
    summed = sum(ns for count, ns in kernels.values())
    window_ns = hi - lo
    return {
        "dispatch_count": len(intervals),
        "window_ns": window_ns,
        "summed_kernel_ns": summed,
        "kernel_busy_union_ns": union_ns,
        "kernel_busy_fraction": union_ns / window_ns,
        "overlap_excess_ns": summed - union_ns,
        "inter_kernel_gap_union_ns": right - first - union_ns,
        "edge_idle_ns": first - lo + hi - right,
        "device_busy_including_copies": None,
        "physical_memory_bandwidth": None,
        "launch_gap_causality": "NOT_ESTABLISHED",
        "kernels": [{"kernel_id": k, "count": n, "summed_ns": ns,
                     "summed_ns_per_token": ns / steps}
                    for k, (n, ns) in sorted(kernels.items(), key=lambda item: -item[1][1])],
    }


def dispatch_records(path):
    path = Path(path)
    if path.stat().st_size <= 64 * 1024 * 1024:
        tools = json.loads(path.read_text(encoding="utf-8"))["rocprofiler-sdk-tool"]
        require(len(tools) == 1, "single tool record required; split by process first")
        yield from tools[0]["buffer_records"]["kernel_dispatch"]
        return
    try:
        import ijson
    except ImportError as exc:
        raise RuntimeError("large trace requires an authorized local ijson installation") from exc
    with path.open("rb") as stream:
        metadata_count = sum(1 for _ in ijson.items(stream, "rocprofiler-sdk-tool.item.metadata"))
    require(metadata_count == 1, "single tool record required; split by process first")
    with path.open("rb") as stream:
        yield from ijson.items(stream, "rocprofiler-sdk-tool.item.buffer_records.kernel_dispatch.item")


def analyze(manifest, trace, receipt):
    require(file_sha256(trace) == manifest["trace_sha256"], "trace hash mismatch")
    require(file_sha256(receipt) == manifest["receipt_sha256"], "receipt hash mismatch")
    require(manifest.get("window_basis") == "verified_gpu_trace_clock", "no inferred wall-clock window allowed")
    require(isinstance(manifest.get("window_provenance"), str) and bool(manifest["window_provenance"].strip()), "window provenance required")
    identity = resolve_identity(manifest, json.loads(Path(receipt).read_text(encoding="utf-8")))
    result = summarize_dispatches(dispatch_records(trace), manifest["window_trace_ns"], manifest["agent_id"], identity["steps"])
    return {"schema": "rc807r-trace-intervals/1", "identity": identity,
            "trace_sha256": manifest["trace_sha256"], "receipt_sha256": manifest["receipt_sha256"],
            "scope": "kernel dispatches on selected agent in supplied trace-clock window; provenance must be reviewed",
            "window_trace_ns": manifest["window_trace_ns"], **result}


def main():
    p = argparse.ArgumentParser()
    for name in ("manifest", "trace", "receipt", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    a = p.parse_args()
    result = analyze(json.loads(a.manifest.read_text()), a.trace, a.receipt)
    with a.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
