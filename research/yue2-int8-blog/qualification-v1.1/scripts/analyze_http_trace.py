#!/usr/bin/env python3
"""Analyze torch.profiler HTTP graph-replay traces: full event export, kernel
counts, interval-union GPU busy time and stage-window attribution."""
from __future__ import annotations

import argparse
import collections
import gzip
import hashlib
import json
from pathlib import Path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def union_length(intervals: list[tuple[float, float]]) -> float:
    if not intervals:
        return 0.0
    iv = sorted((a, b) for a, b in intervals if b > a)
    total = 0.0
    cur_a, cur_b = iv[0]
    for a, b in iv[1:]:
        if a <= cur_b:
            cur_b = max(cur_b, b)
        else:
            total += cur_b - cur_a
            cur_a, cur_b = a, b
    total += cur_b - cur_a
    return total


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--record", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    rec = json.loads(args.record.read_text())
    trace_path = Path(rec["trace_file"])
    args.out_dir.mkdir(parents=True, exist_ok=True)
    raw = json.loads(trace_path.read_text())
    events = raw.get("traceEvents", [])
    base_ns = raw.get("baseTimeNanoseconds")
    gpu_cats = {"kernel", "gpu_memcpy", "gpu_memset"}
    gpu_events = []
    cpu_events = 0
    runtime_events = 0
    for idx, e in enumerate(events):
        cat = str(e.get("cat", ""))
        if cat in gpu_cats:
            ts = float(e.get("ts", 0.0))
            dur = float(e.get("dur", 0.0))
            args_d = e.get("args") or {}
            gpu_events.append({
                "index": idx,
                "kind": cat,
                "name": str(e.get("name", "")),
                "ts_us": ts,
                "dur_us": dur,
                "end_us": ts + dur,
                "stream": e.get("tid"),
                "pid": e.get("pid"),
                "correlation": args_d.get("correlation", args_d.get("correlation_id")),
                "external_id": args_d.get("External id", args_d.get("external id")),
                "grid": args_d.get("grid"),
                "block": args_d.get("block"),
            })
        elif cat == "cpu_op":
            cpu_events += 1
        elif "runtime" in cat:
            runtime_events += 1
    gpu_events.sort(key=lambda x: (x["ts_us"], x["end_us"]))
    # sanitize stream ids to aliases
    stream_alias = {}
    for g in gpu_events:
        s = str(g["stream"])
        if s not in stream_alias:
            stream_alias[s] = f"stream_{len(stream_alias)}"
        g["stream_alias"] = stream_alias[s]
        g.pop("stream", None)
    # export all GPU events compressed, no truncation
    out_jsonl = args.out_dir / "gpu_events.jsonl.gz"
    with gzip.open(out_jsonl, "wt", encoding="utf-8") as f:
        for i, g in enumerate(gpu_events):
            f.write(json.dumps({**g, "event_index": i}, ensure_ascii=False, sort_keys=True) + "\n")
    counts = collections.Counter(g["name"] for g in gpu_events)
    totals = collections.Counter()
    for g in gpu_events:
        totals[g["name"]] += g["dur_us"]
    def count_name(sub: str) -> int:
        return sum(v for k, v in counts.items() if sub in k)
    def time_name(sub: str) -> float:
        return sum(v for k, v in totals.items() if sub in k)
    kernels = [g for g in gpu_events if g["kind"] == "kernel"]
    gpu_busy_union = union_length([(g["ts_us"], g["end_us"]) for g in gpu_events])
    summed = sum(g["dur_us"] for g in gpu_events)
    gpu_first = gpu_events[0]["ts_us"] if gpu_events else None
    gpu_last = max((g["end_us"] for g in gpu_events), default=None)
    resp = rec["response"]
    timing = resp.get("yue2_timing") or {}
    stage = resp.get("yue2_stage_seconds") or {}
    abc_s = float((timing.get("abc") or {}).get("seconds", 0.0))
    trans_s = float((timing.get("semantic") or {}).get("transition_seconds", 0.0))
    sem_s = float((timing.get("semantic") or {}).get("seconds", 0.0))
    nar_s = float(stage.get("yue2_nar_seconds") or 0.0)
    vae_s = float(resp.get("yue2_vae_decode_seconds") or stage.get("yue2_vae_decode_seconds") or 0.0)
    write_s = float(resp.get("yue2_vae_write_seconds") or 0.0)
    # Stage windows by proportional partition of observed GPU span using
    # response stage durations (labeled method; GPU events only).
    stage_durs = [("AR_ABC_plus_prefill", abc_s), ("AR_transition", trans_s),
                  ("AR_semantic", sem_s), ("NAR", nar_s), ("VAE_decode", vae_s)]
    total_dur = sum(d for _, d in stage_durs)
    stage_windows = []
    stage_counts = {}
    if gpu_first is not None and total_dur > 0:
        span = max(0.0, gpu_last - gpu_first)
        cur = gpu_first
        for name, d in stage_durs:
            frac = d / total_dur
            width = span * frac
            stage_windows.append({"stage": name, "start_us": cur, "end_us": cur + width,
                                  "reported_seconds": d, "method":
                                  "proportional partition of GPU event span by response stage durations"})
            cur += width
        for w in stage_windows:
            subset = [g for g in gpu_events if w["start_us"] <= (g["ts_us"] + w["end_us"]) / 2 < w["end_us"]]
            stage_counts[w["stage"]] = {
                "gpu_events": len(subset),
                "gemv_int8": sum(1 for g in subset if "gemv_int8" in g["name"]),
                "quant_fused": sum(1 for g in subset if "quantize_act_h128" in g["name"]),
                "gemv_bf16": sum(1 for g in subset if "gemv_bf16" in g["name"]),
                "busy_union_us": union_length([(g["ts_us"], g["end_us"]) for g in subset]),
            }
    abc_steps = int((timing.get("abc") or {}).get("output_tokens", 0))
    sem_steps = int((timing.get("semantic") or {}).get("output_tokens", 0))
    decode_steps = abc_steps + sem_steps
    gemv_int8 = count_name("gemv_int8")
    quant_fused = count_name("quantize_act_h128")
    gemv_bf16 = count_name("gemv_bf16")
    summary = {
        "schema": "yue2-qual-http-trace-summary/1",
        "arm": rec["arm"], "request_id": rec["request_id"],
        "request_started_utc": rec["started_utc"],
        "request_finished_utc": rec["finished_utc"],
        "client_wall_s": rec["client_wall_s"],
        "server_inference_time_s": resp.get("inference_time_s"),
        "identity_digest": rec["identity_digest"],
        "trace_file_alias": "trace.json",
        "trace_sha256": rec["trace_sha256"],
        "trace_bytes": rec["trace_bytes"],
        "trace_base_time_ns": base_ns,
        "profiler_scope": rec.get("trace_window_note"),
        "reconciliation": {
            "raw_trace_events": len(events),
            "cpu_op_events": cpu_events,
            "runtime_events": runtime_events,
            "gpu_events_filtered": len(gpu_events),
            "gpu_kernel_events": len(kernels),
            "exported_gpu_event_rows": len(gpu_events),
            "summary_kernel_dispatch_sum": sum(counts.values()),
            "unique_gpu_kernel_names": len(counts),
            "export_sha256": sha256_file(out_jsonl),
            "export_bytes": out_jsonl.stat().st_size,
        },
        "gpu_timeline": {
            "first_event_ts_us": gpu_first, "last_event_end_us": gpu_last,
            "gpu_busy_union_us": gpu_busy_union,
            "sum_kernel_and_copy_durations_us": summed,
            "overlap_avoided_us": summed - gpu_busy_union,
            "stream_aliases": stream_alias,
        },
        "decode_counts": {
            "abc_output_tokens": abc_steps, "semantic_output_tokens": sem_steps,
            "decode_steps_reported": decode_steps,
            "int8_gemv_launches_total": gemv_int8,
            "fused_quant_launches_total": quant_fused,
            "bf16_gemv_launches_total": gemv_bf16,
            "int8_gemv_per_decode_step": (gemv_int8 / decode_steps) if decode_steps else None,
            "fused_quant_per_decode_step": (quant_fused / decode_steps) if decode_steps else None,
            "int8_gemv_duration_us": time_name("gemv_int8"),
            "fused_quant_duration_us": time_name("quantize_act_h128"),
        },
        "stage_timing_response": {
            "abc_seconds": abc_s, "transition_seconds": trans_s,
            "semantic_seconds": sem_s, "nar_seconds": nar_s,
            "vae_decode_seconds": vae_s, "vae_write_seconds": write_s,
            "ar_total_seconds": timing.get("total_seconds"),
            "cpu_vae_decode_seconds": resp.get("yue2_vae_decode_seconds"),
            "cpu_vae_write_seconds": resp.get("yue2_vae_write_seconds"),
        },
        "stage_windows": stage_windows,
        "stage_counts": stage_counts,
        "top_kernels_by_time": [
            {"kernel": k, "count": counts[k], "total_us": round(totals[k], 3),
             "avg_us": round(totals[k] / counts[k], 3)}
            for k in sorted(totals, key=lambda x: totals[x], reverse=True)[:25]
        ],
        "warmup_not_profiled": rec.get("warmup_not_profiled"),
        "warmup_wall_s": rec.get("warmup_wall_s"),
    }
    out_file = args.out_dir / "summary.json"
    out_file.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({"arm": rec["arm"], "events": len(events), "gpu": len(gpu_events),
                      "gemv_int8": gemv_int8, "quant_fused": quant_fused,
                      "decode_steps": decode_steps}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
