#!/usr/bin/env python3
"""Capture real HTTP POST graph-replay kernel traces with rocprofv3.

Wraps the independent server process so kernels from the scheduler child
process are captured; filters the formal request window by CLOCK_MONOTONIC
timestamps and exports complete sanitized kernel events (no truncation).
"""
from __future__ import annotations

import argparse
import collections
import csv
import gzip
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

Q = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Q / "scripts"))
from run_mechanism import (EXPECTED, http_json, identity_checks, parse_prompt,  # noqa: E402
                           sha256_file, stop_process, utcnow)


def atomic_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def union_len(intervals):
    if not intervals:
        return 0.0
    iv = sorted((a, b) for a, b in intervals if b > a)
    total = 0.0
    ca, cb = iv[0]
    for a, b in iv[1:]:
        if a <= cb:
            cb = max(cb, b)
        else:
            total += cb - ca; ca, cb = a, b
    return total + (cb - ca)


def launch(arm: str, vae_dir: Path, out_dir: Path, port: int, runtime_env: dict):
    server_dir = out_dir / "server"
    traces = out_dir / "rocprof"
    server_dir.mkdir(parents=True, exist_ok=True)
    traces.mkdir(parents=True, exist_ok=True)
    for f in traces.glob("*"):
        if f.is_file():
            f.unlink()
    log_path = out_dir / "server.log"
    env = os.environ.copy()
    env.update(runtime_env)
    env.update({
        "PORT": str(port), "OUT_DIR": str(server_dir), "LOG": str(log_path),
        "SGLANG_YUE2_VAE_DIR": str(vae_dir),
        "SGLANG_YUE2_WORKER_IDENTITY_FILE": str(server_dir / f"worker_identity_{port}.json"),
        "MIOPEN_FIND_MODE": "FAST", "SGLANG_USE_ROCM_CUDNN_BENCHMARK": "0",
    })
    cmd = ["rocprofv3", "-r", "--process-sync", "true",
           "--output-format", "csv",
           "--output-directory", str(traces), "--output-file", "trace",
           "--", "bash", str(Q / "scripts" / "serve_yue2_qual.sh"), arm]
    proc = subprocess.Popen(cmd, env=env, stdout=open(log_path, "w"),
                            stderr=subprocess.STDOUT, start_new_session=True)
    deadline = time.time() + 600
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"server/rocprof exited {proc.returncode}; see {log_path}")
        try:
            code, body = http_json(f"http://127.0.0.1:{port}/health", timeout=3)
            if code == 200 and body.get("status") == "ok":
                break
        except Exception:
            pass
        time.sleep(2)
    else:
        stop_process(proc)
        raise TimeoutError("server health timeout")
    for _ in range(90):
        if (server_dir / f"worker_identity_{port}.json").is_file():
            break
        time.sleep(1)
    code, identity = http_json(f"http://127.0.0.1:{port}/v1/audio/identity", timeout=120)
    if code != 200:
        stop_process(proc)
        raise RuntimeError(f"identity failed {code}")
    return proc, identity, traces


def _descendants(root_pid):
    out = []
    frontier = [root_pid]
    seen = set()
    while frontier:
        p = frontier.pop()
        try:
            txt = subprocess.check_output(["pgrep", "-P", str(p)], text=True).strip()
            kids = [int(x) for x in txt.splitlines() if x]
        except Exception:
            kids = []
        for k in kids:
            if k not in seen:
                seen.add(k); out.append(k); frontier.append(k)
    return out


def graceful_stop(proc):
    # send TERM once to the server process (root or child) and wait for normal exit,
    # letting rocprofv3 flush kernel trace CSV before process-group cleanup
    targets = [proc.pid] + _descendants(proc.pid)
    signaled = False
    for pid in targets:
        try:
            cmd = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
        except Exception:
            continue
        if "sglang_entry.py" in cmd or "serve_yue2_qual.sh" in cmd:
            try:
                os.kill(pid, signal.SIGINT); signaled = True
            except ProcessLookupError:
                pass
    try:
        proc.wait(timeout=90)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
    time.sleep(3)

def analyze(arm: str, out_dir: Path, rec: dict):
    csv_path = out_dir / "rocprof" / "trace_kernel_trace.csv"
    rows_all = list(csv.DictReader(csv_path.open(encoding="utf-8")))
    win_start = int(rec["formal_monotonic_start_ns"])
    win_end = int(rec["formal_monotonic_end_ns"])
    # small calibration tolerance: kernel timestamps and python monotonic share CLOCK_MONOTONIC
    events = []
    skipped_window = 0
    for r in rows_all:
        try:
            s = int(float(r["Start_Timestamp"])); e = int(float(r["End_Timestamp"]))
        except Exception:
            continue
        if not (win_start <= s <= win_end or win_start <= e <= win_end):
            skipped_window += 1
            continue
        if e < s:
            continue
        events.append({
            "kind": r.get("Kind"), "agent": r.get("Agent_Id"),
            "queue_id": r.get("Queue_Id"), "stream": r.get("Stream_Id"),
            "thread_id": r.get("Thread_Id"), "dispatch_id": r.get("Dispatch_Id"),
            "kernel_id": r.get("Kernel_Id"), "name": r.get("Kernel_Name"),
            "correlation_id": r.get("Correlation_Id"),
            "start_ns": s, "end_ns": e, "dur_us": round((e - s) / 1000.0, 3),
            "grid": [r.get("Grid_Size_X"), r.get("Grid_Size_Y"), r.get("Grid_Size_Z")],
            "workgroup": [r.get("Workgroup_Size_X"), r.get("Workgroup_Size_Y"),
                          r.get("Workgroup_Size_Z")],
        })
    events.sort(key=lambda x: (x["start_ns"], x["end_ns"]))
    stream_alias = {}
    for ev in events:
        st = str(ev["stream"])
        if st not in stream_alias:
            stream_alias[st] = f"stream_{len(stream_alias)}"
        ev["stream_alias"] = stream_alias[st]
        ev.pop("stream", None)
    gz = out_dir / "gpu_events.jsonl.gz"
    with gzip.open(gz, "wt", encoding="utf-8") as f:
        for i, ev in enumerate(events):
            f.write(json.dumps({**ev, "event_index": i}, ensure_ascii=False,
                               sort_keys=True) + "\n")
    counts = collections.Counter(ev["name"] for ev in events)
    totals = collections.Counter()
    for ev in events:
        totals[ev["name"]] += ev["dur_us"]
    def count_sub(sub):
        return sum(v for k, v in counts.items() if sub in k)
    def time_sub(sub):
        return sum(v for k, v in totals.items() if sub in k)
    resp = rec["response"]
    timing = resp.get("yue2_timing") or {}
    stage = resp.get("yue2_stage_seconds") or {}
    abc_s = float((timing.get("abc") or {}).get("seconds", 0.0))
    trans_s = float((timing.get("semantic") or {}).get("transition_seconds", 0.0))
    sem_s = float((timing.get("semantic") or {}).get("seconds", 0.0))
    nar_s = float(stage.get("yue2_nar_seconds") or 0.0)
    vae_s = float(resp.get("yue2_vae_decode_seconds") or stage.get("yue2_vae_decode_seconds") or 0.0)
    write_s = float(resp.get("yue2_vae_write_seconds") or 0.0)
    stage_durs = [("AR_ABC_plus_prefill", abc_s), ("AR_transition", trans_s),
                  ("AR_semantic", sem_s), ("NAR", nar_s), ("VAE_decode", vae_s)]
    stage_windows = []; stage_counts = {}
    gpu_first = events[0]["start_ns"] if events else None
    gpu_last = max((e["end_ns"] for e in events), default=None)
    total_d = sum(d for _, d in stage_durs)
    if gpu_first is not None and total_d > 0:
        span = gpu_last - gpu_first
        cur = float(gpu_first)
        for name, d in stage_durs:
            w = span * d / total_d
            mid_a = cur; mid_b = cur + w
            subset = [ev for ev in events
                      if mid_a <= (ev["start_ns"] + ev["end_ns"]) / 2 < mid_b]
            stage_windows.append({"stage": name, "start_ns": int(mid_a), "end_ns": int(mid_b),
                                  "reported_seconds": d})
            stage_counts[name] = {
                "gpu_events": len(subset),
                "gemv_int8": sum(1 for x in subset if "gemv_int8" in x["name"]),
                "quant_fused": sum(1 for x in subset if "quantize_act_h128" in x["name"]),
                "gemv_bf16": sum(1 for x in subset if "gemv_bf16" in x["name"]),
                "busy_union_us": round(union_len([(x["start_ns"] / 1000, x["end_ns"] / 1000)
                                                  for x in subset]), 3),
            }
            cur += w
    abc_steps = int((timing.get("abc") or {}).get("output_tokens", 0))
    sem_steps = int((timing.get("semantic") or {}).get("output_tokens", 0))
    steps = abc_steps + sem_steps
    gemv_int8 = count_sub("gemv_int8")
    quant_fused = count_sub("quantize_act_h128")
    gemv_bf16 = count_sub("gemv_bf16")
    busy_union_us = union_len([(ev["start_ns"] / 1000.0, ev["end_ns"] / 1000.0) for ev in events])
    sum_dur_us = sum(ev["dur_us"] for ev in events)
    summary = {
        "schema": "yue2-qual-http-trace-summary/1",
        "profiler": "rocprofv3 --runtime-trace --output-format csv",
        "arm": arm, "request_id": rec["response"].get("id"),
        "request_started_utc": rec["started_utc"],
        "request_finished_utc": rec["finished_utc"],
        "client_wall_s": rec["client_wall_s"],
        "server_inference_time_s": resp.get("inference_time_s"),
        "identity_digest": rec["identity_digest"],
        "trace_csv_alias": "trace_kernel_trace.csv",
        "trace_csv_sha256": sha256_file(csv_path),
        "trace_csv_bytes": csv_path.stat().st_size,
        "formal_window_monotonic_ns": [win_start, win_end],
        "warmup_window_monotonic_ns": [rec["warmup_monotonic_start_ns"],
                                       rec["warmup_monotonic_end_ns"]],
        "warmup_not_counted": True,
        "reconciliation": {
            "raw_trace_events": len(rows_all),
            "raw_kernel_csv_rows": len(rows_all),
            "rows_outside_formal_window": skipped_window,
            "gpu_events_filtered": len(events),
            "exported_gpu_event_rows": len(events),
            "summary_kernel_dispatch_sum": sum(counts.values()),
            "unique_gpu_kernel_names": len(counts),
            "export_sha256": sha256_file(gz),
            "export_bytes": gz.stat().st_size,
        },
        "gpu_timeline": {
            "first_event_start_ns": gpu_first, "last_event_end_ns": gpu_last,
            "gpu_busy_union_us": round(busy_union_us, 3),
            "sum_kernel_durations_us": round(sum_dur_us, 3),
            "overlap_avoided_us": round(sum_dur_us - busy_union_us, 3),
            "stream_aliases": stream_alias,
        },
        "decode_counts": {
            "abc_output_tokens": abc_steps, "semantic_output_tokens": sem_steps,
            "decode_steps_reported": steps,
            "int8_gemv_launches_total": gemv_int8,
            "fused_quant_launches_total": quant_fused,
            "bf16_gemv_launches_total": gemv_bf16,
            "int8_gemv_per_decode_step": (gemv_int8 / steps) if steps else None,
            "fused_quant_per_decode_step": (quant_fused / steps) if steps else None,
            "int8_gemv_duration_us": round(time_sub("gemv_int8"), 3),
            "fused_quant_duration_us": round(time_sub("quantize_act_h128"), 3),
        },
        "stage_timing_response": {
            "abc_seconds": abc_s, "transition_seconds": trans_s,
            "semantic_seconds": sem_s, "nar_seconds": nar_s,
            "ar_total_seconds": timing.get("total_seconds"),
            "vae_decode_seconds": vae_s, "vae_write_seconds": write_s,
        },
        "stage_windows": stage_windows,
        "stage_counts": stage_counts,
        "stage_window_method": "proportional partition of observed kernel span by response stage durations",
        "top_kernels_by_time": [
            {"kernel": k, "count": counts[k], "total_us": round(totals[k], 3),
             "avg_us": round(totals[k] / counts[k], 3)}
            for k in sorted(totals, key=lambda x: totals[x], reverse=True)[:25]],
        "warmup_wall_s": rec["warmup_wall_s"],
    }
    atomic_json(out_dir / "summary.json", summary)
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state-root", type=Path, required=True)
    ap.add_argument("--port", type=int, default=30095)
    ap.add_argument("--vae-dir", type=Path, required=True)
    ap.add_argument("--upstream-song", type=Path, required=True)
    ap.add_argument("--arms", default="A,R,B")
    args = ap.parse_args()
    state = args.state_root
    state.mkdir(parents=True, exist_ok=True)
    prompt = parse_prompt(args.upstream_song)
    vae_sha = EXPECTED["vae_default_sha256"] if args.vae_dir.name == "YuE2-Vae" else EXPECTED["vae_legacy_sha256"]
    runtime_env = dict(os.environ)
    for arm in [a.strip() for a in args.arms.split(",") if a.strip()]:
        out_dir = state / arm
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"[rocprof trace] starting arm {arm}", flush=True)
        proc, identity, traces = launch(arm, args.vae_dir, out_dir, args.port, runtime_env)
        try:
            errs = identity_checks(identity, arm, vae_sha)
            if errs:
                raise RuntimeError(f"identity fail {errs}")
            identity_digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
            atomic_json(out_dir / "identity.json", identity)
            (out_dir / "audio").mkdir(exist_ok=True)
            base_payload = {
                "style": prompt["style"], "lyrics": prompt["lyrics"],
                "cot": "full", "cfg_scale": 1.0, "abc": None, "seed": 831001,
                "ode_steps": 32, "abc_max_tokens": 32, "semantic_max_tokens": 64,
                "vae_core_frames": 1024, "vae_halo_frames": 16,
                "output_path": str(out_dir / "audio"), "output_file_name": "warmup.wav",
                "id": f"trace_warmup_{arm}"}
            w0 = time.monotonic_ns(); t0 = time.perf_counter()
            ws, wr = http_json(f"http://127.0.0.1:{args.port}/v1/audio/generations", base_payload, timeout=900)
            w1 = time.monotonic_ns(); wwall = time.perf_counter() - t0
            if ws != 200:
                raise RuntimeError(f"warmup fail {ws} {wr}")
            payload = dict(base_payload)
            payload.update({"output_file_name": "formal.wav", "id": f"trace_formal_{arm}",
                            "seed": 831002})
            f0 = time.monotonic_ns(); t1 = time.perf_counter()
            started = utcnow()
            fs, resp = http_json(f"http://127.0.0.1:{args.port}/v1/audio/generations", payload, timeout=900)
            finished = utcnow()
            f1 = time.monotonic_ns(); wall = time.perf_counter() - t1
            if fs != 200:
                raise RuntimeError(f"formal fail {fs} {resp}")
            rec = {
                "schema": "yue2-qual-http-rocprof-record/1", "arm": arm,
                "request_id": resp.get("id"), "started_utc": started,
                "finished_utc": finished, "client_wall_s": round(wall, 6),
                "warmup_wall_s": round(wwall, 6),
                "warmup_monotonic_start_ns": w0, "warmup_monotonic_end_ns": w1,
                "formal_monotonic_start_ns": f0, "formal_monotonic_end_ns": f1,
                "response": resp, "identity_digest": identity_digest,
                "recorded_utc": utcnow(),
            }
            atomic_json(out_dir / "trace_record.json", rec)
        finally:
            graceful_stop(proc)
            time.sleep(3)
        summary = analyze(arm, out_dir, rec)
        print(f"[rocprof trace] {arm} events={summary['reconciliation']['gpu_events_filtered']} "
              f"gemv_int8={summary['decode_counts']['int8_gemv_launches_total']} "
              f"quant_fused={summary['decode_counts']['fused_quant_launches_total']} "
              f"steps={summary['decode_counts']['decode_steps_reported']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
