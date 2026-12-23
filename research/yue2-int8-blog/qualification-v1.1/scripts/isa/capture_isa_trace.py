#!/usr/bin/env python3
"""Capture fresh A/R/B real HTTP requests under rocprofv3 + HIP load probe.

Produces, per arm, the formal-window kernel dispatch trace summary, full
sanitized GPU event export, raw HIP fatbin/symbol registration events tied to
the actual loaded extension path/hash, and the request/runtime identity.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

Q = Path(__file__).resolve().parents[1].parents[1]
sys.path.insert(0, str(Q / "scripts"))
from run_mechanism import (EXPECTED, http_json, identity_checks, parse_prompt,  # noqa: E402
                           utcnow, sha256_file)
from run_kernel_trace_rocprof import analyze, graceful_stop, launch, atomic_json  # noqa: E402


def alias_caller(path: str) -> str:
    if "yue2_int8_block_gemv" in path:
        return "alias:ext/yue2_int8_block_gemv_12c4e7fc6b19df56.so"
    if "yue2_gemv" in path:
        return "alias:ext/yue2_gemv.so"
    return "alias:other-runtime-library"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state-root", type=Path, required=True)
    ap.add_argument("--port", type=int, default=30096)
    ap.add_argument("--vae-dir", type=Path, required=True)
    ap.add_argument("--upstream-song", type=Path, required=True)
    ap.add_argument("--arms", default="A,R,B")
    ap.add_argument("--preload", type=Path, required=True)
    args = ap.parse_args()
    state = args.state_root
    state.mkdir(parents=True, exist_ok=True)
    prompt = parse_prompt(args.upstream_song)
    vae_sha = EXPECTED["vae_default_sha256"] if args.vae_dir.name == "YuE2-Vae" else EXPECTED["vae_legacy_sha256"]
    for arm in [a.strip() for a in args.arms.split(",") if a.strip()]:
        out_dir = state / arm
        out_dir.mkdir(parents=True, exist_ok=True)
        reg_log = out_dir / "hip_registry_raw.jsonl"
        reg_log.unlink(missing_ok=True)
        runtime_env = dict(os.environ)
        runtime_env["HIP_REG_LOG"] = str(reg_log)
        runtime_env["LD_PRELOAD"] = str(args.preload)
        print(f"[isa trace] starting arm {arm}", flush=True)
        proc, identity, traces = launch(arm, args.vae_dir, out_dir, args.port, runtime_env)
        server_pid = proc.pid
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
                "id": f"isa_warmup_{arm}"}
            w0 = time.monotonic_ns(); t0 = time.perf_counter()
            ws, wr = http_json(f"http://127.0.0.1:{args.port}/v1/audio/generations",
                               base_payload, timeout=900)
            w1 = time.monotonic_ns(); wwall = time.perf_counter() - t0
            if ws != 200:
                raise RuntimeError(f"warmup fail {ws} {wr}")
            payload = dict(base_payload)
            payload.update({"output_file_name": "formal.wav", "id": f"isa_formal_{arm}",
                            "seed": 831002})
            f0 = time.monotonic_ns(); t1 = time.perf_counter()
            started = utcnow()
            fs, resp = http_json(f"http://127.0.0.1:{args.port}/v1/audio/generations",
                                 payload, timeout=900)
            finished = utcnow()
            f1 = time.monotonic_ns(); wall = time.perf_counter() - t1
            if fs != 200:
                raise RuntimeError(f"formal fail {fs} {resp}")
            rec = {
                "schema": "yue2-qual-isa-http-trace-record/1", "arm": arm,
                "request_id": resp.get("id"), "started_utc": started,
                "finished_utc": finished, "client_wall_s": round(wall, 6),
                "warmup_wall_s": round(wwall, 6),
                "warmup_monotonic_start_ns": w0, "warmup_monotonic_end_ns": w1,
                "formal_monotonic_start_ns": f0, "formal_monotonic_end_ns": f1,
                "server_pid": server_pid, "response": resp,
                "identity_digest": identity_digest, "recorded_utc": utcnow(),
            }
            atomic_json(out_dir / "trace_record.json", rec)
        finally:
            graceful_stop(proc)
            time.sleep(3)
        summary = analyze(arm, out_dir, rec)
        # Filter and sanitize actual extension load/registration lines.
        reg_rows = []
        if reg_log.is_file():
            for line in reg_log.read_text(errors="replace").splitlines():
                try:
                    ev = json.loads(line)
                except Exception:
                    continue
                caller = str(ev.get("caller", ""))
                if "yue2_int8_block_gemv" not in caller and "yue2_gemv" not in caller:
                    continue
                alias = alias_caller(caller)
                ev["caller"] = alias
                ev["loaded_object_sha256"] = sha256_file(Path(caller))
                ev["loaded_object_bytes"] = Path(caller).stat().st_size
                ev["server_pid"] = server_pid
                reg_rows.append(ev)
        reg_out = out_dir / "registry_filtered.jsonl"
        reg_out.write_text("".join(json.dumps(x, sort_keys=True) + "\n" for x in reg_rows))
        # demangle registered device names and join against dispatch names
        symbol_map = {}
        for ev in reg_rows:
            name = ev.get("device_name", "")
            dem = subprocess.run(["c++filt", name], capture_output=True, text=True).stdout.strip()
            symbol_map.setdefault(name, {"mangled": name, "demangled": dem,
                                         "handles": set(), "registry_events": 0})
            symbol_map[name]["handles"].add(ev.get("handle"))
            symbol_map[name]["registry_events"] += 1
        import collections, gzip
        all_counts = collections.Counter()
        all_totals = collections.Counter()
        with gzip.open(out_dir / "gpu_events.jsonl.gz", "rt") as f:
            for line in f:
                ev = json.loads(line)
                all_counts[ev["name"]] += 1
                all_totals[ev["name"]] += ev["dur_us"]
        for ent in symbol_map.values():
            ent["handles"] = sorted(x for x in ent["handles"] if x)
            ent["dispatch_count_formal_window"] = int(all_counts.get(ent["demangled"], 0))
            ent["dispatch_total_us_formal_window"] = round(
                float(all_totals.get(ent["demangled"], 0.0)), 3)
        summary["isa_registry"] = {
            "server_pid": server_pid,
            "loaded_events_file": "registry_filtered.jsonl",
            "loaded_events_sha256": sha256_file(reg_out),
            "loaded_events_count": len(reg_rows),
            "symbols": list(symbol_map.values()),
        }
        atomic_json(out_dir / "summary.json", summary)
        print(f"[isa trace] {arm} pid={server_pid} registry={len(reg_rows)} "
              f"events={summary['reconciliation']['gpu_events_filtered']} "
              f"int8_gemv={summary['decode_counts']['int8_gemv_launches_total']} "
              f"fused_quant={summary['decode_counts']['fused_quant_launches_total']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
