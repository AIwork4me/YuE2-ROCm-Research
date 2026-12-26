#!/usr/bin/env python3
"""Capture real HTTP POST graph-replay torch.profiler traces for A/R/B."""
from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

Q = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Q / "scripts"))
from run_mechanism import (EXPECTED, VramSampler, http_json, identity_checks,  # noqa: E402
                           parse_prompt, sha256_file, start_server, stop_process, utcnow)
from run_mechanism import atomic_json  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state-root", type=Path, required=True)
    ap.add_argument("--port", type=int, default=30095)
    ap.add_argument("--vae-dir", type=Path, default=Path(os.environ.get("MODEL_ROOT", "models")) / "YuE2-Vae")
    ap.add_argument("--upstream-song", type=Path,
                    default=Path(os.environ.get("YUE2_UPSTREAM_SONG", "inputs/upstream_song.json")))
    ap.add_argument("--arms", default="A,R,B")
    ap.add_argument("--semantic-tokens", type=int, default=64)
    ap.add_argument("--abc-tokens", type=int, default=32)
    args = ap.parse_args()
    state = args.state_root
    state.mkdir(parents=True, exist_ok=True)
    prompt = parse_prompt(args.upstream_song)
    vae_sha = EXPECTED["vae_default_sha256"] if args.vae_dir.name == "YuE2-Vae" else EXPECTED["vae_legacy_sha256"]
    base_url = f"http://127.0.0.1:{args.port}"
    runtime_env = dict(os.environ)
    for arm in [a.strip() for a in args.arms.split(",") if a.strip()]:
        arm_root = state / arm
        trace_dir = arm_root / "traces"
        server_dir = arm_root / "server"
        log_path = arm_root / "server.log"
        for d in (trace_dir, server_dir):
            d.mkdir(parents=True, exist_ok=True)
        runtime_env["SGLANG_YUE2_HTTP_TRACE_DIR"] = str(trace_dir)
        print(f"[trace] starting arm {arm}", flush=True)
        proc, identity = start_server(arm, args.vae_dir, server_dir, log_path,
                                      args.port, runtime_env)
        try:
            errs = identity_checks(identity, arm, vae_sha)
            if errs:
                raise RuntimeError(f"identity fail: {errs}")
            identity_digest = __import__("hashlib").sha256(
                json.dumps(identity, sort_keys=True).encode()).hexdigest()
            atomic_json(arm_root / "identity.json", identity)
            base_payload = {
                "style": prompt["style"], "lyrics": prompt["lyrics"],
                "cot": "full", "cfg_scale": 1.0, "abc": None, "seed": 831001,
                "ode_steps": 32, "abc_max_tokens": args.abc_tokens,
                "semantic_max_tokens": args.semantic_tokens,
                "vae_core_frames": 1024, "vae_halo_frames": 16,
                "output_path": str(arm_root / "audio"),
                "output_file_name": "warmup.wav",
                "id": f"trace_warmup_{arm}",
            }
            (arm_root / "audio").mkdir(exist_ok=True)
            t0 = time.perf_counter()
            ws, wr = http_json(base_url + "/v1/audio/generations", base_payload, timeout=600)
            warm_wall = time.perf_counter() - t0
            if ws != 200:
                raise RuntimeError(f"warmup failed {ws} {wr}")
            payload = dict(base_payload)
            payload.update({"output_file_name": "formal.wav", "id": f"trace_formal_{arm}",
                            "seed": 831002, "trace_profile": True})
            t0 = time.perf_counter()
            started = utcnow()
            status, response = http_json(base_url + "/v1/audio/generations", payload, timeout=900)
            finished = utcnow()
            wall = time.perf_counter() - t0
            if status != 200:
                raise RuntimeError(f"trace request failed {status} {response}")
            trace_info = response.get("yue2_trace") or {}
            trace_name = trace_info.get("file_name")
            trace_path = trace_dir / trace_name if trace_name else None
            if not trace_path or not trace_path.is_file():
                raise RuntimeError("missing profiler trace")
            rec = {
                "schema": "yue2-qual-http-trace-record/1",
                "arm": arm, "request_id": response.get("id"),
                "warmup_wall_s": round(warm_wall, 6),
                "warmup_request_sha256": __import__("hashlib").sha256(
                    json.dumps(base_payload, sort_keys=True).encode()).hexdigest(),
                "formal_payload_sha256": __import__("hashlib").sha256(
                    json.dumps(payload, sort_keys=True).encode()).hexdigest(),
                "started_utc": started, "finished_utc": finished,
                "client_wall_s": round(wall, 6),
                "response": response,
                "identity_digest": identity_digest,
                "trace_file": str(trace_path),
                "trace_sha256": sha256_file(trace_path),
                "trace_bytes": trace_path.stat().st_size,
                "warmup_not_profiled": True,
                "trace_window_note": "torch.profiler active around POST /v1/audio/generations "
                                     "process_generation_batch (full pipeline incl. AR/NAR/VAE/write)",
                "recorded_utc": utcnow(),
            }
            atomic_json(arm_root / "trace_record.json", rec)
            print(f"[trace] {arm} complete id={rec['request_id']} bytes={rec['trace_bytes']} "
                  f"wall={wall:.2f}s", flush=True)
        finally:
            stop_process(proc)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
