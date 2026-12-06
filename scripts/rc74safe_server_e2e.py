#!/usr/bin/env python3
"""RC7.4-PERF.3-SAFE — HTTP server/client end-to-end timing for one arm.

Starts `sglang serve` with an explicit profile (S0 or S3), waits for /health,
issues one /v1/audio/generations request, measures Client E2E with a monotonic
clock, and records the server-reported fields. One request per server start so
arm identity is unambiguous; the profile env is recorded in the receipt.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

MODEL = os.environ.get("YUE2_MODEL_DIR", "/data/yue2/models/YuE2-3B")
VAE = os.environ.get("YUE2_VAE_DIR", "/data/yue2/models/YuE2-Vae-legacy")
VENV = os.environ.get("YUE2_VENV", "/data/yue2/environments/yue2-gfx1100")
OUT = Path(os.environ.get("RC74SAFE_OUT", "/data/yue2/experiments/out"))

REQUEST = {
    "style": "acoustic folk, fingerpicked guitar, warm male vocal, 92 bpm",
    "lyrics": "[verse]\nMorning light across the wire\nEvery little town is waking\n[chorus]\nHold the road and hold the fire\nThere is music in the making",
    "seed": 831001,
    "cot": "full",
    "ode_steps": 32,
    "abc_max_tokens": 1024,
    "semantic_max_tokens": 2048,
    "vae_core_frames": 1024,
    "vae_halo_frames": 16,
}


def profile_env(arm: str) -> dict:
    rows1, fused = {"S0": ("0", "0"), "S1": ("1", "0"),
                    "S2": ("0", "1"), "S3": ("1", "1")}[arm]
    env = dict(os.environ)
    env.update({
        "SGLANG_YUE2_JIT_GEMV": "1",
        "SGLANG_YUE2_JIT_GEMV_ROWS1": rows1,
        "SGLANG_YUE2_FUSED_GEMV": fused,
        "SGLANG_YUE2_STEP_GRAPH": "0",
        "SGLANG_YUE2_FAST_SAMPLER": "0",
        "SGLANG_YUE2_FAST_NAR": "0",
        "SGLANG_YUE2_FA3": "0",
        "SGLANG_YUE2_BATCHED_AR": "0",
        "SGLANG_YUE2_SESSION": "1",
        "SGLANG_YUE2_GRAPH_POOL": "0",
        "SGLANG_YUE2_FUSED_DECODE": "0",
        "SGLANG_YUE2_VAE_DIR": VAE,
        "SGLANG_YUE2_CAPTURE_LOGITS": "0",
        "MIOPEN_FIND_MODE": "2",
        "CPATH": "/opt/rocm/include",
        "TORCH_EXTENSIONS_DIR": "/data/yue2/jit-cache",
        "ROCR_VISIBLE_DEVICES": "0",
        "FLASHINFER_DISABLE_VERSION_CHECK": "1",
    })
    env["PATH"] = f"{VENV}/bin:" + env.get("PATH", "")
    env["VIRTUAL_ENV"] = VENV
    return env


def wait_health(port: int, proc: subprocess.Popen, deadline_s: int) -> float:
    t0 = time.monotonic()
    while time.monotonic() - t0 < deadline_s:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited early rc={proc.returncode}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3) as r:
                if r.status == 200:
                    return time.monotonic() - t0
        except Exception:
            time.sleep(2)
    raise TimeoutError("server health timeout")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["S0", "S1", "S2", "S3"])
    ap.add_argument("--port", type=int, default=31077)
    ap.add_argument("--out", required=True)
    ap.add_argument("--health-timeout", type=int, default=900)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / "server.log"
    env = profile_env(args.arm)
    cmd = [f"{VENV}/bin/sglang", "serve", "--model-path", MODEL,
           "--host", "127.0.0.1", "--port", str(args.port), "--num-gpus", "1",
           "--ulysses-degree", "1", "--ring-degree", "1", "--warmup-mode", "off"]
    log = open(log_path, "wb")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env,
                            start_new_session=True)
    receipt = {"schema": "rc74safe-server-e2e/1", "arm": args.arm,
               "cmd": cmd, "profile": {k: env[k] for k in env
                                        if k.startswith("SGLANG_YUE2_")
                                        or k in ("MIOPEN_FIND_MODE", "ROCR_VISIBLE_DEVICES")},
               "request": REQUEST,
               "server_pid": proc.pid}
    try:
        boot = wait_health(args.port, proc, args.health_timeout)
        receipt["server_boot_s"] = round(boot, 2)
        time.sleep(3)
        body = json.dumps(REQUEST).encode()
        req = urllib.request.Request(
            f"http://127.0.0.1:{args.port}/v1/audio/generations", data=body,
            headers={"Content-Type": "application/json"}, method="POST")
        t_client0 = time.monotonic()
        with urllib.request.urlopen(req, timeout=1800) as resp:
            payload = json.loads(resp.read())
        client_s = time.monotonic() - t_client0
        receipt["client_e2e_s"] = round(client_s, 3)
        receipt["response"] = payload
        audio_path = Path(payload.get("audio", ""))
        if audio_path.is_file():
            import wave
            with wave.open(str(audio_path)) as w:
                dur = w.getnframes() / w.getframerate()
                receipt["audio"] = {
                    "path": str(audio_path), "sample_rate": w.getframerate(),
                    "frames": w.getnframes(), "channels": w.getnchannels(),
                    "duration_s": round(dur, 3)}
                receipt["client_full_rtf"] = round(client_s / dur, 6)
        receipt["status"] = "PASS"
    except Exception as exc:
        receipt["status"] = "FAIL"
        receipt["error"] = f"{type(exc).__name__}: {exc}"
        receipt["server_log_tail"] = log_path.read_text(errors="replace")[-3000:]
    finally:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except Exception:
            pass
        try:
            proc.wait(timeout=120)
        except Exception:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except Exception:
                pass
    receipt["timestamp_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    (out / "receipt.json").write_text(json.dumps(receipt, indent=1) + "\n")
    print(json.dumps({k: receipt.get(k) for k in
                      ("status", "server_boot_s", "client_e2e_s", "client_full_rtf",
                       "audio", "error")}, indent=1))
    return 0 if receipt["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
