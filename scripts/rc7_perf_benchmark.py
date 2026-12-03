#!/usr/bin/env python3
"""RC7 M6 — Controlled end-to-end benchmark driver (40-second workload).

Mission-fixed quality contract (Mode F Fixed-Budget):
  cot=full, ode_steps=32, abc_max_tokens=4096, semantic_max_tokens=1000,
  temperature 1.0, top_p 0.95, top_k 100, repetition_penalty 1.2,
  cfg_scale 1.0, output_sample_rate 48000, vae_core_frames 1024, halo 16.

Arms (env matrix, one server boot per arm):
  A0  reference:  flash+capture baseline (sglang-latest venv, default MIOpen)
  B1  +MIOPEN_FIND_MODE=2 (rc7 venv)
  B2  +SGLANG_YUE2_JIT_GEMV=1
  B3  +both (candidate)

Client-side timing from request submit to validated audio (RTF contract).
Runs under the physical GPU lock via run_with_server.sh lifecycle wrapper.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
LYRICS = REPO / "examples/rc7_40s/lyrics_en.txt"
STYLE = REPO / "examples/rc7_40s/style.txt"

ARM_ENV = {
    "A0": {},  # reference venv, nothing extra (uses YUE2_VENV override)
    "B1": {"MIOPEN_FIND_MODE": "2"},
    "B2": {"SGLANG_YUE2_JIT_GEMV": "1",
           "TORCH_EXTENSIONS_DIR": "/data/yue2/rc7/jit-cache/torch-ext",
           "CPATH": "/opt/rocm/include"},
    "B3": {"MIOPEN_FIND_MODE": "2",
           "SGLANG_YUE2_JIT_GEMV": "1",
           "TORCH_EXTENSIONS_DIR": "/data/yue2/rc7/jit-cache/torch-ext",
           "CPATH": "/opt/rocm/include"},
}
REF_VENV = "/data/yue2/environments/generation"
RC7_VENV = "/data/yue2/environments/generation-rc7"


def make_request(port: int, out_dir: Path, seed: int, semantic_budget: int = 1000) -> dict:
    return {
        "style": STYLE.read_text(),
        "lyrics": LYRICS.read_text(),
        "seed": seed,
        "output_path": str(out_dir),
        "output_file_name": "song.wav",
        "artifacts_dir": str(out_dir / "candidate_0"),
        "id": f"rc7_40s_{seed}",
        "cot": "full",
        "ode_steps": 32,
        "semantic_max_tokens": semantic_budget,
        "abc_max_tokens": 4096,
        "vae_core_frames": 1024,
        "vae_halo_frames": 16,
    }


def run_arm(arm: str, seed: int, out_root: Path, port: int = 31100,
            requests_per_boot: int = 1, semantic_budget: int = 1000) -> dict | list:
    out_dir = out_root / f"{arm}_s{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    req = make_request(port, out_dir, seed, semantic_budget)
    req_path = out_dir / "request.json"
    req_path.write_text(json.dumps(req, indent=1))

    env = dict(os.environ)
    env.update(ARM_ENV[arm])
    env["YUE2_WORKSPACE"] = "/data/yue2"
    env["YUE2_VENV"] = REF_VENV if arm == "A0" else RC7_VENV
    env["PORT"] = str(port)

    curl = (
        "curl", "-sS", "-X", "POST",
        f"http://127.0.0.1:{port}/v1/audio/generations",
        "-H", "Content-Type: application/json",
        "--data-binary", f"@{req_path}",
    )
    parts = []
    for i in range(requests_per_boot):
        # request 0 is the cold/warmup request with its own out dir
        if i == 0 and requests_per_boot > 1:
            warm_dir = out_dir / "warmup"
            warm_dir.mkdir(exist_ok=True)
            wreq = dict(req)
            wreq["output_path"] = str(warm_dir)
            wreq["output_file_name"] = "song.wav"
            wreq["artifacts_dir"] = str(warm_dir / "candidate_0")
            wpath = out_dir / "request_warmup.json"
            wpath.write_text(json.dumps(wreq, indent=1))
            target = wpath
        else:
            target = req_path
        parts.append(
            f'echo "REQ_START_{i} $(date +%s.%N)"; '
            f'curl -sS -X POST http://127.0.0.1:{port}/v1/audio/generations '
            f'-H "Content-Type: application/json" '
            f'--data-binary @{target}; '
            f'echo "REQ_END_{i} $(date +%s.%N)"')
    inner = " ; sleep 3 ; ".join(parts)
    cmd = [
        "bash", str(REPO / "scripts/campaign_ops/run_with_server.sh"),
        "--log-dir", "/data/yue2/logs",
        "--port", str(port),
        "--",
        "bash", "-c", inner,
    ]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True,
                          timeout=3600)
    client_e2e = time.perf_counter() - t0
    # parse per-request wall times from the REQ_START/REQ_END markers
    import re
    request_walls = []
    for i in range(requests_per_boot):
        m = re.search(
            rf"REQ_START_{i} (\d+\.\d+).*REQ_END_{i} (\d+\.\d+)",
            proc.stdout or "", re.S)
        if m:
            request_walls.append(round(float(m.group(2)) - float(m.group(1)), 2))
    body = {}
    try:
        m = re.search(r"\{.*inference_time_s.*\}", proc.stdout or "", re.S)
        if m:
            body = json.loads(m.group(0).split("\n")[-1])
    except Exception:
        pass
    result = {
        "arm": arm, "seed": seed, "client_e2e_seconds": round(client_e2e, 2),
        "request_wall_seconds": request_walls,
        "curl_rc": proc.returncode,
        "inference_time_s": body.get("inference_time_s"),
        "audio_path": body.get("audio"),
        "request_id": body.get("id"),
        "stdout_tail": (proc.stdout or "")[-600:],
        "stderr_tail": (proc.stderr or "")[-400:],
    }
    # pull the per-phase receipt from the candidate bundle (direct-curl flow:
    # token counts from the .npy artifacts, audio from the wav)
    import numpy as np
    cand = out_dir / "candidate_0"
    if cand.is_dir():
        try:
            abc_n = int(np.load(cand / "abc_tokens.npy").shape[0])
            sem_n = int(np.load(cand / "semantic.npy").shape[0])
            result.update({"abc_tokens": abc_n, "semantic_tokens": sem_n,
                           "truncated": sem_n >= 1000})
        except Exception:
            pass
        try:
            import soundfile as sf
            info = sf.info(out_dir / "song.wav")
            result["audio_seconds"] = round(info.duration, 2)
            e2e = (request_walls or [client_e2e])[-1]
            result["measured_request_seconds"] = e2e
            result["rtf"] = round(e2e / result["audio_seconds"], 3)
            result["realtime_multiplier"] = round(result["audio_seconds"] / e2e, 2)
        except Exception:
            pass
        rj = cand / "result.json"
        if rj.is_file():
            r = json.loads(rj.read_text())
            t = r.get("timing", {})
            abc, sem = t.get("abc", {}), t.get("semantic", {})
            result.update({
                "abc_seconds": round(abc.get("seconds", 0), 2),
                "semantic_seconds": round(sem.get("seconds", 0), 2),
                "ar_total_seconds": round(t.get("total_seconds", 0), 2),
                "result_sha256": r.get("result_sha256"),
            })
            for k in ("ode_steps_executed", "cot", "ode_steps", "abc_eos",
                      "semantic_eos"):
                if k in r:
                    result[k] = r[k]
    (out_dir / "receipt.json").write_text(json.dumps(result, indent=1))
    return result


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="A0,B1,B2,B3")
    ap.add_argument("--seeds", default="831001")
    ap.add_argument("--out-root", default="/data/yue2/rc7/e2e_40s")
    ap.add_argument("--port", type=int, default=31100)
    ap.add_argument("--requests-per-boot", type=int, default=1,
                    help="2 = warmup request + measured steady-state request")
    ap.add_argument("--semantic-budget", type=int, default=1000,
                    help="1000 = Mode F fixed budget; 1250+ = Mode C complete song")
    args = ap.parse_args()

    results = []
    for arm in args.arms.split(","):
        for seed in [int(s) for s in args.seeds.split(",")]:
            print(f"[arm {arm} seed {seed}] booting server + generating ...", flush=True)
            try:
                r = run_arm(arm, seed, Path(args.out_root), args.port,
                            args.requests_per_boot, args.semantic_budget)
                if isinstance(r, dict):
                    results.append(r)
            except Exception as exc:
                results.append({"arm": arm, "seed": seed, "error": str(exc)[:300]})
            print(json.dumps(results[-1], indent=1), flush=True)
            time.sleep(10)
    out = Path(args.out_root) / "receipts.json"
    out.write_text(json.dumps(results, indent=1))
    print(f"[saved] {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
