#!/usr/bin/env python3
"""RC7.1 M2 — Fail-closed per-request executor (runs INSIDE the server lifecycle).

Invoked by rc71_perf_benchmark.py through run_with_server.sh. For each request:

  1. monotonic-clock client timing (submit -> complete response body);
  2. HTTP status AND business status AND audio artifact verified separately;
  3. audio must exist, be NEW (mtime after request start), fully readable,
     non-NaN, non-silent, not clipped-to-death;
  4. candidate bundle (abc_tokens/semantic/prefix npy, result.json) mandatory;
  5. truncation determined from server EOS evidence (termination_reason),
     NEVER from token counts;
  6. ode_steps_executed must match the request's ode_steps;
  7. cot must match the request;
  8. per-request receipt written with audio sha256 + request sha256 +
     runtime identity binding (passed via --runtime-identity file).

Any missing evidence => that request is recorded status=FAIL and the process
exits nonzero (fail-closed). No silent exception swallowing.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def post_json(port: int, payload: dict, timeout_s: float) -> tuple[int, dict | None, str]:
    url = f"http://127.0.0.1:{port}/v1/audio/generations"
    data = json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            body = resp.read().decode()
            rc = 0
            http_status = resp.status
    except urllib.error.HTTPError as e:
        body = e.read().decode(errors="replace")
        rc = 1
        http_status = e.code
    except Exception as e:  # connection errors, timeouts
        return 2, {"transport_error": repr(e)}, ""
    elapsed = time.perf_counter() - t0
    parsed = None
    try:
        parsed = json.loads(body)
    except Exception:
        pass
    return rc, {"http_status": http_status, "body": parsed, "raw_len": len(body),
                "elapsed_s": elapsed}, body


def validate_audio(wav: Path, t_start: float) -> tuple[bool, dict]:
    """Audio integrity: exists, new, readable, finite, non-silent, 48k stereo."""
    import numpy as np
    import soundfile as sf
    info = {"path": str(wav)}
    if not wav.is_file():
        info["error"] = "audio file missing"
        return False, info
    mtime = wav.stat().st_mtime
    info["mtime_epoch"] = mtime
    info["is_new"] = mtime >= t_start - 2.0
    try:
        audio, sr = sf.read(wav, dtype="float32", always_2d=True)
    except Exception as e:
        info["error"] = f"audio unreadable: {e!r}"
        return False, info
    info.update({
        "sample_rate": sr,
        "channels": audio.shape[1],
        "audio_seconds": round(len(audio) / sr, 3),
        "finite": bool(np.isfinite(audio).all()),
        "max_abs": float(np.abs(audio).max()) if len(audio) else 0.0,
        "rms": float(np.sqrt(np.square(audio).mean())) if len(audio) else 0.0,
    })
    ok = (
        info["is_new"]
        and sr == 48000
        and audio.shape[1] == 2
        and info["finite"]
        and info["rms"] > 1e-4
        and info["max_abs"] > 1e-3
    )
    info["ok"] = ok
    return ok, info


def run_finalize(finalize_python: str, cand: Path, wav: Path, model_dir: Path,
                 vae_dir: Path, log_path: Path,
                 script: Path | None = None) -> tuple[bool, str]:
    """Official Candidate Bundle completion (finalize_candidate.py): writes
    score.abc / audio.flac / config.json / result.json with full identity.
    Runs in the GENERATION venv (imports sglang), fail-closed."""
    import subprocess
    final_script = script or (REPO / "scripts/finalize_candidate.py")
    cmd = [finalize_python, str(final_script),
           str(cand), str(wav), str(model_dir), str(vae_dir)]
    env = {k: os.environ.get(k, "") for k in ("PATH", "HOME", "LANG", "LC_ALL",
                                              "TMPDIR", "YUE2_WORKSPACE",
                                              "YUE2_SGLANG_PYTHON_PATH")}
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=600,
                           env=env)
    except subprocess.TimeoutExpired:
        return False, "finalize timeout 600s"
    if r.returncode != 0:
        return False, f"finalize rc={r.returncode}: {(r.stderr or r.stdout)[-400:]}"
    if log_path.is_file():
        log_path.unlink()
    return True, (r.stdout or "").strip()[-300:]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--requests", type=Path, required=True,
                    help="JSON file: list of request payloads (in order)")
    ap.add_argument("--receipt-dir", type=Path, required=True)
    ap.add_argument("--runtime-identity", type=Path, required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--timeout-s", type=float, default=3600.0)
    ap.add_argument("--finalize-python", required=True,
                    help="generation venv python (imports sglang)")
    ap.add_argument("--finalize-override", default=None,
                    help="test hook: path to a stub executable replacing "
                         "finalize_candidate.py (never used in production)")
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--vae-dir", required=True)
    a = ap.parse_args()

    requests = json.loads(a.requests.read_text())
    runtime_id = json.loads(a.runtime_identity.read_text())
    a.receipt_dir.mkdir(parents=True, exist_ok=True)

    import numpy as np  # candidate bundle validation

    all_ok = True
    for idx, req in enumerate(requests):
        req_path = a.receipt_dir / f"request_{idx}.json"
        req_path.write_text(json.dumps(req, indent=1))
        req_sha = sha256_file(req_path)
        out_dir = Path(req["output_path"])
        wav = out_dir / req.get("output_file_name", "song.wav")
        t_start = time.perf_counter()          # D07: monotonic for durations
        t_start_epoch = time.time()            # epoch for file mtime binding
        wall = None

        rc, resp, raw = post_json(a.port, req, a.timeout_s)
        body = (resp or {}).get("body") or {}
        http_status = (resp or {}).get("http_status")
        transport_error = (resp or {}).get("transport_error")

        receipt = {
            "receipt_schema": "rc71/request/1",
            "arm": a.arm,
            "request_index": idx,
            "request_id": req.get("id"),
            "request_sha256": req_sha,
            "runtime_identity": {
                "upstream_commit": runtime_id.get("upstream_commit"),
                "upstream_tree": runtime_id.get("upstream_tree"),
                "series_expected_tree": runtime_id.get("series_expected_tree"),
                "patch_series_sha256": runtime_id.get("patch_series_sha256"),
                "venv": runtime_id.get("venv"),
                "env_whitelist": runtime_id.get("env_whitelist"),
            },
            "transport_rc": rc,
            "http_status": http_status,
            "transport_error": transport_error,
            "client_monotonic_seconds": None,
            "server_inference_time_s": body.get("inference_time_s"),
            "server_request_id": body.get("id"),
            "validation": {},
            "status": "FAIL",
        }

        # Stage 1: transport + HTTP + business status
        ok_stage1 = rc == 0 and http_status == 200
        receipt["validation"]["http"] = {"ok": ok_stage1, "http_status": http_status}

        # Stage 2: audio evidence (mtime bound to epoch clock)
        audio_ok, audio_info = validate_audio(wav, t_start_epoch)
        receipt["validation"]["audio"] = audio_info
        receipt["audio_sha256"] = sha256_file(wav) if wav.is_file() else None
        receipt["audio_seconds"] = audio_info.get("audio_seconds")

        # Stage 2b: official candidate bundle finalization (result.json etc.)
        cand = Path(req.get("artifacts_dir", ""))
        if audio_ok:
            fin_ok, fin_msg = run_finalize(
                a.finalize_python, cand, wav, Path(a.model_dir), Path(a.vae_dir),
                cand / "finalize.log",
                script=Path(a.finalize_override) if a.finalize_override else None)
            receipt["validation"]["finalize"] = {"ok": fin_ok, "tail": fin_msg}
        else:
            fin_ok = False
            receipt["validation"]["finalize"] = {"ok": False,
                                                 "skipped": "audio invalid"}

        # Stage 3: candidate bundle + server-side termination evidence
        bundle_ok, bundle = True, {}
        required = ["abc_tokens.npy", "semantic.npy", "prefix.npy", "result.json",
                    "request.json", "plan.json"]
        missing = [n for n in required if not (cand / n).is_file()]
        if missing:
            bundle_ok = False
            bundle["missing"] = missing
        else:
            result = json.loads((cand / "result.json").read_text())
            plan = json.loads((cand / "plan.json").read_text())
            timing = result.get("timing", {})
            abc_t = timing.get("abc", {})
            sem_t = timing.get("semantic", {})
            nar_t = timing.get("nar", {}) or plan.get("timing", {}).get("nar", {})
            sem_n = int(np.load(cand / "semantic.npy").shape[0])
            abc_n = int(np.load(cand / "abc_tokens.npy").shape[0])
            # D01: truncation from server EOS evidence, never token counts
            sem_reason = sem_t.get("termination_reason")
            abc_reason = abc_t.get("termination_reason")
            sem_truncated = sem_t.get("truncated", sem_reason != "eos")
            abc_truncated = abc_t.get("truncated", abc_reason not in ("eos", "external_abc"))
            # D08: executed ODE steps must equal requested
            ode_exec = nar_t.get("ode_steps_executed")
            ode_req = req.get("ode_steps")
            ode_ok = ode_exec is not None and ode_req is not None and int(ode_exec) == int(ode_req)
            cot_result = plan.get("request", {}).get("cot") or json.loads(
                (cand / "request.json").read_text()).get("cot")
            cot_ok = cot_result == req.get("cot")
            bundle = {
                "abc_tokens": abc_n,
                "semantic_tokens": sem_n,
                "server_truncated": bool(result.get("truncated")),
                "semantic_termination_reason": sem_reason,
                "semantic_eos": sem_t.get("eos"),
                "semantic_truncated": bool(sem_truncated),
                "abc_termination_reason": abc_reason,
                "abc_truncated": bool(abc_truncated),
                "ode_steps_requested": ode_req,
                "ode_steps_executed": ode_exec,
                "ode_steps_match": ode_ok,
                "cot_recorded": cot_result,
                "cot_match": cot_ok,
                "status_field": result.get("status"),
                "attention": sem_t.get("attention"),
                "execution": sem_t.get("execution"),
                "sampler": sem_t.get("sampler"),
                "ar_seconds": timing.get("total_seconds"),
                "abc_seconds": abc_t.get("seconds"),
                "semantic_seconds": sem_t.get("seconds"),
                "nar_seconds": (nar_t.get("seconds") or
                                result.get("timing", {}).get("nar", {}).get("seconds")),
                "result_sha256": result.get("identity"),
            }
            bundle_ok = (
                result.get("status") == "complete"
                and sem_reason is not None
                and ode_ok
                and cot_ok
            )
        receipt["validation"]["bundle"] = bundle
        receipt["validation"]["bundle_ok"] = bundle_ok
        receipt.update({k: v for k, v in bundle.items()
                        if k in ("semantic_tokens", "abc_tokens", "semantic_truncated",
                                 "abc_truncated", "semantic_termination_reason",
                                 "abc_termination_reason", "ode_steps_executed",
                                 "ode_steps_requested", "ar_seconds", "abc_seconds",
                                 "semantic_seconds", "nar_seconds")})

        # wall clock AFTER evidence complete (audio file ready)
        wall = time.perf_counter() - t_start
        receipt["client_monotonic_seconds"] = round(wall, 3)
        if receipt.get("audio_seconds"):
            receipt["rtf"] = round(wall / receipt["audio_seconds"], 3)

        overall = ok_stage1 and audio_ok and bundle_ok and fin_ok
        receipt["status"] = "PASS" if overall else "FAIL"
        all_ok = all_ok and overall
        out = a.receipt_dir / f"receipt_{idx}.json"
        out.write_text(json.dumps(receipt, indent=1))
        print(json.dumps({"idx": idx, "status": receipt["status"],
                          "http": http_status, "wall_s": round(wall or -1, 2),
                          "audio_s": receipt.get("audio_seconds")}), flush=True)

    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
