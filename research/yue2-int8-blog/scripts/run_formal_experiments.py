#!/usr/bin/env python3
"""Run pre-registered YuE2 BF16/INT8 formal requests sequentially via HTTP.

Warmups, diagnostics and failed attempts are written to separate logs and never
count toward the 62 formal requests.  Raw audio, artifacts and server-log slices
are kept in the persistent NFS directory; small public numeric records are later
derived from them.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import requests
import soundfile as sf

import glob
_VRAM_CANDIDATES = sorted(glob.glob("/sys/class/drm/card*/device/mem_info_vram_used"))
VRAM_SYSFS = Path(_VRAM_CANDIDATES[0]) if _VRAM_CANDIDATES else None


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_prompt(path: Path) -> dict:
    """Prompt files use 'STYLE: ...' and 'LYRICS:' sections, keeping JSON clean."""
    raw = path.read_text(encoding="utf-8")
    lines = raw.splitlines()
    if not lines or not lines[0].startswith("STYLE:"):
        raise ValueError(f"bad prompt format: {path}")
    style = lines[0][len("STYLE:"):].strip()
    try:
        idx = next(i for i, line in enumerate(lines) if line.strip() == "LYRICS:")
    except StopIteration as exc:
        raise ValueError(f"missing LYRICS section: {path}") from exc
    lyric = "\n".join(lines[idx + 1:]).strip()
    return {"style": style, "lyric": lyric}


class VramSampler:
    def __init__(self) -> None:
        self.peak = 0
        self.samples = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self.available = bool(VRAM_SYSFS and VRAM_SYSFS.exists())

    def _read(self) -> int:
        try:
            return int(VRAM_SYSFS.read_text().strip())
        except Exception:
            return 0

    def _run(self) -> None:
        while not self._stop.is_set():
            self.peak = max(self.peak, self._read())
            self.samples += 1
            self._stop.wait(0.05)

    def start(self) -> None:
        self.peak = self._read()
        self.samples = 0
        self._thread.start()

    def stop(self) -> int:
        self._stop.set()
        self._thread.join(timeout=1.0)
        self.peak = max(self.peak, self._read())
        return self.peak


def audio_record(path: Path) -> dict:
    info = sf.info(str(path))
    data, sr = sf.read(str(path), always_2d=True, dtype="float64")
    mono = data.mean(axis=1)
    duration = len(data) / float(sr)
    rms = float(np.sqrt(np.mean(mono * mono)))
    peak = float(np.max(np.abs(data)))
    return {
        "sha256": sha256_file(path),
        "bytes": path.stat().st_size,
        "sample_rate": int(sr),
        "channels": int(data.shape[1]),
        "frames": int(data.shape[0]),
        "duration_s": round(duration, 6),
        "info_duration_s": round(float(info.duration), 6),
        "rms": round(rms, 8),
        "peak": round(peak, 8),
        "clip_fraction": round(float(np.mean(np.abs(data) >= 0.999)), 10),
        "silence_fraction": round(float(np.mean(np.abs(mono) < 1e-4)), 8),
    }


def log_slice(path: Path, start: int) -> dict:
    try:
        with path.open("rb") as f:
            f.seek(start)
            data = f.read()
        return {"offset": start, "bytes": len(data), "tail_text_lines": len(data.splitlines())}
    except Exception:
        return {"offset": start, "bytes": 0, "tail_text_lines": 0}


def build_payload(spec: dict, prompt: dict, output_path: Path, file_name: str) -> dict:
    return {
        "style": prompt["style"],
        "lyrics": prompt["lyric"],
        "cot": spec.get("cot", "full"),
        "seed": int(spec["seed"]),
        "ode_steps": int(spec["ode_steps"]),
        "semantic_max_tokens": int(spec["semantic_max_tokens"]),
        "abc_max_tokens": int(spec["abc_max_tokens"]),
        "vae_core_frames": int(spec["vae_core_frames"]),
        "vae_halo_frames": int(spec["vae_halo_frames"]),
        "output_path": str(output_path),
        "output_file_name": file_name,
        "artifacts_dir": str(spec.get("artifacts_dir", "")),
    }


def append_jsonl(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(obj, ensure_ascii=False, sort_keys=True) + "\n"
    with path.open("a", encoding="utf-8") as f:
        f.write(line)
        f.flush()
        os.fsync(f.fileno())


def run_one(payload: dict, url: str, timeout: float, vram: VramSampler,
            log_path: Path, raw_dir: Path, request_id: str, attempt: int) -> dict:
    start_log = log_path.stat().st_size if log_path.exists() else 0
    vram.start()
    t0 = time.perf_counter()
    error = None
    response = None
    status = None
    try:
        r = requests.post(url, json=payload, timeout=timeout)
        status = r.status_code
        try:
            response = r.json()
        except Exception:
            response = {"raw_body_sha256": hashlib.sha256(r.content).hexdigest(),
                        "raw_body_bytes": len(r.content)}
        if status != 200:
            error = f"http_{status}"
    except Exception as exc:  # timeout / connection failure
        error = f"{type(exc).__name__}: {exc}"
    client_wall = time.perf_counter() - t0
    peak_vram = vram.stop()
    end_log = log_path.stat().st_size if log_path.exists() else start_log
    slice_info = log_slice(log_path, start_log)
    out = {
        "request_id": request_id,
        "attempt": attempt,
        "started_utc": utcnow(),
        "http_status": status,
        "error": error,
        "client_wall_s": round(client_wall, 6),
        "peak_vram_sysfs_bytes": int(peak_vram),
        "vram_samples": int(vram.samples),
        "server_log_offset": start_log,
        "server_log_end_offset": end_log,
        "server_log_slice": slice_info,
        "response": response,
    }
    wav = Path(payload["output_path"]) / payload["output_file_name"]
    if status == 200 and wav.is_file():
        try:
            out["audio"] = audio_record(wav)
            out["audio_filename"] = wav.name
        except Exception as exc:
            out["error"] = f"audio_decode: {type(exc).__name__}: {exc}"
    elif status == 200:
        out["error"] = "missing_output_wav"
    if error or out.get("error"):
        out["status"] = "failed"
    else:
        out["status"] = "success"
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", required=True)
    ap.add_argument("--variant", choices=["bf16", "int8"], required=True)
    ap.add_argument("--base-url", default="http://127.0.0.1:30065")
    ap.add_argument("--raw-dir", required=True)
    ap.add_argument("--server-log", required=True)
    ap.add_argument("--mode", choices=["warmup", "formal"], default="formal")
    ap.add_argument("--timeout", type=float, default=1800.0)
    ap.add_argument("--max-retries", type=int, default=3)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--only", default="", help="comma-separated spec ids for debugging (not formal)")
    args = ap.parse_args()

    protocol = json.loads(Path(args.protocol).read_text(encoding="utf-8"))
    proto_dir = Path(args.protocol).resolve().parent
    prompt_cache = {}
    raw_dir = Path(args.raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    wav_dir = raw_dir / "wavs" / args.variant
    artifact_dir = raw_dir / "artifacts" / args.variant
    log_slice_dir = raw_dir / "log_slices" / args.variant
    for d in (wav_dir, artifact_dir, log_slice_dir):
        d.mkdir(parents=True, exist_ok=True)
    server_log = Path(args.server_log)
    url = args.base_url.rstrip("/") + "/v1/audio/generations"
    health = requests.get(args.base_url.rstrip("/") + "/health", timeout=10)
    if health.status_code != 200 or health.json().get("status") != "ok":
        raise SystemExit(f"server not healthy: {health.status_code} {health.text[:200]}")

    package_root = proto_dir.parent

    def get_prompt(prompt_id: str) -> dict:
        if prompt_id not in prompt_cache:
            meta = protocol["prompt_files"][prompt_id]
            prompt_cache[prompt_id] = parse_prompt(package_root / meta["file"])
        return prompt_cache[prompt_id]

    if args.mode == "warmup":
        # One warmup per distinct prompt/budget; ODE32 covers the slowest path.
        seen = {}
        for spec in protocol["specs"]:
            key = (spec["prompt_id"], spec["semantic_max_tokens"], spec["abc_max_tokens"])
            if key not in seen:
                seen[key] = {**spec, "spec_id": f"WARMUP_{len(seen)+1:02d}",
                             "seed": 999001 + len(seen), "ode_steps": 32}
        specs = list(seen.values()) + [{**protocol["specs"][0], "spec_id": "WARMUP_ODE2",
                                        "seed": 999101, "ode_steps": 2}]
        out_path = raw_dir / f"warmups_{args.variant}.jsonl"
        for spec in specs:
            prompt = get_prompt(spec["prompt_id"])
            rid = f"{args.variant}_{spec['spec_id']}"
            payload = build_payload(spec, prompt, wav_dir, f"{rid}.wav")
            payload["artifacts_dir"] = str(artifact_dir / rid)
            rec = run_one(payload, url, args.timeout, VramSampler(), server_log,
                          raw_dir, rid, 1)
            rec.update({"mode": "warmup", "variant": args.variant, "spec_id": spec["spec_id"]})
            append_jsonl(out_path, rec)
            print(f"[warmup {rid}] status={rec['status']} wall={rec['client_wall_s']}s "
                  f"server={rec.get('response',{}).get('inference_time_s')} "
                  f"audio={rec.get('audio',{}).get('duration_s')}s", flush=True)
            if rec["status"] != "success":
                print(json.dumps(rec, ensure_ascii=False)[:1000], file=sys.stderr)
        return 0

    requests_list = [r for r in protocol["formal_requests"] if r["variant"] == args.variant]
    formal_out = raw_dir / f"formal_records_{args.variant}.jsonl"
    attempts_out = raw_dir / f"formal_attempts_{args.variant}.jsonl"
    done = set()
    if args.resume and formal_out.exists():
        for line in formal_out.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                if rec.get("status") == "success" and rec.get("formal_record"):
                    done.add(rec["request_id"])
    if args.only:
        allowed = set(args.only.split(","))
        requests_list = [r for r in requests_list if r["spec_id"] in allowed]

    for spec in requests_list:
        rid = spec["formal_request_id"]
        if rid in done:
            print(f"[skip done] {rid}", flush=True)
            continue
        prompt = get_prompt(spec["prompt_id"])
        payload = build_payload(spec, prompt, wav_dir, f"{rid}.wav")
        payload["artifacts_dir"] = str(artifact_dir / rid)
        attempts = []
        ok = None
        for attempt in range(1, args.max_retries + 1):
            rec = run_one(payload, url, args.timeout, VramSampler(), server_log,
                          raw_dir, rid, attempt)
            rec.update({"mode": "formal", "variant": args.variant, "spec_id": spec["spec_id"],
                        "spec": spec, "payload_params": {k: v for k, v in payload.items()
                                                         if k not in ("style", "lyrics")}})
            attempts.append(rec)
            append_jsonl(attempts_out, rec)
            if rec["status"] == "success":
                ok = rec
                break
            print(f"[formal {rid}] attempt {attempt} failed: {rec.get('error')}", flush=True)
            time.sleep(5)
        if ok is None:
            print(f"[formal {rid}] FAILED all attempts", file=sys.stderr)
            return 2
        ok["formal_record"] = True
        ok["attempts_used"] = len(attempts)
        append_jsonl(formal_out, ok)
        resp = ok["response"]
        print(f"[formal {rid} #{spec['formal_index']}] wall={ok['client_wall_s']}s "
              f"server={resp.get('inference_time_s')}s "
              f"ar={resp.get('yue2_timing',{}).get('total_seconds')} "
              f"nar={resp.get('yue2_stage_seconds',{}).get('yue2_nar_seconds')} "
              f"vae={resp.get('yue2_stage_seconds',{}).get('yue2_vae_seconds')} "
              f"audio={ok.get('audio',{}).get('duration_s')}s "
              f"vram_peak={ok['peak_vram_sysfs_bytes']/1e9:.2f}GB", flush=True)
        # persist a small per-request server log slice for diagnosis
        try:
            with server_log.open("rb") as f:
                f.seek(ok["server_log_offset"])
                chunk = f.read(max(0, ok["server_log_end_offset"] - ok["server_log_offset"]))
            (log_slice_dir / f"{rid}.log").write_bytes(chunk)
        except Exception:
            pass
    count = sum(1 for line in formal_out.read_text(encoding="utf-8").splitlines() if line.strip()) if formal_out.exists() else 0
    print(f"formal success records for {args.variant}: {count}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
