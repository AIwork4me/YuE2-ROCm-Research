#!/usr/bin/env python3
"""RC7.4-Y: fresh matched WildSongBench pilot generation for S0 / S3.

Launches one SGLang server with an explicit frozen profile, generates the
pre-registered pilot candidates from the frozen WSB manifest (official style,
lyrics and candidate seeds), finalizes official evaluator artifact bundles
through the atomic slot-lease lifecycle, and records a receipt per candidate.

S0 = B3 reference (rows4, unfused projections)
S3 = B4-Safe    (rows1 GEMV + fused gate/up + fused QKV), graph disabled

No protocol parameter differs between arms. Outputs land in one immutable run
directory; existing complete slots are resumed, partial slots are quarantined.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from rc807r_atomic_quarantine import slot_lease  # noqa: E402

WS = Path(os.environ.get("YUE2_WORKSPACE", "/data/yue2"))
MODEL = WS / "models/YuE2-3B"
VAE = WS / "models/YuE2-Vae-legacy"
VENV = WS / "environments/yue2-gfx1100"
MANIFEST = WS / "benchmark/WildSongBench/benchmark/reproduction_manifest.jsonl"
OFFICIAL = {
    "cot": "full", "abc": None, "ode_steps": 32,
    "semantic_max_tokens": 9000, "abc_max_tokens": 4096,
    "vae_core_frames": 1024, "vae_halo_frames": 16,
}
PROFILES = {"S0": ("0", "0"), "S3": ("1", "1")}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def server_env(arm: str, port: int) -> dict:
    rows1, fused = PROFILES[arm]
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
        "SGLANG_YUE2_CAPTURE_LOGITS": "0",
        "SGLANG_YUE2_VAE_DIR": str(VAE),
        "MIOPEN_FIND_MODE": "2",
        "CPATH": "/opt/rocm/include",
        "TORCH_EXTENSIONS_DIR": "/data/yue2/jit-cache",
        "ROCR_VISIBLE_DEVICES": "0",
        "FLASHINFER_DISABLE_VERSION_CHECK": "1",
        "VIRTUAL_ENV": str(VENV),
    })
    env["PATH"] = f"{VENV}/bin:" + env.get("PATH", "")
    return env


class VramPoller:
    def __init__(self, interval=2.0):
        self.interval = interval
        self.peak = 0
        self.samples = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _read(self):
        best = 0
        for card in Path("/sys/class/drm").glob("card*"):
            try:
                best = max(best, int((card / "device/mem_info_vis_vram_used").read_text()))
            except (OSError, ValueError):
                continue
        if not best:
            try:
                out = subprocess.run(["rocm-smi", "--showmeminfo", "vram", "--csv"],
                                     capture_output=True, text=True, timeout=10).stdout
                for line in out.splitlines():
                    if line.startswith("card"):
                        parts = line.split(",")
                        try:
                            best = max(best, int(parts[-1]))
                        except ValueError:
                            pass
            except Exception:
                pass
        return best

    def _run(self):
        while not self._stop.is_set():
            self.peak = max(self.peak, self._read())
            self.samples += 1
            self._stop.wait(self.interval)

    def start(self):
        self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=5)
        return self.peak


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


def append_jsonl(path: Path, record: dict):
    line = json.dumps(record, ensure_ascii=False) + "\n"
    with path.open("a") as f:
        f.write(line)
        f.flush()
        os.fsync(f.fileno())


def verify_candidate(directory: Path):
    sys.path.insert(0, str(WS / "upstream/sglang/python"))
    from sglang.srt.models.yue2.storage import verify_result
    return verify_result(directory)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=sorted(PROFILES))
    ap.add_argument("--indices", type=int, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--port", type=int, default=31000)
    ap.add_argument("--health-timeout", type=int, default=900)
    ap.add_argument("--request-timeout", type=int, default=1800)
    ap.add_argument("--run-id", default=None)
    args = ap.parse_args()

    args.out = args.out.resolve()
    songs = args.out / "songs"
    wavs = args.out / "wav"
    songs.mkdir(parents=True, exist_ok=True)
    wavs.mkdir(parents=True, exist_ok=True)
    manifest_path = args.out / "generation_manifest.jsonl"
    run_id = args.run_id or time.strftime("rc74y_%Y%m%dT%H%M%SZ", time.gmtime())

    rows = {r["prompt_index"]: r for r in map(json.loads, MANIFEST.read_text().splitlines())}
    missing = [i for i in args.indices if i not in rows]
    if missing:
        raise SystemExit(f"prompt indices missing from frozen manifest: {missing}")

    sglang_dir = WS / "upstream/sglang-safe"
    runtime_commit = subprocess.run(["git", "-C", str(sglang_dir), "rev-parse", "HEAD"],
                                    capture_output=True, text=True, check=True).stdout.strip()
    run_identity = {
        "schema": "rc74y-pilot-run/1",
        "run_id": run_id,
        "arm": args.arm,
        "profile": {k: server_env(args.arm, args.port)[k] for k in (
            "SGLANG_YUE2_JIT_GEMV", "SGLANG_YUE2_JIT_GEMV_ROWS1", "SGLANG_YUE2_FUSED_GEMV",
            "SGLANG_YUE2_STEP_GRAPH", "SGLANG_YUE2_FAST_SAMPLER", "SGLANG_YUE2_FAST_NAR",
            "SGLANG_YUE2_FA3", "SGLANG_YUE2_SESSION", "SGLANG_YUE2_GRAPH_POOL")},
        "runtime_commit": runtime_commit,
        "model_sha256": sha256_file(MODEL / "model.safetensors"),
        "vae_sha256": sha256_file(VAE / "model.safetensors"),
        "torch": "2.12.0+rocm7.14.1",
        "hip": "7.14.60850",
        "device": "AMD Radeon Pro W7900D",
        "gcn": "gfx1100",
        "gpu_unique_id": "0xb06d0be3ca5604d6",
        "dataset_revision": "e361b85a8d7365d3079fa9647641a87ce3c8c5b5",
        "protocol": OFFICIAL,
        "indices": sorted(args.indices),
    }
    run_config_path = args.out / "run_config.json"
    if run_config_path.is_file():
        prev = json.loads(run_config_path.read_text())
        if prev != run_identity:
            raise SystemExit("FATAL: run_config.json identity mismatch; refusing to mix runs")
    else:
        run_config_path.write_text(json.dumps(run_identity, indent=2) + "\n")

    log_path = args.out / "server.log"
    log = log_path.open("ab")
    cmd = [f"{VENV}/bin/sglang", "serve", "--model-path", str(MODEL),
           "--host", "127.0.0.1", "--port", str(args.port), "--num-gpus", "1",
           "--ulysses-degree", "1", "--ring-degree", "1", "--warmup-mode", "off"]
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                            env=server_env(args.arm, args.port), start_new_session=True)
    poller = VramPoller().start()
    total = sum(min(2, len(rows[i]["candidate_ar_seeds"])) for i in args.indices)
    done = 0
    try:
        boot = wait_health(args.port, proc, args.health_timeout)
        print(f"[boot] {args.arm} ready in {boot:.1f}s pid={proc.pid}", flush=True)
        time.sleep(3)
        for i in sorted(args.indices):
            row = rows[i]
            for j, seed in enumerate(row["candidate_ar_seeds"][:2]):
                ident = f"wsb_{i:03d}_r{j}_s{seed}"
                final = songs / ident
                record = {
                    "schema": "rc74y-pilot-generation/1",
                    "id": ident, "run_id": run_id, "arm": args.arm,
                    "prompt_index": i, "candidate_index": j, "seed": seed,
                    "dataset_revision": "e361b85a8d7365d3079fa9647641a87ce3c8c5b5",
                    "style_sha256": hashlib.sha256(row["style"].encode()).hexdigest(),
                    "lyrics_sha256": hashlib.sha256(row["lyrics"].encode()).hexdigest(),
                }
                if final.is_dir():
                    try:
                        verify_candidate(final)
                        record.update(status="complete(resumed)")
                        append_jsonl(manifest_path, record)
                        done += 1
                        print(f"[skip] {ident} verified complete", flush=True)
                        continue
                    except Exception as exc:
                        record["resume_verify_error"] = f"{type(exc).__name__}: {exc}"
                with slot_lease(songs, ident) as lease:
                    q = lease.quarantine_existing(final)
                    if q:
                        record["quarantined_final"] = str(q)
                    partial = songs / (ident + ".partial")
                    q2 = lease.quarantine_existing(partial)
                    if q2:
                        record["quarantined_partial"] = str(q2)
                    partial.mkdir(parents=False, exist_ok=False)
                    wav_path = wavs / f"{ident}.wav"
                    if wav_path.exists():
                        wav_path.rename(wavs / f"{ident}.wav.quarantine-{int(time.time())}")
                    payload = {
                        "style": row["style"], "lyrics": row["lyrics"], "seed": seed,
                        "output_path": str(wavs), "output_file_name": wav_path.name,
                        "artifacts_dir": str(partial),
                        "ode_steps": OFFICIAL["ode_steps"],
                        "abc_max_tokens": OFFICIAL["abc_max_tokens"],
                        "semantic_max_tokens": OFFICIAL["semantic_max_tokens"],
                        "vae_core_frames": OFFICIAL["vae_core_frames"],
                        "vae_halo_frames": OFFICIAL["vae_halo_frames"],
                        "cot": OFFICIAL["cot"], "abc": OFFICIAL["abc"],
                    }
                    body = json.dumps(payload).encode()
                    req = urllib.request.Request(
                        f"http://127.0.0.1:{args.port}/v1/audio/generations",
                        data=body, headers={"Content-Type": "application/json"},
                        method="POST")
                    record["request"] = {k: v for k, v in payload.items()
                                         if k not in ("style", "lyrics")}
                    t0 = time.monotonic()
                    with urllib.request.urlopen(req, timeout=args.request_timeout) as resp:
                        response = json.loads(resp.read())
                    client_s = time.monotonic() - t0
                    record["client_e2e_s"] = round(client_s, 3)
                    record["server_response"] = response
                    if not wav_path.is_file():
                        raise RuntimeError(f"server did not write {wav_path}")
                    fin = subprocess.run(
                        [f"{VENV}/bin/python", str(REPO / "scripts/finalize_candidate.py"),
                         str(partial), str(wav_path), str(MODEL), str(VAE)],
                        capture_output=True, text=True,
                        env=dict(os.environ, YUE2_WORKSPACE=str(WS)))
                    if fin.returncode != 0:
                        record.update(status="finalize_failed",
                                      finalize_stderr=fin.stderr[-2000:])
                        append_jsonl(manifest_path, record)
                        raise RuntimeError(f"finalize failed: {fin.stderr[-500:]}")
                    receipt = verify_candidate(partial)
                    request_saved = json.loads((partial / "request.json").read_text())
                    if (request_saved["style"] != row["style"]
                            or request_saved["lyrics"] != row["lyrics"]
                            or request_saved["seed"] != seed
                            or request_saved["cot"] != "full"
                            or request_saved.get("abc") is not None):
                        raise RuntimeError("generated request differs from frozen WSB input")
                    plan = json.loads((partial / "plan.json").read_text())
                    abc_tokens = int(len(__import__("numpy").load(partial / "abc_tokens.npy")))
                    semantic_tokens = int(len(__import__("numpy").load(partial / "semantic.npy")))
                    flac = partial / "audio.flac"
                    record.update(
                        status="complete",
                        identity=receipt["identity"],
                        audio_seconds=receipt["audio_seconds"],
                        truncated=receipt["truncated"],
                        abc_tokens=abc_tokens,
                        semantic_tokens=semantic_tokens,
                        natural_abc_eos=abc_tokens < OFFICIAL["abc_max_tokens"],
                        natural_semantic_eos=semantic_tokens < OFFICIAL["semantic_max_tokens"],
                        flac_sha256=sha256_file(flac),
                        wav_sha256=sha256_file(wav_path),
                        config_sha256=sha256_file(partial / "config.json"),
                        result_sha256=sha256_file(partial / "result.json"),
                        peak_vram_mb=round(poller.peak / 2**20, 1),
                        plan_timing=plan.get("timing"),
                    )
                    lease.promote()
                append_jsonl(manifest_path, record)
                done += 1
                print(f"[{done}/{total}] {ident} ok {record['client_e2e_s']}s "
                      f"audio={record['audio_seconds']:.1f}s "
                      f"abc={abc_tokens}/{OFFICIAL['abc_max_tokens']} "
                      f"sem={semantic_tokens}/{OFFICIAL['semantic_max_tokens']} "
                      f"eos={record['natural_abc_eos'] and record['natural_semantic_eos']}",
                      flush=True)
    finally:
        peak = poller.stop()
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=120)
        except Exception:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except Exception:
                pass
        log.close()
        summary = {
            "run_id": run_id, "arm": args.arm, "complete": done, "expected": total,
            "peak_vram_mb": round(peak / 2**20, 1),
            "server_log": str(log_path),
        }
        (args.out / f"summary_{args.arm}.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps(summary), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
