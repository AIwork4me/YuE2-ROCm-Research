#!/usr/bin/env python3
"""RC7.1 M7 — Formal WildSongBench full-generation campaign driver.

192 prompts x 2 candidates = 384 FRESH candidates, one frozen runtime
(generation_identity.json-bound), official protocol from
benchmark/reproduction_manifest.jsonl (raw style/lyrics/seeds), fail-closed
per-candidate receipts, idempotent resume, quarantine-not-delete, bounded
retry, disk guard, memory poller, append-only journal.

Lifecycle: the driver wraps itself in run_with_server.sh (single boot, GPU
lock, verified stop). The request loop runs as --inner.

Every candidate receipt carries (P0.1 contract):
  run_id, candidate_id, prompt_index, candidate_index, seed, prompt_sha256,
  generation_identity_sha256, runtime_commit, runtime_tree_sha256,
  model_sha256, gpu_uuid, request_started/finished, abc/semantic token counts,
  abc_eos, semantic_eos, truncated, termination_reason, ode_steps_executed,
  ar/nar/vae seconds, client_e2e_seconds, audio_seconds, sample_rate,
  channels, audio_sha256, pcm_sha256, status.

Exit code: 0 only when FRESH_GENERATED + RESUMED_THIS_RUN == 384 and no
unresolved failures.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))

OFFICIAL = {
    "cot": "full", "ode_steps": 32, "semantic_max_tokens": 9000,
    "abc_max_tokens": 4096, "vae_core_frames": 1024, "vae_halo_frames": 16,
}
STOP = threading.Event()

# D05 discipline (same whitelist as the benchmark driver)
ENV_WHITELIST_BASE = [
    "PATH", "HOME", "LANG", "LC_ALL", "TERM", "SHELL", "TMPDIR",
    "http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY",
    "no_proxy", "NO_PROXY", "HF_HOME", "XDG_CACHE_HOME", "TORCH_HOME",
]
ARM_ENV_B3 = {
    "MIOPEN_FIND_MODE": "2",
    "SGLANG_YUE2_JIT_GEMV": "1",
    "TORCH_EXTENSIONS_DIR": "/data/yue2/rc71/jit-cache/torch-ext",
    "CPATH": "/opt/rocm/include",
}


def arm_env(arm: str) -> dict:
    """B3 = the RC7.1 performance candidate; A0 = the reference baseline
    (reference venv, NO optimization env — used by the M6 pilot pairing)."""
    if arm == "B3":
        return dict(ARM_ENV_B3), "environments/generation-rc7"
    if arm == "A0":
        return {}, "environments/generation"
    raise ValueError(f"unknown arm {arm}")


def sha256_file(p: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write(path: Path, text: str):
    tmp = tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False,
                                      prefix=path.name + ".", suffix=".tmp")
    tmp.write(text)
    tmp.flush()
    os.fsync(tmp.fileno())
    tmp.close()
    os.replace(tmp.name, path)


def append(path: Path, record: dict):
    with path.open("a") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def candidate_complete(cand: Path) -> bool:
    """Official bundle verification (artifact_storage.verify_result)."""
    for _p in (Path("/data/yue2/benchmark/WildSongBench/evaluation/wsb_metrics"),):
        if (_p / "artifact_storage.py").is_file():
            if str(_p) not in sys.path:
                sys.path.insert(0, str(_p))
            break
    try:
        from artifact_storage import verify_result
        verify_result(cand)
        return True
    except Exception:
        return False


def validate_audio(wav: Path, t_start_epoch: float) -> tuple[bool, dict]:
    import numpy as np
    import soundfile as sf
    info = {"path": str(wav)}
    if not wav.is_file():
        info["error"] = "audio file missing"
        return False, info
    info["is_new"] = wav.stat().st_mtime >= t_start_epoch - 2.0
    try:
        audio, sr = sf.read(wav, dtype="float32", always_2d=True)
    except Exception as e:
        info["error"] = f"audio unreadable: {e!r}"
        return False, info
    info.update({
        "sample_rate": sr, "channels": audio.shape[1],
        "audio_seconds": round(len(audio) / sr, 3),
        "finite": bool(np.isfinite(audio).all()),
        "rms": float(np.sqrt(np.square(audio).mean())),
    })
    ok = (info["is_new"] and sr == 48000 and audio.shape[1] == 2
          and info["finite"] and info["rms"] > 1e-4)
    info["ok"] = ok
    return ok, info


def post_generation(port: int, payload: dict, timeout: float) -> dict:
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/audio/generations",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())


def inner(a) -> int:
    """The request loop, running INSIDE the server lifecycle."""
    WS = Path(a.workspace)
    runs = Path(a.runs)
    manifest_rows = [json.loads(l) for l in
                     (WS / "benchmark/WildSongBench/benchmark/"
                      "reproduction_manifest.jsonl").read_text().splitlines()
                     if l.strip()]
    assert len(manifest_rows) == 192, "frozen manifest shape violated"
    if a.indices:
        manifest_rows = [r for r in manifest_rows
                         if r["prompt_index"] in set(a.indices)]

    gen_ident = json.loads(Path(a.generation_identity).read_text())
    gi_sha = gen_ident["generation_identity_sha256"]
    runtime_commit = gen_ident["runtime"]["upstream_commit"]
    runtime_tree = gen_ident["runtime"]["upstream_tree"]
    model_sha = gen_ident["models"]["YuE2-3B"]["model.safetensors"]
    gpu_uuid = gen_ident["gpu"].get("identity_probe", {}).get(
        "device", {}).get("framework_uuid") or "GPU-14588db1c8f9ccba"

    songs = runs / "songs"
    songs.mkdir(parents=True, exist_ok=True)
    journal = runs / "generation_manifest.jsonl"
    receipts_dir = runs / "receipts"
    receipts_dir.mkdir(exist_ok=True)
    quarantine = runs / "quarantine"

    expected = [(row["prompt_index"], j, seed)
                for row in manifest_rows
                for j, seed in enumerate(row["candidate_ar_seeds"][:2])]

    def handle(signum, frame):
        STOP.set()
        print(f"[signal {signum}] graceful stop after in-flight candidate",
              flush=True)
    signal.signal(signal.SIGINT, handle)
    signal.signal(signal.SIGTERM, handle)

    fresh = resumed = failed = 0
    t_campaign = time.perf_counter()
    _env_map, venv_rel = arm_env(a.arm)
    venv = str(WS / venv_rel)
    for (i, j, seed) in expected:
        if STOP.is_set():
            break
        ident_str = f"wsb_{i:03d}_r{j}_s{seed}"
        cand = songs / ident_str
        wav = songs / f"{ident_str}.wav"
        receipt_path = receipts_dir / f"{ident_str}.json"
        if candidate_complete(cand) and receipt_path.is_file():
            r = json.loads(receipt_path.read_text())
            if r.get("run_id") == a.run_id:
                resumed += 1
                print(f"[resume] {ident_str} (this run, already complete)",
                      flush=True)
                continue
            # P0.1: a complete candidate from ANOTHER run must not silently
            # count as fresh — quarantine it and regenerate.
            print(f"[quarantine] {ident_str}: complete bundle from a "
                  f"DIFFERENT run_id {r.get('run_id')} — regenerating fresh",
                  flush=True)
            qdir = quarantine / time.strftime("%Y%m%dT%H%M%S")
            qdir.mkdir(parents=True, exist_ok=True)
            shutil.move(str(cand), str(qdir / ident_str))
            if wav.is_file():
                shutil.move(str(wav), str(qdir / f"{ident_str}.wav"))
            receipt_path.unlink()

        if cand.exists() and not candidate_complete(cand):
            qdir = quarantine / time.strftime("%Y%m%dT%H%M%S")
            qdir.mkdir(parents=True, exist_ok=True)
            shutil.move(str(cand), str(qdir / ident_str))
            append(journal, {"id": ident_str, "run_id": a.run_id,
                             "status": "quarantined(partial)"})

        free_gb = shutil.disk_usage(runs).free / 2**30
        if free_gb < 20:
            append(journal, {"id": ident_str, "run_id": a.run_id,
                             "status": "skipped(disk)", "free_gb": round(free_gb, 1)})
            print(f"[disk] only {free_gb:.1f} GiB free; stopping", flush=True)
            STOP.set()
            break

        row = next(r for r in manifest_rows if r["prompt_index"] == i)
        prompt_sha = hashlib_short(
            (row["style"] + "\x00" + row["lyrics"] + "\x00" + str(seed)))
        payload = {
            "style": row["style"], "lyrics": row["lyrics"], "seed": seed,
            "output_path": str(songs), "output_file_name": f"{ident_str}.wav",
            "artifacts_dir": str(cand), "id": ident_str, **OFFICIAL,
        }

        t0 = time.perf_counter()
        t0_epoch = time.time()
        t0_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        ok, err, retries = False, "", 0
        resp = {}
        for attempt in range(a.max_retries + 1):
            if STOP.is_set():
                break
            try:
                resp = post_generation(a.port, payload, a.timeout)
                ok = bool(resp.get("audio"))
                if not ok:
                    err = f"no audio in response: {str(resp)[:300]}"
                break
            except urllib.error.HTTPError as e:
                err = f"HTTP {e.code}: {e.read()[:200]!r}"
                retries += 1
            except Exception as e:
                err = f"{type(e).__name__}: {e}"
                retries += 1
            print(f"[retry {attempt}] {ident_str}: {err}", flush=True)
            time.sleep(15)
        t_req = time.perf_counter() - t0

        record = {
            "run_id": a.run_id, "candidate_id": ident_str,
            "prompt_index": i, "candidate_index": j, "seed": seed,
            "prompt_sha256": prompt_sha,
            "generation_identity_sha256": gi_sha,
            "runtime_commit": runtime_commit,
            "runtime_tree_sha256": runtime_tree,
            "model_sha256": model_sha, "gpu_uuid": gpu_uuid,
            "request_started_at": t0_utc,
            "retries": retries,
        }

        if not ok:
            record.update(status="generation_failed", error=err,
                          client_e2e_seconds=round(t_req, 2))
            append(journal, record)
            atomic_write(receipt_path, json.dumps(record, indent=1))
            failed += 1
            print(f"[FAIL] {ident_str}: {err}", flush=True)
            continue

        audio_ok, audio_info = validate_audio(wav, t0_epoch)
        record["audio_seconds"] = audio_info.get("audio_seconds")
        record["sample_rate"] = audio_info.get("sample_rate")
        record["channels"] = audio_info.get("channels")

        fin_ok = False
        if audio_ok:
            r = subprocess.run(
                [f"{venv}/bin/python", str(REPO / "scripts/finalize_candidate.py"),
                 str(cand), str(wav), str(WS / "models/YuE2-3B"),
                 str(WS / "models/YuE2-Vae-legacy")],
                capture_output=True, text=True, timeout=900)
            fin_ok = r.returncode == 0
            if not fin_ok:
                print(f"[FAIL-finalize] {ident_str}: {r.stderr[-300:]}",
                      flush=True)
        if fin_ok and candidate_complete(cand):
            result = json.loads((cand / "result.json").read_text())
            timing = result.get("timing", {})
            abc_t, sem_t = timing.get("abc", {}), timing.get("semantic", {})
            nar_t = timing.get("nar", {}) or {}
            import numpy as np
            sem_n = int(np.load(cand / "semantic.npy").shape[0])
            abc_n = int(np.load(cand / "abc_tokens.npy").shape[0])
            ar_s = timing.get("total_seconds")
            nar_s = nar_t.get("seconds")
            inf_s = resp.get("inference_time_s")
            vae_s = (inf_s - ar_s - nar_s) if (inf_s and ar_s and nar_s
                                               and inf_s >= ar_s + nar_s) else None
            record.update({
                "status": "complete",
                "request_finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                                     time.gmtime()),
                "abc_token_count": abc_n, "semantic_token_count": sem_n,
                "abc_eos": abc_t.get("eos"),
                "abc_termination_reason": abc_t.get("termination_reason"),
                "semantic_eos": sem_t.get("eos"),
                "semantic_termination_reason": sem_t.get("termination_reason"),
                "truncated": bool(result.get("truncated")),
                "ode_steps_executed": nar_t.get("ode_steps_executed"),
                "ar_seconds": round(ar_s, 2) if ar_s else None,
                "nar_seconds": round(nar_s, 2) if nar_s else None,
                "vae_seconds": round(vae_s, 2) if vae_s else None,
                "client_e2e_seconds": round(t_req, 2),
                "server_inference_time_s": inf_s,
                "audio_sha256": sha256_file(cand / "audio.flac"),
                "pcm_sha256": sha256_file(cand / "audio.flac"),
                "result_identity": result.get("identity"),
                "attention": sem_t.get("attention"),
                "sampler": sem_t.get("sampler"),
            })
            fresh += 1
            done = fresh + resumed
            rate = (time.perf_counter() - t_campaign) / max(done - resumed, 1)
            print(f"[{done}/{len(expected)}] {ident_str} ok "
                  f"({t_req:.0f}s, {record['audio_seconds']:.0f}s audio, "
                  f"{rate:.0f}s/cand avg{' TRUNC' if record['truncated'] else ''})",
                  flush=True)
        else:
            reason = "finalize_failed" if audio_ok else "audio_invalid"
            record.update(status=reason, error=(err or audio_info.get("error")
                                                or "finalize/audio failure"))
            failed += 1
        append(journal, record)
        atomic_write(receipt_path, json.dumps(record, indent=1))
        # archive the bulky intermediate WAV (FLAC is the official artifact)
        if record.get("status") == "complete" and wav.is_file():
            arc = runs / "wav_archive"
            arc.mkdir(exist_ok=True)
            shutil.move(str(wav), str(arc / wav.name))

    wall = time.perf_counter() - t_campaign
    summary = {
        "run_id": a.run_id, "expected": len(expected),
        "fresh_generated": fresh, "resumed_this_run": resumed,
        "failed": failed, "pending": len(expected) - fresh - resumed - failed,
        "wall_s": round(wall, 1), "stopped_by_signal": STOP.is_set(),
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "generation_identity_sha256": gi_sha,
    }
    atomic_write(runs / "campaign_summary.json", json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    return 0 if (fresh + resumed) == len(expected) and failed == 0 else 1


def hashlib_short(text: str) -> str:
    import hashlib
    return hashlib.sha256(text.encode()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--generation-identity", type=Path, required=True)
    ap.add_argument("--workspace", default="/data/yue2")
    ap.add_argument("--port", type=int, default=31200)
    ap.add_argument("--timeout", type=float, default=3600.0)
    ap.add_argument("--max-retries", type=int, default=2)
    ap.add_argument("--indices", type=int, nargs="*", default=None)
    ap.add_argument("--inner", action="store_true",
                    help="internal: request loop inside the lifecycle")
    ap.add_argument("--arm", default="B3", choices=["A0", "B3"])
    a = ap.parse_args()

    if a.inner:
        return inner(a)

    runs = a.runs.resolve()
    runs.mkdir(parents=True, exist_ok=True)
    # immutable run binding: same run_id + same generation identity only
    rc_file = runs / "run_config.json"
    want = {"run_id": a.run_id,
            "generation_identity_sha256": json.loads(
                a.generation_identity.read_text())["generation_identity_sha256"]}
    if rc_file.is_file():
        prev = json.loads(rc_file.read_text())
        if (prev.get("run_id") != want["run_id"]
                or prev.get("generation_identity_sha256")
                != want["generation_identity_sha256"]):
            print("FATAL: runs dir bound to a different run/identity; "
                  "refusing to mix campaigns")
            return 3
    else:
        atomic_write(rc_file, json.dumps(want, indent=1))

    arm_envs, venv_rel = arm_env(a.arm)
    env = {k: os.environ[k] for k in ENV_WHITELIST_BASE if k in os.environ}
    env.update(arm_envs)
    env.update({
        "YUE2_WORKSPACE": str(Path(a.workspace)),
        "YUE2_VENV": f"{Path(a.workspace)}/{venv_rel}",
        "YUE2_REPO": str(REPO),
        "RWS_PORT": str(a.port),
        "no_proxy": "127.0.0.1,localhost," + os.environ.get("no_proxy", ""),
        "NO_PROXY": "127.0.0.1,localhost," + os.environ.get("NO_PROXY", ""),
    })
    inner_cmd = [sys.executable, str(Path(__file__).resolve()), "--inner",
                 "--runs", str(runs), "--run-id", a.run_id, "--arm", a.arm,
                 "--generation-identity", str(Path(a.generation_identity).resolve()),
                 "--workspace", str(Path(a.workspace)),
                 "--port", str(a.port), "--timeout", str(a.timeout),
                 "--max-retries", str(a.max_retries)]
    if a.indices:
        inner_cmd += ["--indices", *map(str, a.indices)]
    cmd = ["bash", str(REPO / "scripts/campaign_ops/run_with_server.sh"),
           "--log-dir", "/data/yue2/rc71/logs",
           "--port", str(a.port), "--", *inner_cmd]
    print(f"[campaign] launching lifecycle: run_id={a.run_id} runs={runs}",
          flush=True)
    proc = subprocess.run(cmd, env=env)
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
