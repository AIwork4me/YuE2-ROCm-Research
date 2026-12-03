#!/usr/bin/env python3
"""RC7.3-B B09 — campaign driver with ACTIVE client-side cancellation.

Versioned successor of scripts/rc71_campaign_driver.py for the B09 lifecycle
drill. Differences (everything else imported unchanged):

  1. ``--manifest`` allows a drill manifest with newly authored synthetic
     lyrics (the historical driver is hard-bound to the frozen WSB manifest
     and stays untouched for reproducibility).
  2. On SIGINT/SIGTERM while a generation request is IN FLIGHT, the driver
     does not drain: it force-closes the HTTP socket, records the slot as
     ``interrupted(active-cancel)`` in the journal (NO receipt — the slot
     stays resumable), and exits within seconds. This closes the RC7.2 gap
     where the inner driver ignored the drain deadline until the lifecycle
     SIGKILLed it (exit -9 after 600 s).
  3. Disclosed boundary: the abort is CLIENT-side. The custom YuE2 endpoint
     (experimental/yue2/http_api.py) drives generation through the
     multimodal scheduler client and is not covered by the srt
     ``/abort_request`` API, so the server-side pipeline may run to
     completion after the client abort; any late server-side output is
     quarantined on resume by the existing partial-candidate logic.

Usage (outer, inside the standard lifecycle wrapper):
  python3 scripts/rc73_campaign_driver_active_cancel.py \
      --runs DIR --run-id ID --generation-identity identity.json \
      --manifest drill_manifest.jsonl [--indices ...] [--arm B3]
"""
from __future__ import annotations

import argparse
import http.client
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
import rc71_campaign_driver as D  # noqa: E402  (historical driver, untouched)

STOP = D.STOP


class ActiveCancellation(Exception):
    pass


def post_generation_cancelable(port: int, payload: dict, timeout: float,
                               stop: threading.Event) -> dict:
    """Interruptible POST /v1/audio/generations.

    Runs the request in a worker thread; the caller polls STOP and, when set,
    force-closes the socket, aborting the client connection. Raises
    ActiveCancellation in that case.
    """
    shared: dict = {}
    done = threading.Event()

    def worker():
        body = json.dumps(payload).encode()
        try:
            conn = http.client.HTTPConnection("127.0.0.1", int(port),
                                              timeout=timeout)
            shared["conn"] = conn
            conn.request("POST", "/v1/audio/generations", body=body,
                         headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            data = resp.read()
            shared["status"] = resp.status
            shared["body"] = data
        except Exception as exc:  # noqa: BLE001
            shared["error"] = f"{type(exc).__name__}: {exc}"
        finally:
            done.set()

    t = threading.Thread(target=worker, daemon=True)
    t0 = time.monotonic()
    t.start()
    while True:
        if done.wait(timeout=1.0):
            break
        if stop.is_set():
            conn = shared.get("conn")
            if conn is not None:
                try:
                    if conn.sock is not None:
                        conn.sock.shutdown(socket.SHUT_RDWR)
                    conn.close()
                except Exception:  # noqa: BLE001
                    pass
            done.wait(timeout=10.0)
            raise ActiveCancellation(
                f"client-side abort after {time.monotonic()-t0:.1f}s")
        if time.monotonic() - t0 > timeout:
            raise RuntimeError(f"generation timeout after {timeout}s")
    if "error" in shared:
        raise RuntimeError(shared["error"])
    if shared.get("status") != 200:
        raise RuntimeError(f"HTTP {shared.get('status')}")
    return json.loads(shared["body"])


def inner(a) -> int:
    WS = Path(a.workspace)
    runs = Path(a.runs)
    manifest_path = Path(a.manifest) if a.manifest else (
        WS / "benchmark/WildSongBench/benchmark/reproduction_manifest.jsonl")
    manifest_rows = [json.loads(l) for l in
                     manifest_path.read_text().splitlines() if l.strip()]
    if a.indices:
        manifest_rows = [r for r in manifest_rows
                         if r["prompt_index"] in set(a.indices)]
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
        print(f"[signal {signum}] ACTIVE cancel: aborting in-flight request",
              flush=True)
    signal.signal(signal.SIGINT, handle)
    signal.signal(signal.SIGTERM, handle)

    gi = json.loads(Path(a.generation_identity).read_text())
    gi_sha = gi["generation_identity_sha256"]
    runtime_commit = gi.get("runtime_commit", "n/a")
    runtime_tree = gi.get("runtime_tree_sha256", "n/a")
    model_sha = gi.get("model_sha256", "n/a")
    gpu_uuid = gi.get("gpu_uuid", "n/a")

    fresh = resumed = failed = interrupted_slots = 0
    t_campaign = time.perf_counter()
    _env_map, venv_rel = D.arm_env(a.arm)
    venv = str(WS / venv_rel)
    active_cancel = None
    for (i, j, seed) in expected:
        if STOP.is_set():
            break
        ident_str = f"wsb_{i:03d}_r{j}_s{seed}"
        cand = songs / ident_str
        wav = songs / f"{ident_str}.wav"
        receipt_path = receipts_dir / f"{ident_str}.json"
        if D.candidate_complete(cand) and receipt_path.is_file():
            r = json.loads(receipt_path.read_text())
            if r.get("run_id") == a.run_id:
                resumed += 1
                print(f"[resume] {ident_str} (this run, already complete)",
                      flush=True)
                continue
            print(f"[quarantine] {ident_str}: complete bundle from a "
                  f"DIFFERENT run_id {r.get('run_id')} — regenerating fresh",
                  flush=True)
            qdir = quarantine / time.strftime("%Y%m%dT%H%M%S")
            qdir.mkdir(parents=True, exist_ok=True)
            shutil.move(str(cand), str(qdir / ident_str))
            if wav.is_file():
                shutil.move(str(wav), str(qdir / f"{ident_str}.wav"))
            receipt_path.unlink()
        if cand.exists() and not D.candidate_complete(cand):
            qdir = quarantine / time.strftime("%Y%m%dT%H%M%S")
            qdir.mkdir(parents=True, exist_ok=True)
            shutil.move(str(cand), str(qdir / ident_str))
            if wav.is_file():
                shutil.move(str(wav), str(qdir / f"{ident_str}.wav"))
            D.append(journal, {"id": ident_str, "run_id": a.run_id,
                               "status": "quarantined(partial)"})

        row = next(r for r in manifest_rows if r["prompt_index"] == i)
        prompt_sha = D.hashlib_short(
            (row["style"] + "\x00" + row["lyrics"] + "\x00" + str(seed)))
        payload = {
            "style": row["style"], "lyrics": row["lyrics"], "seed": seed,
            "output_path": str(songs), "output_file_name": f"{ident_str}.wav",
            "artifacts_dir": str(cand), "id": ident_str, **D.OFFICIAL,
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
                resp = post_generation_cancelable(
                    a.port, payload, a.timeout, STOP)
                ok = bool(resp.get("audio"))
                if not ok:
                    err = f"no audio in response: {str(resp)[:300]}"
                break
            except ActiveCancellation as e:
                active_cancel = {"id": ident_str, "detail": str(e),
                                 "attempts": attempt}
                D.append(journal, {
                    "id": ident_str, "run_id": a.run_id,
                    "status": "interrupted(active-cancel)",
                    "request_started_at": t0_utc,
                    "abort": str(e), "retries": retries})
                interrupted_slots += 1
                print(f"[active-cancel] {ident_str}: {e}", flush=True)
                break
            except Exception as e:
                err = f"{type(e).__name__}: {e}"
                retries += 1
            print(f"[retry {attempt}] {ident_str}: {err}", flush=True)
            time.sleep(15)
        if active_cancel is not None:
            break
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
            D.append(journal, record)
            D.atomic_write(receipt_path, json.dumps(record, indent=1))
            failed += 1
            print(f"[FAIL] {ident_str}: {err}", flush=True)
            continue

        audio_ok, audio_info = D.validate_audio(wav, t0_epoch)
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
        if audio_ok and fin_ok:
            record.update(status="complete")
            D.append(journal, record)
            D.atomic_write(receipt_path, json.dumps(record, indent=1))
            fresh += 1
            print(f"[OK] {ident_str} ({t_req:.0f}s)", flush=True)
        else:
            record.update(status="finalization_failed",
                          error="audio_invalid" if not audio_ok else "finalize_failed")
            D.append(journal, record)
            D.atomic_write(receipt_path, json.dumps(record, indent=1))
            failed += 1

    wall = time.perf_counter() - t_campaign
    summary = {
        "run_id": a.run_id, "expected": len(expected),
        "fresh_generated": fresh, "resumed_this_run": resumed,
        "failed": failed,
        "interrupted_active_cancel": interrupted_slots,
        "pending": len(expected) - fresh - resumed - failed - interrupted_slots,
        "wall_s": round(wall, 1), "stopped_by_signal": STOP.is_set(),
        "active_cancel_detail": active_cancel,
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "generation_identity_sha256": gi_sha,
        "driver": "rc73_campaign_driver_active_cancel.py",
    }
    D.atomic_write(runs / "campaign_summary.json", json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    return 0 if (fresh + resumed) == len(expected) and failed == 0 else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--generation-identity", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, default=None,
                    help="drill manifest with synthetic lyrics "
                         "(default: frozen WSB manifest)")
    ap.add_argument("--workspace", default="/data/yue2")
    ap.add_argument("--port", type=int, default=31200)
    ap.add_argument("--timeout", type=float, default=3600.0)
    ap.add_argument("--max-retries", type=int, default=2)
    ap.add_argument("--indices", type=int, nargs="*", default=None)
    ap.add_argument("--inner", action="store_true")
    ap.add_argument("--arm", default="B3", choices=["A0", "B3"])
    a = ap.parse_args()

    if a.inner:
        return inner(a)

    runs = a.runs.resolve()
    runs.mkdir(parents=True, exist_ok=True)
    rc_file = runs / "run_config.json"
    want = {"run_id": a.run_id,
            "generation_identity_sha256": json.loads(
                a.generation_identity.read_text())["generation_identity_sha256"]}
    if rc_file.is_file():
        prev = json.loads(rc_file.read_text())
        if (prev.get("run_id") != want["run_id"]
                or prev.get("generation_identity_sha256")
                != want["generation_identity_sha256"]):
            print("FATAL: runs dir bound to a different run/identity")
            return 3
    else:
        D.atomic_write(rc_file, json.dumps(want, indent=1))

    arm_envs, venv_rel = D.arm_env(a.arm)
    env = {k: os.environ[k] for k in D.ENV_WHITELIST_BASE if k in os.environ}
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
    if a.manifest:
        inner_cmd += ["--manifest", str(Path(a.manifest).resolve())]
    if a.indices:
        inner_cmd += ["--indices", *map(str, a.indices)]
    cmd = ["bash", str(REPO / "scripts/campaign_ops/run_with_server.sh"),
           "--log-dir", "/data/yue2/rc73/logs", "--port", str(a.port),
           "--", *inner_cmd]
    print(f"[campaign] launching lifecycle: run_id={a.run_id} runs={runs}",
          flush=True)
    proc = subprocess.run(cmd, env=env)
    return proc.returncode


if __name__ == "__main__":
    sys.exit(main())
