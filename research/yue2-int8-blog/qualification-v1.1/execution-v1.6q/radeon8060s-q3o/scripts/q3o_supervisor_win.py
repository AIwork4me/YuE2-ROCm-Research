#!/usr/bin/env python3
"""Supervisor for the formal Q3O 384/384 run — R3 (WSL2 control plane + Windows-native ROCm worker).

Per attempt:
  1. the frozen evaluator entry point is started in WSL2 exactly as before
         <metrics python> wsb_eval.py score --input evaluation_inputs_B.jsonl --output scores/B
             --mode shard --metrics q3o --eval-python <metrics python> --per-python <launcher>
     the launcher execs q3o_rocm_runner_win.py worker, which starts the bridge server (127.0.0.1:PORT,
     marker BRIDGE_LISTENING.json) and then runs the frozen worker: verify_release -> verify_environment ->
     mot_infer.eval_worker.run(root, 'q3o', jobs). The control plane is headless (no GPU context).
  2. once the bridge is listening, the Windows worker (q3o_win_worker.py --mode serve) is launched detached
     through PowerShell Start-Process, with the Windows memory watchdog (q3o_mem_watchdog_win.py) as a sibling.
  3. every receipt is validated through q3o_receipt_validation.validate_q3o_receipt bound to the preregistered
     384 slots AND to the independently decoded full-audio length of every slot (Q3O_EXPECTED_AUDIO_LENGTHS.json);
     a receipt counts only with a passing platform canary, one engine variant and one runtime fingerprint.
  4. stall / crash / timeout -> kill the WSL attempt AND the Windows worker (by PID), retry (completed receipts
     are cached by the frozen worker).
Outputs: EXECUTION_LEDGER.jsonl, PROGRESS.json (refreshed at least every 16 valid songs), final projection
Q3O_RESULTS_B.jsonl / Q3O_RUNTIME_384.csv / Q3O_FAILURES_AND_RETRIES.jsonl / Q3O_COVERAGE.json."""
from __future__ import annotations

import argparse
import csv
import json
import os
import secrets
import signal
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import q3o_receipt_validation as rv  # noqa: E402

ALLOWED_ENGINE_VARIANTS = {"ROCM_PORTED_Q3O_SDPA_WIN_R3+HYBRID_DISK", "ROCM_PORTED_Q3O_SDPA_WIN_R3+RESIDENT"}  # exactly ONE per run


def utcnow():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def read_receipts(scores: Path) -> dict:
    rows = {}
    rdir = scores / "receipts"
    if not rdir.is_dir():
        return rows
    for d in sorted(rdir.iterdir()):
        p = d / "q3o.json"
        if p.is_file():
            try:
                rows[d.name] = json.loads(p.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                rows[d.name] = {"result": {"status": "unreadable"}}
    return rows


def build_registry_from_state(state: Path, manifest: Path, lengths_path: Path | None) -> dict:
    rows = [json.loads(l) for l in manifest.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(rows) == rv.EXPECTED_SLOTS, f"manifest has {len(rows)} rows, expected {rv.EXPECTED_SLOTS}"
    protocol = json.loads((manifest.parent / "protocol.json").read_text(encoding="utf-8"))
    flac_by_id = {}
    for r in rows:
        enc = manifest.parent / "audio" / r["id"] / "encoding.json"
        flac_by_id[r["id"]] = json.loads(enc.read_text(encoding="utf-8")).get("source_flac_sha256") if enc.is_file() else None
    inputs_p = state / "evaluation_inputs_B.jsonl"
    flac_by_slot = None
    if inputs_p.is_file():
        flac_by_slot = {rv.slot_id_of(i["prompt_index"], i["candidate_index"]): i["audio_flac_sha256"]
                        for i in (json.loads(l) for l in inputs_p.read_text(encoding="utf-8").splitlines() if l.strip())}
    audio_lengths = None
    if lengths_path is not None and lengths_path.is_file():
        audio_lengths = json.loads(lengths_path.read_text(encoding="utf-8"))["slots"]
    return rv.build_registry(rows, flac_by_id, protocol, flac_by_slot, audio_lengths=audio_lengths)


def make_launcher(path: Path, scripts: Path, metrics_py: Path, key_py: Path, journal: Path, env: dict) -> Path:
    content = f"""#!/usr/bin/env bash
set -euo pipefail
unset LD_LIBRARY_PATH PYTHONHOME PYTHONPATH
export PYTHONPATH="{scripts}"
export FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE
export WSB_ROCM_TORCH_OVERRIDE=1
export HIP_VISIBLE_DEVICES=""
export Q3O_WIN_PORT={env['Q3O_WIN_PORT']}
export Q3O_WIN_TOKEN_FILE="{env['Q3O_WIN_TOKEN_FILE']}"
export Q3O_WIN_OUT="{env['Q3O_WIN_OUT']}"
export WSB_KEY_PYTHON="{key_py}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS={env.get('OMP_NUM_THREADS', '8')}
if [[ " $* " == *" --metric q3o "* ]]; then
  exec "{metrics_py}" "{scripts}/q3o_rocm_runner_win.py" worker "$@"
else
  exec "{metrics_py}" "$@"
fi
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content.encode("utf-8")); path.chmod(0o755)
    return path


def _ps(cmd: str) -> str:
    try:
        r = subprocess.run(["powershell.exe", "-NoProfile", "-Command", "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; " + cmd], capture_output=True, timeout=120)
        return r.stdout.decode("utf-8", errors="replace").strip()
    except Exception as exc:  # noqa: BLE001
        return f"POWERSHELL_ERROR {exc!r}"


def _ps_args(items: list[str]) -> str:
    """PowerShell array literal of single-quoted arguments. Start-Process joins the array with spaces without
    quoting, so an argument that contains whitespace is wrapped in embedded double quotes; single quotes doubled."""
    def one(x):
        x = str(x).replace("/", "\\")
        if " " in x:
            x = '"' + x.replace('"', '\\"') + '"'
        return "'" + x.replace("'", "''") + "'"
    return "@(" + ", ".join(one(x) for x in items) + ")"


def launch_windows_worker(args: dict, log_dir_win: str) -> tuple[int | None, int | None]:
    """Ask the Windows-side babysitter (scratch/r3/win_babysitter.ps1, started once from Windows) to launch
    q3o_win_worker.py --mode serve plus its memory watchdog, through a request / result file pair in the bridge
    dir. A process started from inside WSL keeps the interop console alive for its whole lifetime (observed: the
    PowerShell call blocks until the worker exits), so the worker must be started from the Windows side.
    Returns (worker_pid, watchdog_pid)."""
    import secrets
    bridge = Path(args["bridge_dir_wsl"])  # file I/O from WSL; the Windows path goes into the request for the babysitter
    req_id = secrets.token_hex(8)
    result = bridge / "LAUNCH_result.json"
    if result.is_file():
        result.unlink()
    request = {"req_id": req_id, "python": args["python"], "script": args["script"], "watchdog_script": args["watchdog_script"], "model_dir": args["model_dir"],
               "out_dir": args["out_dir"], "placement": args["placement"], "n_resident": args["n_resident"], "port": args["port"], "token_file": args["token_file"],
               "identity": args["identity"], "workdir": args["workdir"], "min_available_gib": args["min_available_gib"],
               "max_committed_gib": args["max_committed_gib"], "wall_min": args["wall_min"]}
    tmp = bridge / "LAUNCH_request.tmp.json"
    tmp.write_text(json.dumps(request), encoding="ascii")
    tmp.replace(bridge / "LAUNCH_request.json")  # atomic publish
    t0 = time.time()
    while time.time() - t0 < 120:
        if result.is_file():
            try:
                r = json.loads(result.read_text(encoding="ascii"))
                if r.get("req_id") == req_id:
                    return r.get("worker_pid"), r.get("watchdog_pid")
            except Exception:  # noqa: BLE001
                pass
        time.sleep(1)
    return None, None


def launch_windows_watchdog(args: dict, pid: int, log_dir_win: str) -> int | None:  # started together with the worker by the babysitter
    return None


def kill_windows(pid: int | None):
    if pid is None:
        return
    _ps(f"Stop-Process -Id {pid} -Force -ErrorAction SilentlyContinue")


def _pctl(vals, q):
    if not vals:
        return None
    s = sorted(vals)
    return round(s[min(len(s) - 1, int(q * (len(s) - 1)))], 2)


def project_results(scores: Path, cov: dict, out_dir: Path):
    results, runtime, failures = [], [], []
    valid = cov["_rows"]
    for slot_id in sorted(valid, key=lambda s: (valid[s]["slot"]["prompt_index"], valid[s]["slot"]["candidate_index"])):
        rec, slot = valid[slot_id]["receipt"], valid[slot_id]["slot"]
        base = rv.project_row(rec, slot, {"evaluator_id": "wsb_metrics-2026.09.09.2-rocm101-patched-v14",
                                          "evaluation_device": "AMD Radeon 8060S (gfx1151) Windows native ROCm, R3 bridge (control plane WSL2 CPU)"})
        results.append(base)
        runtime.append({k: base.get(k) for k in ("slot_id", "prompt_index", "candidate_index", "seed", "language", "status", "score", "prompt_tokens", "generated_tokens",
                                                 "input_samples", "feature_frames", "audio_seconds", "finish_reason", "inference_seconds", "memory_peak_gib", "engine_variant",
                                                 "runtime_fingerprint_sha256", "platform_canary_all_ok")})
    recs = read_receipts(scores)
    for rid in sorted(cov["invalid"]):
        rec = recs.get(rid) or {}; res = rec.get("result") or {}
        failures.append({"id": rid, "reasons": cov["invalid"][rid], "status": res.get("status"), "error": res.get("error")})
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "Q3O_RESULTS_B.jsonl").write_bytes("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in results).encode("utf-8"))
    if runtime:
        with open(out_dir / "Q3O_RUNTIME_384.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(runtime[0].keys())); w.writeheader(); w.writerows(runtime)
    (out_dir / "Q3O_FAILURES_AND_RETRIES.jsonl").write_bytes("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in failures).encode("utf-8"))
    return results, failures


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-root", required=True); ap.add_argument("--scripts", required=True, help="WSL dir with the control-plane modules (LF)")
    ap.add_argument("--state", required=True); ap.add_argument("--out", required=True); ap.add_argument("--final-dir", required=True)
    ap.add_argument("--manifest", required=True); ap.add_argument("--audio-lengths", default=None, help="Q3O_EXPECTED_AUDIO_LENGTHS.json")
    ap.add_argument("--n-resident", type=int, default=33, help="mission §7: 30 / 33 / 36")
    ap.add_argument("--placement", default="hybrid_disk")
    ap.add_argument("--port", type=int, default=47100)
    ap.add_argument("--bridge-dir", required=True, help="shared NTFS dir (token file, markers), WSL path")
    ap.add_argument("--bridge-dir-win", required=True, help="the same dir as a Windows path")
    ap.add_argument("--win-python", required=True, help="Windows python (q3o_win_r3) as a Windows path")
    ap.add_argument("--win-scripts", required=True, help="dir with q3o_win_worker.py, as a Windows path")
    ap.add_argument("--win-model-dir", required=True); ap.add_argument("--win-out-dir", required=True)
    ap.add_argument("--win-identity", required=True, help="MODEL_IDENTITY.json as a Windows path")
    ap.add_argument("--min-available-gib", type=float, default=10.0); ap.add_argument("--max-committed-gib", type=float, default=66.0)
    ap.add_argument("--max-attempts", type=int, default=12); ap.add_argument("--stall-min", type=float, default=20.0)
    ap.add_argument("--attempt-timeout-h", type=float, default=48.0); ap.add_argument("--wall-min", type=float, default=6000.0)
    ap.add_argument("--load-grace-min", type=float, default=15.0, help="no stall detection before the first receipt or this long after a (re)start")
    a = ap.parse_args()
    eval_root, scripts, state, out, final_dir, bridge = (Path(x).resolve() for x in (a.eval_root, a.scripts, a.state, a.out, a.final_dir, a.bridge_dir))
    manifest = Path(a.manifest).resolve(); lengths = Path(a.audio_lengths).resolve() if a.audio_lengths else None
    out.mkdir(parents=True, exist_ok=True); bridge.mkdir(parents=True, exist_ok=True)
    metrics_py = eval_root / ".venvs/metrics/bin/python"; key_py = eval_root / ".venvs/key/bin/python"
    inp = state / "evaluation_inputs_B.jsonl"; scores = state / "scores" / "B"
    token_file = bridge / "token"
    if not token_file.is_file():
        token_file.write_text(secrets.token_hex(32) + "\n", encoding="utf-8")
    win_out = Path(a.win_out_dir)
    env_q = {"Q3O_WIN_PORT": str(a.port), "Q3O_WIN_TOKEN_FILE": str(token_file), "Q3O_WIN_OUT": str(out)}
    launcher = make_launcher(out / "q3o_per_python.sh", scripts, metrics_py, key_py, out / "q3o_control_journal.jsonl", env_q)
    # protocol.json is written by the frozen `wsb_eval.py score` at the start of the FIRST attempt; the registry
    # (identity binding) is therefore built right after that file appears (see wait_for_protocol below)
    registry: dict | None = None
    sha = lambda p: __import__("hashlib").sha256(Path(p).read_bytes()).hexdigest()  # noqa: E731
    wargs = {"bridge_dir": a.bridge_dir_win, "bridge_dir_wsl": str(bridge), "python": a.win_python, "script": os.path.join(a.win_scripts, "q3o_win_worker.py"), "watchdog_script": os.path.join(a.win_scripts, "q3o_mem_watchdog_win.py"),
             "model_dir": a.win_model_dir, "out_dir": a.win_out_dir, "placement": a.placement, "n_resident": a.n_resident, "port": a.port,
             "token_file": os.path.join(a.bridge_dir_win, "token"), "identity": a.win_identity, "workdir": a.win_scripts,
             "min_available_gib": a.min_available_gib, "max_committed_gib": a.max_committed_gib, "wall_min": a.wall_min}
    identity = {"evaluator_id": "wsb_metrics-2026.09.09.2-rocm101-patched-v14",
                "evaluation_device": "AMD Radeon 8060S (gfx1151) Windows native ROCm, R3 bridge (control plane WSL2 CPU, frozen evaluator byte-identical)",
                "evaluator_root_sha": {p: sha(eval_root / p) for p in ("wsb_eval.py", "src/mot_infer/eval_worker.py", "vendor/wsb_q3o.py", "assets.lock.json")},
                "frozen_engine_v15_sha256": sha(scripts / "q3o_rocm_engine_v15.py"), "win_worker_sha256": sha(Path(a.win_scripts) / "q3o_win_worker.py") if Path(a.win_scripts).is_file() else None,
                "bridge_sha256": sha(scripts / "q3o_win_bridge.py"), "runner_sha256": sha(scripts / "q3o_rocm_runner_win.py"),
                "receipt_validation_sha256": sha(scripts / "q3o_receipt_validation.py"), "supervisor_sha256": sha(__file__),
                "input_manifest_sha256": sha(inp), "audio_manifest_sha256": sha(manifest), "protocol_sha256": "written by the frozen wsb_eval.py score at the first attempt (recorded in EXECUTION_LEDGER)",
                "audio_lengths_sha256": sha(lengths) if lengths else None,
                "decoding": {"greedy": True, "temperature": 0, "max_tokens": rv.MAX_TOKENS, "eos_token_id": 151645, "truncation": False},
                "dtype": "bfloat16", "attn": "sdpa (MATH backend forced on gfx1151)", "routing": "STABLE_SORT_TOPK_LOWEST_INDEX_TIES",
                "placement": a.placement, "n_resident": a.n_resident, "allowed_engine_variants": sorted(ALLOWED_ENGINE_VARIANTS), "single_engine_variant_required": True,
                "single_runtime_fingerprint_required": True, "platform_canary_required": True, "full_audio_length_binding": lengths is not None,
                "retry_policy": {"max_attempts": a.max_attempts, "stall_min": a.stall_min, "attempt_timeout_h": a.attempt_timeout_h},
                "frozen_utc": utcnow()}
    (out / "RUN_IDENTITY.json").write_bytes(json.dumps(identity, indent=1).encode("utf-8"))
    ledger = out / "EXECUTION_LEDGER.jsonl"; progress = out / "PROGRESS.json"

    def build_registry_when_ready(timeout_s: float = 900.0) -> dict:
        """Wait for the frozen protocol.json, then build the preregistered registry (identity binding) once."""
        nonlocal registry
        t0 = time.time()
        while not (scores / "protocol.json").is_file() and time.time() - t0 < timeout_s:
            time.sleep(3)
        if not (scores / "protocol.json").is_file():
            raise RuntimeError("frozen wsb_eval.py did not write protocol.json")
        time.sleep(2)  # let the writer finish
        protocol_sha = sha(scores / "protocol.json")
        registry = build_registry_from_state(state, manifest, lengths)
        assert len(registry) == rv.EXPECTED_SLOTS, len(registry)
        identity["protocol_sha256"] = protocol_sha
        (out / "RUN_IDENTITY.json").write_bytes(json.dumps(identity, indent=1).encode("utf-8"))
        (out / "SLOT_REGISTRY.json").write_bytes(json.dumps({k: {kk: vv for kk, vv in v.items()} for k, v in registry.items()}, indent=1).encode("utf-8"))
        log({"event": "registry_built", "slots": len(registry), "protocol_sha256": protocol_sha, "audio_lengths_bound": lengths is not None})
        return registry

    def log(ev):
        ev = {"ts": utcnow(), **ev}
        with ledger.open("a") as f:
            f.write(json.dumps(ev, default=str) + "\n")

    env = dict(os.environ)
    for k in ("LD_LIBRARY_PATH", "PYTHONHOME", "PYTHONPATH", "ROCK_HOME", "ROCM_PATH"):
        env.pop(k, None)
    env.update({"WSB_ROCM_TORCH_OVERRIDE": "1", "FLASH_ATTENTION_TRITON_AMD_ENABLE": "TRUE", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                "TOKENIZERS_PARALLELISM": "false", "WSB_KEY_PYTHON": str(key_py), "HIP_VISIBLE_DEVICES": "", **env_q})
    cmd = [str(metrics_py), str(eval_root / "wsb_eval.py"), "score", "--input", str(inp), "--output", str(scores), "--mode", "shard", "--metrics", "q3o",
           "--eval-python", str(metrics_py), "--per-python", str(launcher)]
    log({"event": "supervisor_start", "cmd": cmd, "identity": identity})
    t_start = time.time(); durations: list[float] = []; retries = 0

    def n_valid():
        if registry is None:
            return 0, {"valid_complete": 0, "invalid": {}, "missing": [], "_rows": {}, "single_engine_fingerprint": True, "single_runtime_fingerprint": True,
                       "runtime_fingerprints_seen": [], "engine_variants_seen": []}
        c = rv.validate_receipts(read_receipts(scores), registry, ALLOWED_ENGINE_VARIANTS)
        return c["valid_complete"], c

    def health():
        h = {}
        try:
            h["windows_worker"] = json.loads((win_out / "LAST_SAMPLE.json").read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            pass
        try:
            h["watchdog_trip"] = json.loads((win_out / "WATCHDOG_TRIP.json").read_text(encoding="utf-8")).get("trip")
        except Exception:  # noqa: BLE001
            pass
        return h

    log({"event": "resume_state", "note": "receipts are validated once the frozen protocol.json exists (first attempt)"})
    attempt = 0
    for attempt in range(1, a.max_attempts + 1):
        n, cov = n_valid()
        if n >= rv.EXPECTED_SLOTS:
            break
        log({"event": "attempt_start", "attempt": attempt, "valid_before": n, "invalid_before": len(cov["invalid"])})
        marker = out / "BRIDGE_LISTENING.json"
        if marker.is_file():
            marker.unlink()
        logf = (out / f"score_B_q3o_attempt{attempt}.log").open("ab")
        p = subprocess.Popen(cmd, env=env, stdout=logf, stderr=subprocess.STDOUT, start_new_session=True)
        t_marker = time.time()
        while not marker.is_file() and p.poll() is None and time.time() - t_marker < 180:
            time.sleep(2)
        if registry is None:
            build_registry_when_ready()
        win_pid = wd_pid = None
        if marker.is_file():
            win_pid, wd_pid = launch_windows_worker(wargs, a.bridge_dir_win)
            log({"event": "windows_worker_launched", "pid": win_pid, "watchdog_pid": wd_pid, "placement": a.placement, "n_resident": a.n_resident,
                 "babysitter_state": (json.loads((bridge / "WINDOWS_WORKER_STATE.json").read_text(encoding="ascii")) if (bridge / "WINDOWS_WORKER_STATE.json").is_file() else None)})
        else:
            log({"event": "bridge_marker_missing", "rc": p.poll()})
        last_n, last_t = n, time.time() + a.load_grace_min * 60
        while p.poll() is None:
            time.sleep(15)
            n, cov = n_valid()
            failed = len(cov["invalid"])
            done_secs = [r["receipt"]["result"].get("seconds") for r in cov["_rows"].values()]
            for s in done_secs:
                if isinstance(s, (int, float)) and s not in durations:
                    durations.append(s)
            if n > last_n:
                last_n, last_t = n, time.time()
            stalled = (time.time() - last_t) / 60 > a.stall_min
            timed_out = (time.time() - t_start) / 3600 > a.attempt_timeout_h
            mean_s = (sum(durations) / len(durations)) if durations else None
            eta_h = ((rv.EXPECTED_SLOTS - n) * mean_s / 3600) if mean_s else None
            prog = {"ts": utcnow(), "attempt": attempt, "valid_complete": n, "valid_slots": n, "failed_or_invalid_receipts": failed, "retries": retries,
                    "pending": rv.EXPECTED_SLOTS - n, "not_applicable_counted": False, "single_engine_fingerprint": cov["single_engine_fingerprint"],
                    "single_runtime_fingerprint": cov["single_runtime_fingerprint"], "runtime_fingerprints_seen": cov["runtime_fingerprints_seen"],
                    "average_seconds_per_song": round(mean_s, 2) if mean_s else None, "p50_seconds_per_song": _pctl(durations, 0.5), "p95_seconds_per_song": _pctl(durations, 0.95),
                    "estimated_remaining_hours": round(eta_h, 2) if eta_h else None, "elapsed_hours": round((time.time() - t_start) / 3600, 2),
                    "engine_variants_seen": cov["engine_variants_seen"], "placement_mode": a.placement, "n_resident": a.n_resident, "stalled": stalled,
                    "pid": p.pid, "windows_worker_pid": win_pid, "resource_health": health(),
                    "memory_peak_gib_torch": max([r["receipt"]["result"]["q3o"].get("vram_peak_alloc_gib") or 0 for r in cov["_rows"].values()] or [0])}
            tmp = progress.with_suffix(".tmp"); tmp.write_bytes(json.dumps(prog, indent=1).encode("utf-8")); tmp.replace(progress)
            project_results(scores, cov, final_dir)
            if stalled or timed_out:
                log({"event": "attempt_kill", "attempt": attempt, "reason": "stall" if stalled else "timeout", "valid": n, "retries": retries + 1})
                retries += 1
                os.killpg(p.pid, signal.SIGTERM); time.sleep(20)
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                kill_windows(win_pid); kill_windows(wd_pid)
                break
        try:
            p.wait(timeout=60)
        except subprocess.TimeoutExpired:
            pass
        logf.close()
        kill_windows(win_pid); kill_windows(wd_pid)
        n, cov = n_valid()
        log({"event": "attempt_end", "attempt": attempt, "rc": p.returncode, "valid_after": n, "invalid_after": len(cov["invalid"]), "health": health()})
        if n >= rv.EXPECTED_SLOTS:
            break
        if p.returncode == 0 and n < rv.EXPECTED_SLOTS:
            log({"event": "frozen_worker_returned_zero_incomplete", "valid": n, "invalid": len(cov["invalid"])})
            # the frozen worker exits 0 only if nothing failed; an incomplete run with rc 0 means receipts are invalid -> stop
            break
        time.sleep(10)
    n, cov = n_valid()
    results, failures = project_results(scores, cov, final_dir)
    cov_out = {k: v for k, v in cov.items() if not k.startswith("_")}
    cov_out.update({"recorded_utc": utcnow(), "attempts": attempt, "retries": retries, "total_wall_seconds": round(time.time() - t_start, 1),
                    "average_seconds_per_song": round(sum(durations) / len(durations), 2) if durations else None,
                    "unique_slots": len({r["slot_id"] for r in results}), "projected_rows": len(results),
                    "receipt_validation": "q3o_receipt_validation.validate_q3o_receipt (single predicate; R3 rules: canary, fingerprint, full-audio length, dimensions)",
                    "registry_sha256": sha(out / "SLOT_REGISTRY.json")})
    (final_dir / "Q3O_COVERAGE.json").write_bytes(json.dumps(cov_out, indent=1).encode("utf-8"))
    log({"event": "supervisor_end", "coverage": {k: cov_out[k] for k in ("valid_complete", "coverage_full", "single_engine_fingerprint", "single_runtime_fingerprint")}})
    print(json.dumps({k: cov_out[k] for k in ("valid_complete", "coverage_full", "single_engine_fingerprint", "single_runtime_fingerprint", "engine_variants_seen")}), flush=True)
    return 0 if cov_out["coverage_full"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
