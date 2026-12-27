#!/usr/bin/env python3
"""Supervisor for the formal Q3O 384/384 run on the Radeon 8060S.

Drives the FROZEN evaluator entry point exactly as the v1.4 pipeline did:

    <metrics python> wsb_eval.py score --input evaluation_inputs_B.jsonl --output scores/B
        --mode shard --metrics q3o --eval-python <metrics python> --per-python <launcher>

The launcher (make_launcher) execs q3o_rocm_runner_v16q.py worker for `--metric q3o`, which
swaps only the judge engine (resident 8060S engine) and then runs the frozen worker:
verify_release -> verify_environment -> mot_infer.eval_worker.run(root, 'q3o', jobs).
The frozen worker re-verifies every MP3 SHA256 before scoring, writes one atomic receipt per
song (receipts/<id>/q3o.json, bound to the audio/target/protocol identity) and only caches
complete/not_applicable results, so a restart resumes automatically.

This supervisor adds (no scoring logic): restart on worker crash, stall detection (no new
receipt for --stall-min), attempt ledger, ETA from real per-song receipts, progress JSON,
memory timeline paths, and a final per-song projection to Q3O_RESULTS_B.jsonl / .csv.
"""
from __future__ import annotations

import argparse, csv, json, math, os, signal, subprocess, sys, time
from pathlib import Path


def utcnow():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def read_receipts(scores: Path):
    rows = {}
    rdir = scores / "receipts"
    if not rdir.is_dir():
        return rows
    for d in sorted(rdir.iterdir()):
        p = d / "q3o.json"
        if p.is_file():
            try:
                v = json.loads(p.read_text())
                rows[d.name] = v
            except Exception:
                rows[d.name] = {"result": {"status": "unreadable"}}
    return rows


def make_launcher(path: Path, scripts: Path, metrics_py: Path, key_py: Path, journal: Path, timeline: Path, budget: Path, extra_env: dict):
    content = f"""#!/usr/bin/env bash
set -euo pipefail
unset LD_LIBRARY_PATH PYTHONHOME PYTHONPATH
export PYTHONPATH="{scripts}"
export FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE
export WSB_ROCM_TORCH_OVERRIDE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False
export Q3O_PLACEMENT_MODE={extra_env.get('Q3O_PLACEMENT_MODE', 'auto')}
export Q3O_RESERVE_GIB={extra_env.get('Q3O_RESERVE_GIB', '8.0')}
export Q3O_JOURNAL="{journal}"
export Q3O_TIMELINE="{timeline}"
export Q3O_MEMORY_BUDGET="{budget}"
export WSB_KEY_PYTHON="{key_py}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS={extra_env.get('OMP_NUM_THREADS', '8')}
export MIOPEN_FIND_MODE={extra_env.get('MIOPEN_FIND_MODE', 'FAST')}
export TORCH_BLAS_PREFER_HIPBLASLT=0
if [[ " $* " == *" --metric q3o "* ]]; then
  exec "{metrics_py}" "{scripts}/q3o_rocm_runner_v16q.py" worker "$@"
else
  exec "{metrics_py}" "$@"
fi
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)
    path.chmod(0o755)
    return path


def project_results(scores: Path, manifest_rows, out_dir: Path, identity: dict):
    """Project per-song receipts into Q3O_RESULTS_B.jsonl (schema yue2-qual-metric-result/1, like metric_results_B.jsonl)."""
    by_id = {r["id"]: r for r in manifest_rows}
    results, runtime, failures = [], [], []
    for rid, rec in read_receipts(scores).items():
        m = by_id.get(rid)
        if m is None:
            continue
        res = rec.get("result", {})
        q = res.get("q3o") or {}
        em = q.get("engine_metrics") or {}
        slot = f"B_p{m['prompt_index']:03d}_c{m['candidate_index']}"
        base = {"slot_id": slot, "prompt_index": m["prompt_index"], "candidate_index": m["candidate_index"], "seed": m["seed"],
                "language": m["lang"], "id": rid, "audio_sha256_mp3": m["audio_sha256"],
                "status": res.get("status"), "score": (res.get("scores") or {}).get("q3o"),
                "sub_scores": {k: q.get(k) for k in ("overall_0_5", "overall_0_1", "weight_sum", "invalid_score_count")} if q else None,
                "judgement": q.get("judgement"), "prompt_tokens": em.get("prompt_tokens"), "generated_tokens": em.get("generated_tokens"),
                "input_samples": em.get("input_samples"), "feature_frames": em.get("feature_frames"),
                "audio_seconds": em.get("input_audio_seconds"), "finish_reason": em.get("finish_reason"),
                "invalid_score_count": q.get("invalid_score_count"), "inference_seconds": em.get("seconds"),
                "memory_peak_bytes": em.get("vram_peak_alloc_bytes"), "memory_peak_gib": em.get("vram_peak_alloc_gib"),
                "truncated": em.get("truncated"), "full_audio_no_truncation": em.get("full_audio_no_truncation"),
                "model_revision": "26291f793822fb6be9555850f06dfe95f2d7e695", "model_identity": q.get("model_identity"),
                "evaluator_id": identity["evaluator_id"], "engine_variant": q.get("engine_variant"),
                "generation_device": "AMD Radeon RX 7900 XTX 24GB (historical B0 generation)",
                "evaluation_device": identity["evaluation_device"], "receipt_identity": rec.get("identity"),
                "receipt_result_sha256": rec.get("result_sha256"), "recorded_utc": utcnow()}
        results.append(base)
        runtime.append({k: base[k] for k in ("slot_id", "prompt_index", "candidate_index", "seed", "language", "status", "score", "prompt_tokens",
                                              "generated_tokens", "input_samples", "feature_frames", "audio_seconds", "finish_reason",
                                              "inference_seconds", "memory_peak_gib", "engine_variant")})
        if res.get("status") != "complete":
            failures.append({**base, "error": res.get("error")})
    results.sort(key=lambda r: (r["prompt_index"], r["candidate_index"]))
    runtime.sort(key=lambda r: (r["prompt_index"], r["candidate_index"]))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "Q3O_RESULTS_B.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in results))
    if runtime:
        with open(out_dir / "Q3O_RUNTIME_384.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(runtime[0].keys())); w.writeheader(); w.writerows(runtime)
    (out_dir / "Q3O_FAILURES_AND_RETRIES.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in failures))
    return results, failures


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-root", required=True)
    ap.add_argument("--scripts", required=True)
    ap.add_argument("--state", required=True)
    ap.add_argument("--out", required=True, help="run output dir (ledger, progress, launcher)")
    ap.add_argument("--final-dir", required=True, help="where Q3O_RESULTS_B.* are projected")
    ap.add_argument("--max-attempts", type=int, default=12)
    ap.add_argument("--stall-min", type=float, default=90.0, help="restart if no new receipt for this long")
    ap.add_argument("--attempt-timeout-h", type=float, default=48.0)
    ap.add_argument("--max-song-seconds", type=float, default=3600.0)
    ap.add_argument("--manifest", required=True)
    a = ap.parse_args()
    eval_root, scripts, state, out, final = (Path(x).resolve() for x in (a.eval_root, a.scripts, a.state, a.out, a.final))
    out.mkdir(parents=True, exist_ok=True)
    metrics_py = eval_root / ".venvs/metrics/bin/python"
    key_py = eval_root / ".venvs/key/bin/python"
    inp = state / "evaluation_inputs_B.jsonl"
    scores = state / "scores" / "B"
    launcher = make_launcher(out / "q3o_per_python.sh", scripts, metrics_py, key_py, out / "q3o_journal.jsonl",
                             out / "Q3O_MEMORY_TIMELINE.csv", out / "Q3O_MEMORY_BUDGET.json", os.environ)
    manifest_rows = [json.loads(l) for l in (scores / "audio_manifest.jsonl").read_text().splitlines() if l.strip()]
    assert len(manifest_rows) == 384, len(manifest_rows)
    identity = {"evaluator_id": "wsb_metrics-2026.09.09.2-rocm101-patched-v14",
                "evaluation_device": "AMD Radeon 8060S (gfx1151) WSL2 ROCm 10.1.0",
                "evaluator_root_sha": {p.name: __import__("hashlib").sha256(p.read_bytes()).hexdigest() for p in
                                       (eval_root / "wsb_eval.py", eval_root / "src/mot_infer/eval_worker.py", eval_root / "vendor/wsb_q3o.py", eval_root / "assets.lock.json")},
                "frozen_engine_v15_sha256": __import__("hashlib").sha256((scripts / "q3o_rocm_engine_v15.py").read_bytes()).hexdigest(),
                "engine_v16q_sha256": __import__("hashlib").sha256((scripts / "q3o_rocm_engine_v16q.py").read_bytes()).hexdigest(),
                "runner_sha256": __import__("hashlib").sha256((scripts / "q3o_rocm_runner_v16q.py").read_bytes()).hexdigest(),
                "input_manifest_sha256": __import__("hashlib").sha256(inp.read_bytes()).hexdigest(),
                "audio_manifest_sha256": __import__("hashlib").sha256((scores / "audio_manifest.jsonl").read_bytes()).hexdigest(),
                "decoding": {"greedy": True, "temperature": 0, "max_tokens": 1024, "eos_token_id": 151645, "truncation": False},
                "dtype": "bfloat16", "attn": "sdpa", "routing": "STABLE_SORT_TOPK_LOWEST_INDEX_TIES", "placement_mode": os.environ.get("Q3O_PLACEMENT_MODE", "auto"),
                "retry_policy": {"max_attempts": a.max_attempts, "stall_min": a.stall_min, "attempt_timeout_h": a.attempt_timeout_h},
                "frozen_utc": utcnow()}
    (out / "RUN_IDENTITY.json").write_text(json.dumps(identity, indent=1))
    ledger = out / "EXECUTION_LEDGER.jsonl"
    progress = out / "PROGRESS.json"

    def log(ev):
        ev = {"ts": utcnow(), **ev}
        with ledger.open("a") as f:
            f.write(json.dumps(ev, default=str) + "\n")

    env = dict(os.environ)
    for k in ("LD_LIBRARY_PATH", "PYTHONHOME", "PYTHONPATH", "ROCK_HOME", "ROCM_PATH"):
        env.pop(k, None)
    env.update({"WSB_ROCM_TORCH_OVERRIDE": "1", "FLASH_ATTENTION_TRITON_AMD_ENABLE": "TRUE", "HF_HUB_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false", "Q3O_PLACEMENT_MODE": os.environ.get("Q3O_PLACEMENT_MODE", "auto"),
                "Q3O_RESERVE_GIB": os.environ.get("Q3O_RESERVE_GIB", "8.0"), "WSB_KEY_PYTHON": str(key_py)})
    env.pop("Q3O_JOURNAL", None); env.pop("Q3O_TIMELINE", None); env.pop("Q3O_MEMORY_BUDGET", None)
    cmd = [str(metrics_py), str(eval_root / "wsb_eval.py"), "score", "--input", str(inp), "--output", str(scores),
           "--mode", "shard", "--metrics", "q3o", "--eval-python", str(metrics_py), "--per-python", str(launcher)]
    log({"event": "supervisor_start", "cmd": cmd, "identity": identity})
    t_start = time.time()
    durations = []
    for attempt in range(1, a.max_attempts + 1):
        seen = {k for k, v in read_receipts(scores).items() if v.get("result", {}).get("status") in ("complete", "not_applicable")}
        if len(seen) >= 384:
            break
        log({"event": "attempt_start", "attempt": attempt, "complete_before": len(seen)})
        logf = (out / f"score_B_q3o_attempt{attempt}.log").open("ab")
        p = subprocess.Popen(cmd, env=env, stdout=logf, stderr=subprocess.STDOUT, start_new_session=True)
        last_n, last_t = len(seen), time.time()
        while p.poll() is None:
            time.sleep(15)
            recs = read_receipts(scores)
            n = sum(1 for v in recs.values() if v.get("result", {}).get("status") in ("complete", "not_applicable"))
            failed = sum(1 for v in recs.values() if v.get("result", {}).get("status") not in ("complete", "not_applicable"))
            done_secs = [v["result"].get("seconds") for v in recs.values() if v.get("result", {}).get("status") == "complete" and v["result"].get("seconds")]
            for s in done_secs:
                if s not in durations:
                    durations.append(s)
            if n > last_n:
                last_n, last_t = n, time.time()
            stalled = (time.time() - last_t) / 60 > a.stall_min
            timed_out = (time.time() - t_start) / 3600 > a.attempt_timeout_h
            mean_s = (sum(durations) / len(durations)) if durations else None
            p95 = sorted(durations)[int(0.95 * (len(durations) - 1))] if durations else None
            eta_h = ((384 - n) * mean_s / 3600) if mean_s else None
            prog = {"ts": utcnow(), "attempt": attempt, "completed_receipts": n, "valid_complete": n, "failed_receipts": failed, "pending": 384 - n,
                    "retried_slots": len(recs) - n - failed if len(recs) > n + failed else 0,
                    "average_seconds_per_song": round(mean_s, 2) if mean_s else None, "p50_seconds_per_song": round(sorted(durations)[len(durations)//2], 2) if durations else None,
                    "p95_seconds_per_song": round(p95, 2) if p95 else None, "estimated_remaining_hours": round(eta_h, 2) if eta_h else None,
                    "elapsed_hours": round((time.time() - t_start) / 3600, 2), "engine_identity": identity["evaluator_id"],
                    "placement_mode": identity["placement_mode"], "stalled": stalled, "pid": p.pid}
            tmp = progress.with_suffix(".tmp"); tmp.write_text(json.dumps(prog, indent=1)); tmp.replace(progress)
            if stalled or timed_out:
                log({"event": "attempt_kill", "attempt": attempt, "reason": "stall" if stalled else "timeout", "complete": n})
                os.killpg(p.pid, signal.SIGTERM); time.sleep(20)
                try: os.killpg(p.pid, signal.SIGKILL)
                except ProcessLookupError: pass
                break
        try:
            p.wait(timeout=60)
        except subprocess.TimeoutExpired:
            pass
        logf.close()
        recs = read_receipts(scores)
        n = sum(1 for v in recs.values() if v.get("result", {}).get("status") in ("complete", "not_applicable"))
        log({"event": "attempt_end", "attempt": attempt, "rc": p.returncode, "complete_after": n})
        if n >= 384:
            break
        if p.returncode == 0 and n < 384:
            # frozen worker returned 0 but coverage incomplete: nothing more will change
            break
        time.sleep(10)
    recs = read_receipts(scores)
    n = sum(1 for v in recs.values() if v.get("result", {}).get("status") in ("complete", "not_applicable"))
    results, failures = project_results(scores, manifest_rows, final, identity)
    cov = {"schema": "yue2-v16q-q3o-coverage/1", "recorded_utc": utcnow(), "expected": 384, "complete": n,
           "failed": sum(1 for v in recs.values() if v.get("result", {}).get("status") not in ("complete", "not_applicable")),
           "missing": 384 - len(recs), "zero_filled": False, "historical_scores_used": False,
           "unique_slots": len({r["slot_id"] for r in results}), "coverage_full": n == 384,
           "total_wall_seconds": round(time.time() - t_start, 1), "attempts": attempt,
           "average_seconds_per_song": round(sum(durations) / len(durations), 2) if durations else None}
    (final / "Q3O_COVERAGE.json").write_text(json.dumps(cov, indent=1))
    log({"event": "supervisor_end", "coverage": cov})
    print(json.dumps(cov), flush=True)
    return 0 if n == 384 else 1


if __name__ == "__main__":
    raise SystemExit(main())
