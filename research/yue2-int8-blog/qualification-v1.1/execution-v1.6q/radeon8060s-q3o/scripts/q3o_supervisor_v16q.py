#!/usr/bin/env python3
"""Supervisor for the formal Q3O 384/384 run on the Radeon 8060S.

Drives the FROZEN evaluator entry point exactly as the v1.4 pipeline did:

    <metrics python> wsb_eval.py score --input evaluation_inputs_B.jsonl --output scores/B
        --mode shard --metrics q3o --eval-python <metrics python> --per-python <launcher>

The launcher (make_launcher) execs q3o_rocm_runner_v16q.py worker for `--metric q3o`, which
swaps only the judge engine (8060S hybrid engine + the gfx1151 platform fixes) and then runs the
frozen worker: verify_release -> verify_environment -> mot_infer.eval_worker.run(root, 'q3o', jobs).
The frozen worker re-verifies every MP3 SHA256 before scoring and writes one atomic receipt per song
(receipts/<id>/q3o.json, bound to the audio/target/protocol identity).

VALIDITY (single source of truth: q3o_receipt_validation.validate_q3o_receipt):
  every count, the resume decision, progress, ETA and the final acceptance go through
  validate_receipts() over the preregistered 384 slots. A receipt counts as a formal score ONLY if it
  is bound (identity hash) to that slot's prompt_index/candidate_index/seed/MP3 sha/target/evaluator
  code/assets, its result_sha256 matches, status == complete (not_applicable / failed NEVER count),
  model+engine fingerprints match and are a single engine variant across the run, the score is a finite
  number in [0, 5] with invalid_score_count == 0, finish_reason == stop, 0 < generated_tokens < 1024,
  no input/output truncation, and the full-audio evidence is self-consistent. coverage_full == True
  requires all 384 valid; 384 not_applicable is 0/384.

This supervisor adds (no scoring logic): restart on worker crash, stall detection, attempt ledger,
ETA from valid receipts, progress JSON, and the final per-song projection to Q3O_RESULTS_B.jsonl/.csv.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import q3o_receipt_validation as rv  # noqa: E402

ALLOWED_ENGINE_VARIANTS = {"ROCM_PORTED_Q3O_SDPA_OFFLOAD_V1+HYBRID", "ROCM_PORTED_Q3O_SDPA_OFFLOAD_V1+HYBRID_DISK",
                           "ROCM_PORTED_Q3O_SDPA_RESIDENT_V1"}  # the collection check still requires exactly ONE per run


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


def build_registry_from_state(state: Path, manifest: Path) -> dict:
    """Preregistered slots: manifest rows (MP3 sha) + FLAC sha per song (frozen encoding.json, cross-checked
    against evaluation_inputs_B.jsonl) + protocol.json (config/asset_hashes/code_files -> receipt identity)."""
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
    return rv.build_registry(rows, flac_by_id, protocol, flac_by_slot)


def make_launcher(path: Path, scripts: Path, metrics_py: Path, key_py: Path, journal: Path, timeline: Path, budget: Path, env: dict):
    content = f"""#!/usr/bin/env bash
set -euo pipefail
unset LD_LIBRARY_PATH PYTHONHOME PYTHONPATH
export PYTHONPATH="{scripts}"
export FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE
export WSB_ROCM_TORCH_OVERRIDE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False
export Q3O_PLACEMENT_MODE={env['Q3O_PLACEMENT_MODE']}
export Q3O_RESERVE_GIB={env['Q3O_RESERVE_GIB']}
export Q3O_JOURNAL="{journal}"
export Q3O_TIMELINE="{timeline}"
export Q3O_MEMORY_BUDGET="{budget}"
export WSB_KEY_PYTHON="{key_py}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS={env.get('OMP_NUM_THREADS', '8')}
export MIOPEN_FIND_MODE={env.get('MIOPEN_FIND_MODE', 'FAST')}
export TORCH_BLAS_PREFER_HIPBLASLT=0
if [[ " $* " == *" --metric q3o "* ]]; then
  exec "{metrics_py}" "{scripts}/q3o_rocm_runner_v16q.py" worker "$@"
else
  exec "{metrics_py}" "$@"
fi
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content.encode("utf-8"))
    path.chmod(0o755)
    return path


def project_results(scores: Path, cov: dict, out_dir: Path, identity: dict):
    """Project VALID receipts only -> Q3O_RESULTS_B.jsonl (one row per valid slot) + failures + runtime CSV."""
    results, runtime, failures = [], [], []
    valid = cov["_rows"]
    for slot_id in sorted(valid, key=lambda s: (valid[s]["slot"]["prompt_index"], valid[s]["slot"]["candidate_index"])):
        rec, slot = valid[slot_id]["receipt"], valid[slot_id]["slot"]
        base = rv.project_row(rec, slot, identity)
        results.append(base)
        runtime.append({k: base[k] for k in ("slot_id", "prompt_index", "candidate_index", "seed", "language", "status", "score", "prompt_tokens",
                                              "generated_tokens", "input_samples", "feature_frames", "audio_seconds", "finish_reason",
                                              "inference_seconds", "memory_peak_gib", "engine_variant")})
    for rid in sorted(cov["invalid"]):
        rec = read_receipts(scores).get(rid) or {}
        res = rec.get("result") or {}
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
    ap.add_argument("--eval-root", required=True)
    ap.add_argument("--scripts", required=True)
    ap.add_argument("--state", required=True)
    ap.add_argument("--out", required=True, help="run output dir (ledger, progress, launcher)")
    ap.add_argument("--final-dir", required=True, help="where Q3O_RESULTS_B.* are projected")
    ap.add_argument("--manifest", required=True, help="scores/B/audio_manifest.jsonl (preregistered slots; drives identity checks)")
    ap.add_argument("--reserve-gib", type=float, default=8.0, help="the ONE reserve for the planner (8 -> 33/15, 12 -> 30/18)")
    ap.add_argument("--max-attempts", type=int, default=12)
    ap.add_argument("--stall-min", type=float, default=90.0, help="restart if no new valid receipt for this long")
    ap.add_argument("--attempt-timeout-h", type=float, default=48.0)
    a = ap.parse_args()
    eval_root, scripts, state, out, final_dir = (Path(x).resolve() for x in (a.eval_root, a.scripts, a.state, a.out, a.final_dir))
    manifest = Path(a.manifest).resolve()
    out.mkdir(parents=True, exist_ok=True)
    metrics_py = eval_root / ".venvs/metrics/bin/python"
    key_py = eval_root / ".venvs/key/bin/python"
    inp = state / "evaluation_inputs_B.jsonl"
    scores = state / "scores" / "B"
    env_q = {"Q3O_PLACEMENT_MODE": os.environ.get("Q3O_PLACEMENT_MODE", "auto"), "Q3O_RESERVE_GIB": f"{a.reserve_gib:g}"}
    launcher = make_launcher(out / "q3o_per_python.sh", scripts, metrics_py, key_py, out / "q3o_journal.jsonl",
                             out / "Q3O_MEMORY_TIMELINE.csv", out / "Q3O_MEMORY_BUDGET.json", {**os.environ, **env_q})
    registry = build_registry_from_state(state, manifest)
    assert len(registry) == rv.EXPECTED_SLOTS, len(registry)
    sha = lambda p: __import__("hashlib").sha256(Path(p).read_bytes()).hexdigest()  # noqa: E731
    identity = {"evaluator_id": "wsb_metrics-2026.09.09.2-rocm101-patched-v14",
                "evaluation_device": "AMD Radeon 8060S (gfx1151) WSL2 ROCm 10.1.0",
                "evaluator_root_sha": {p.name: sha(eval_root / p) for p in ("wsb_eval.py", "src/mot_infer/eval_worker.py", "vendor/wsb_q3o.py", "assets.lock.json")},
                "frozen_engine_v15_sha256": sha(scripts / "q3o_rocm_engine_v15.py"),
                "engine_v16q_sha256": sha(scripts / "q3o_rocm_engine_v16q.py"),
                "runner_sha256": sha(scripts / "q3o_rocm_runner_v16q.py"),
                "gfx1151_cast_fix_sha256": sha(scripts / "q3o_gfx1151_castfix.py"),
                "receipt_validation_sha256": sha(scripts / "q3o_receipt_validation.py"),
                "input_manifest_sha256": sha(inp), "audio_manifest_sha256": sha(manifest),
                "protocol_sha256": sha(scores / "protocol.json"),
                "decoding": {"greedy": True, "temperature": 0, "max_tokens": rv.MAX_TOKENS, "eos_token_id": 151645, "truncation": False},
                "dtype": "bfloat16", "attn": "sdpa", "routing": "STABLE_SORT_TOPK_LOWEST_INDEX_TIES",
                "placement_mode": env_q["Q3O_PLACEMENT_MODE"], "reserve_gib": a.reserve_gib,
                "allowed_engine_variants": sorted(ALLOWED_ENGINE_VARIANTS), "single_engine_variant_required": True,
                "platform_fixes": "gfx1151 dtype-cast kernels + unaligned sub-4-byte slice writes + MIOpen bf16 conv disabled (bit-exact self-test, fail-closed)",
                "retry_policy": {"max_attempts": a.max_attempts, "stall_min": a.stall_min, "attempt_timeout_h": a.attempt_timeout_h},
                "frozen_utc": utcnow()}
    (out / "RUN_IDENTITY.json").write_bytes(json.dumps(identity, indent=1).encode("utf-8"))
    (out / "SLOT_REGISTRY.json").write_bytes(json.dumps({k: {kk: vv for kk, vv in v.items()} for k, v in registry.items()}, indent=1).encode("utf-8"))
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
                "TRANSFORMERS_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false", "WSB_KEY_PYTHON": str(key_py), **env_q})
    for k in ("Q3O_JOURNAL", "Q3O_TIMELINE", "Q3O_MEMORY_BUDGET"):
        env.pop(k, None)
    cmd = [str(metrics_py), str(eval_root / "wsb_eval.py"), "score", "--input", str(inp), "--output", str(scores),
           "--mode", "shard", "--metrics", "q3o", "--eval-python", str(metrics_py), "--per-python", str(launcher)]
    log({"event": "supervisor_start", "cmd": cmd, "identity": identity})
    t_start = time.time()
    durations: list[float] = []

    def n_valid():
        c = rv.validate_receipts(read_receipts(scores), registry, ALLOWED_ENGINE_VARIANTS)
        return c["valid_complete"], c

    n0, cov0 = n_valid()
    log({"event": "resume_state", "valid_before": n0, "invalid": len(cov0["invalid"]), "missing": len(cov0["missing"])})
    attempt = 0
    for attempt in range(1, a.max_attempts + 1):
        n, cov = n_valid()
        if n >= rv.EXPECTED_SLOTS:
            break
        log({"event": "attempt_start", "attempt": attempt, "valid_before": n, "invalid_before": len(cov["invalid"])})
        logf = (out / f"score_B_q3o_attempt{attempt}.log").open("ab")
        p = subprocess.Popen(cmd, env=env, stdout=logf, stderr=subprocess.STDOUT, start_new_session=True)
        last_n, last_t = n, time.time()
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
            prog = {"ts": utcnow(), "attempt": attempt, "valid_complete": n, "valid_slots": n, "failed_or_invalid_receipts": failed,
                    "pending": rv.EXPECTED_SLOTS - n, "not_applicable_counted": False, "single_engine_fingerprint": cov["single_engine_fingerprint"],
                    "average_seconds_per_song": round(mean_s, 2) if mean_s else None,
                    "p50_seconds_per_song": round(sorted(durations)[len(durations) // 2], 2) if durations else None,
                    "p95_seconds_per_song": round(sorted(durations)[int(0.95 * (len(durations) - 1))], 2) if durations else None,
                    "estimated_remaining_hours": round(eta_h, 2) if eta_h else None,
                    "elapsed_hours": round((time.time() - t_start) / 3600, 2), "engine_identity": identity["evaluator_id"],
                    "placement_mode": identity["placement_mode"], "reserve_gib": identity["reserve_gib"], "stalled": stalled, "pid": p.pid}
            tmp = progress.with_suffix(".tmp"); tmp.write_bytes(json.dumps(prog, indent=1).encode("utf-8")); tmp.replace(progress)
            if stalled or timed_out:
                log({"event": "attempt_kill", "attempt": attempt, "reason": "stall" if stalled else "timeout", "valid": n})
                os.killpg(p.pid, signal.SIGTERM); time.sleep(20)
                try: os.killpg(p.pid, signal.SIGKILL)
                except ProcessLookupError: pass
                break
        try:
            p.wait(timeout=60)
        except subprocess.TimeoutExpired:
            pass
        logf.close()
        n, cov = n_valid()
        log({"event": "attempt_end", "attempt": attempt, "rc": p.returncode, "valid_after": n, "invalid_after": len(cov["invalid"])})
        if n >= rv.EXPECTED_SLOTS:
            break
        if p.returncode == 0 and n < rv.EXPECTED_SLOTS:
            break  # frozen worker returned 0 but coverage incomplete: nothing more will change
        time.sleep(10)
    n, cov = n_valid()
    results, failures = project_results(scores, cov, final_dir, identity)
    cov_out = {k: v for k, v in cov.items() if not k.startswith("_")}
    cov_out.update({"recorded_utc": utcnow(), "attempts": attempt, "total_wall_seconds": round(time.time() - t_start, 1),
                    "average_seconds_per_song": round(sum(durations) / len(durations), 2) if durations else None,
                    "unique_slots": len({r["slot_id"] for r in results}), "projected_rows": len(results),
                    "receipt_validation": "q3o_receipt_validation.validate_q3o_receipt (single predicate)", "registry_sha256": sha(out / "SLOT_REGISTRY.json")})
    (final_dir / "Q3O_COVERAGE.json").write_bytes(json.dumps(cov_out, indent=1).encode("utf-8"))
    log({"event": "supervisor_end", "coverage": {k: cov_out[k] for k in ("valid_complete", "coverage_full", "single_engine_fingerprint")}})
    print(json.dumps({k: cov_out[k] for k in ("valid_complete", "coverage_full", "single_engine_fingerprint", "engine_variants_seen")}), flush=True)
    return 0 if cov_out["coverage_full"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
