#!/usr/bin/env python3
"""Build evaluator inputs, run frozen wsb_eval, project scores and fail loud.

The orchestration continues independent arms/metrics after a failure, retains
valid partial sub-results, writes every failure to a durable ledger, and
returns non-zero if any requested scoring work failed or remained incomplete.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

Q = Path(__file__).resolve().parents[1]
ALL_METRICS = ("per", "songbench", "mulan", "allmusiccaps", "q3o")


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_jsonl(path: Path):
    if not path.is_file():
        return []
    out = []
    for ln, line in enumerate(path.read_text().splitlines(), 1):
        if line.strip():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{ln}: invalid JSON: {exc}") from exc
    return out


def finite(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def metric_ok(metrics: dict, name: str) -> tuple[bool, str]:
    if name not in metrics:
        return False, "missing_metric_key"
    v = metrics[name]
    if not isinstance(v, dict):
        return False, "metric_not_object"
    if v.get("status") != "complete":
        return False, f"status_{v.get('status')}"
    if name == "per":
        if not (finite(v.get("per")) and isinstance(v.get("edits"), int)
                and isinstance(v.get("reference_phonemes"), int)
                and v["reference_phonemes"] > 0):
            return False, "invalid_per_value"
        reps = v.get("asr_repeats") or []
        if len(reps) != 4 or sorted(int(r.get("repeat", -1)) for r in reps) != [0, 1, 2, 3]:
            return False, "per_repeats_incomplete"
        if any(r.get("status") not in (None, "complete") for r in reps):
            return False, "per_repeat_failed"
    elif name == "songbench":
        val = (v.get("scores") or {}).get("Global Avg")
        if val is None:
            val = v.get("songbench", {}).get("Global Avg")
        if not finite(val) or not (0.0 <= float(val) <= 10.0):
            return False, "invalid_songbench_value"
    elif name in ("mulan", "allmusiccaps"):
        val = (v.get("scores") or {}).get(name)
        if not finite(val) or not (-1.000001 <= float(val) <= 1.000001):
            return False, f"invalid_{name}_value"
    elif name == "q3o":
        val = (v.get("scores") or {}).get("q3o")
        if not finite(val) or not (0.0 <= float(val) <= 5.0):
            return False, "invalid_q3o_value_0_5"
    return True, ""


def append_failure(path: Path, item: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n")
        f.flush()
        os.fsync(f.fileno())


def atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    with tmp.open("rb") as f:
        os.fsync(f.fileno())
    tmp.replace(path)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state-root", type=Path, required=True)
    ap.add_argument("--scores-root", type=Path, default=None)
    ap.add_argument("--eval-root", type=Path,
                    default=Path(os.environ.get("WSB_EVAL_ROOT", "evaluator/wsb_eval_rocm")))
    ap.add_argument("--metrics", default="per,songbench,mulan,allmusiccaps")
    ap.add_argument("--arms", default="A,B")
    ap.add_argument("--mode", default="shard")
    ap.add_argument("--per-python", type=Path, default=None)
    ap.add_argument("--eval-python", type=Path, default=None)
    ap.add_argument("--timeout", type=float, default=4 * 3600)
    ap.add_argument("--no-collect", action="store_true")
    args = ap.parse_args()
    state = args.state_root
    scores_root = args.scores_root or (state / "scores")
    scores_root.mkdir(parents=True, exist_ok=True)
    eval_root = args.eval_root
    metrics_py = args.per_python or (eval_root / ".venvs/metrics/bin/python")
    eval_py = args.eval_python or (eval_root / ".venvs/eval/bin/python")
    requested = tuple(x.strip() for x in args.metrics.split(",") if x.strip())
    bad_metrics = [m for m in requested if m not in ALL_METRICS]
    if not requested or bad_metrics:
        raise SystemExit(f"invalid metrics {args.metrics!r}")
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    if any(a not in ("A", "B") for a in arms) or len(arms) != len(set(arms)):
        raise SystemExit(f"invalid arms {args.arms!r}")
    run_id = f"{int(time.time())}-{os.getpid()}"
    failures: list[dict] = []
    history_path = scores_root / "scoring_failures.jsonl"

    def fail(arm: str | None, stage: str, reason: str, **extra) -> None:
        rec = {"run_id": run_id, "timestamp_utc": utcnow(), "arm": arm,
               "stage": stage, "reason": reason, **extra}
        failures.append(rec)
        append_failure(history_path, rec)
        print(f"[SCORING FAILURE] arm={arm} stage={stage} reason={reason} {extra}", flush=True)

    if not arms:
        fail(None, "args", "no_arms")
        atomic_text(scores_root / "run_failures.jsonl", "")
        return 1
    try:
        for arm in arms:
            inp = state / f"evaluation_inputs_{arm}.jsonl"
            adapter_root = state / "eval_views" / arm if arm == "B" else None
            adapter_manifest = state / "eval_views" / f"adapter_manifests_{arm}.jsonl" if arm == "B" else None
            cmd = [sys.executable, str(Q / "scripts" / "build_eval_inputs.py"),
                   "--state-root", str(state), "--arm", arm, "--out", str(inp)]
            if adapter_root:
                cmd += ["--adapter-root", str(adapter_root),
                        "--adapter-manifests", str(adapter_manifest)]
            try:
                out = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
                print(out.stdout.strip() or out.stderr[-1000:], flush=True)
            except Exception as exc:
                fail(arm, "build_inputs", f"exception:{type(exc).__name__}",
                     detail=str(exc)[-500:])
                continue
            if out.returncode != 0:
                fail(arm, "build_inputs", "nonzero_exit", returncode=out.returncode,
                     detail=(out.stderr or out.stdout)[-1000:])
                continue
            try:
                expected_rows = read_jsonl(inp)
            except Exception as exc:
                fail(arm, "build_inputs", f"invalid_input_jsonl:{type(exc).__name__}",
                     detail=str(exc)[-500:])
                continue
            if not expected_rows:
                fail(arm, "build_inputs", "no_completed_candidates")
                continue
            expected_keys = {(int(r["prompt_index"]), int(r["candidate_index"])): r
                             for r in expected_rows}
            if len(expected_keys) != len(expected_rows):
                fail(arm, "build_inputs", "duplicate_input_key")
                continue
            out_dir = scores_root / arm
            out_dir.mkdir(parents=True, exist_ok=True)
            per_song = out_dir / "per_song.jsonl"
            started = time.time()
            env = os.environ.copy()
            env.update({
                "WSB_ROCM_TORCH_OVERRIDE": "1",
                "FLASH_ATTENTION_TRITON_AMD_ENABLE": "TRUE",
                "HF_HUB_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1",
                "TOKENIZERS_PARALLELISM": "false",
            })
            if arm == "B":
                env["HF_HOME"] = str(state / "scores_cache_hf")
            cmd = [str(metrics_py), str(eval_root / "wsb_eval.py"), "score",
                   "--input", str(inp), "--output", str(out_dir),
                   "--mode", args.mode, "--metrics", ",".join(requested),
                   "--eval-python", str(eval_py), "--per-python", str(metrics_py)]
            log = scores_root / f"score_{arm}.log"
            log_before = log.stat().st_size if log.is_file() else 0
            rc = None
            try:
                with log.open("ab") as f:
                    p = subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT,
                                       timeout=args.timeout)
                rc = p.returncode
                print(f"arm {arm}: wsb_eval exit {rc} (log {log})", flush=True)
            except subprocess.TimeoutExpired:
                fail(arm, "wsb_eval", "timeout", timeout_s=args.timeout)
                continue
            except Exception as exc:
                fail(arm, "wsb_eval", f"exception:{type(exc).__name__}", detail=str(exc)[-500:])
                continue
            if rc != 0:
                tail = log.read_text(errors="replace")[-1500:] if log.is_file() else ""
                fail(arm, "wsb_eval", "nonzero_exit", returncode=rc, log_tail=tail)
            # Validate expected output regardless of rc; valid sub-results stay usable.
            if not per_song.is_file() or per_song.stat().st_size == 0:
                fail(arm, "validate_output", "missing_or_empty_per_song")
                continue
            if per_song.stat().st_mtime < started - 2.0:
                fail(arm, "validate_output", "stale_per_song_cache",
                     mtime=per_song.stat().st_mtime, started=started)
                continue
            # An evaluator may legitimately emit no stdout when every row is a
            # verified frozen cache hit; empty or missing output *tables* are
            # already rejected above. A zero/empty file is never accepted.
            try:
                rows = read_jsonl(per_song)
            except Exception as exc:
                fail(arm, "validate_output", f"invalid_per_song_json:{type(exc).__name__}",
                     detail=str(exc)[-500:])
                continue
            seen = {}
            for idx, row in enumerate(rows, 1):
                try:
                    key = (int(row["prompt_index"]), int(row["candidate_index"]))
                    seed = int(row["seed"])
                except Exception:
                    fail(arm, "validate_output", f"bad_row_key:row_{idx}")
                    continue
                if key in seen:
                    fail(arm, "validate_output", "duplicate_row", prompt_index=key[0],
                         candidate_index=key[1])
                    continue
                seen[key] = row
                expected = expected_keys.get(key)
                if expected is None:
                    fail(arm, "validate_output", "unknown_candidate_row",
                         prompt_index=key[0], candidate_index=key[1])
                    continue
                if seed != int(expected["seed"]):
                    fail(arm, "validate_output", "seed_mismatch", prompt_index=key[0],
                         candidate_index=key[1], got=seed, expected=int(expected["seed"]))
                if row.get("audio_sha256") != expected.get("audio_flac_sha256") and \
                        not isinstance(row.get("audio_sha256"), str):
                    fail(arm, "validate_output", "missing_audio_hash",
                         prompt_index=key[0], candidate_index=key[1])
                metrics = row.get("metrics") or {}
                for m in requested:
                    ok, why = metric_ok(metrics, m)
                    if not ok:
                        fail(arm, "validate_output", f"metric_incomplete:{m}:{why}",
                             prompt_index=key[0], candidate_index=key[1],
                             status=(metrics.get(m) or {}).get("status")
                             if isinstance(metrics.get(m), dict) else None)
            missing = sorted(set(expected_keys) - set(seen))
            if missing:
                fail(arm, "validate_output", "count_insufficient",
                     expected=len(expected_keys), got=len(seen),
                     missing=[list(x) for x in missing[:20]])
    finally:
        # Current-run failure view used by collect_scores; full history kept separately.
        atomic_text(scores_root / "run_failures.jsonl",
                    "".join(json.dumps(x, ensure_ascii=False, sort_keys=True) + "\n"
                            for x in failures))
    if not args.no_collect:
        cmd = [sys.executable, str(Q / "scripts" / "collect_scores.py"),
               "--state-root", str(state), "--scores-root", str(scores_root),
               "--out-root", str(Q / "evidence/scoring"),
               "--run-failures", str(scores_root / "run_failures.jsonl")]
        p = subprocess.run(cmd)
        if p.returncode != 0:
            fail(None, "collect_scores", "nonzero_exit", returncode=p.returncode)
    if failures:
        print(f"PARTIAL/FAILED: {len(failures)} scoring failure(s) recorded", flush=True)
        return 1
    print("SCORING COMPLETE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
