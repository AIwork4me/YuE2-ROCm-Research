#!/usr/bin/env python3
"""Build evaluator inputs, run frozen wsb_eval, project scores and fail loud.

Supports the four metrics directly in one frozen-evaluator call and an
optional separate Q3O pass using the ROCm Q3O launcher. Every failure is
recorded; valid partial sub-results are preserved but the process returns
non-zero unless every requested metric is complete for every input candidate.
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
D_REL = os.environ.get("YUE2_CAMPAIGN_REL", "execution-v1.2/int8-only")
IS_V12 = D_REL == "execution-v1.2/int8-only"
sys.path.insert(0, str(Q / "scripts"))
import b_only  # noqa: E402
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
        if (v.get("q3o") or {}).get("invalid_score_count", 0) != 0:
            return False, "q3o_invalid_subscore_count"
        if any(r.get("finish_reason") == "length" for r in (v.get("raw_decode") or [])):
            return False, "q3o_truncated_decode"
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


def make_q3o_launcher(state: Path, eval_root: Path) -> Path:
    launcher = state / "q3o_per_python.sh"
    metrics_py = eval_root / ".venvs/metrics/bin/python"
    key_py = eval_root / ".venvs/key/bin/python"
    content = f"""#!/usr/bin/env bash
set -euo pipefail
Q={str(Q)!r}
PY={str(metrics_py)!r}
unset LD_LIBRARY_PATH PYTHONHOME
export PYTHONPATH="$Q/scripts"
export FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE
export WSB_ROCM_TORCH_OVERRIDE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export Q3O_PLACEMENT_MODE=${{Q3O_PLACEMENT_MODE:-hybrid}}
export Q3O_RESERVE_GIB=${{Q3O_RESERVE_GIB:-4.5}}
export WSB_KEY_PYTHON={str(key_py)!r}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1
if [[ " $* " == *" --metric q3o "* ]]; then
  exec "$PY" "$Q/scripts/q3o_rocm_runner.py" worker "$@"
else
  exec "$PY" "$@"
fi
"""
    atomic_text(launcher, content)
    launcher.chmod(0o755)
    return launcher


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state-root", type=Path, required=True)
    ap.add_argument("--scores-root", type=Path, default=None)
    ap.add_argument("--q3o-root", type=Path, default=None,
                    help="separate output root for Q3O pass (default: <scores-root>/q3o_runs)")
    ap.add_argument("--eval-root", type=Path,
                    default=Path(os.environ.get("WSB_EVAL_ROOT", "evaluator/wsb_eval_rocm")))
    ap.add_argument("--metrics", default="per,songbench,mulan,allmusiccaps,q3o")
    ap.add_argument("--arms", default="B")
    ap.add_argument("--mode-file", type=Path, default=None)
    ap.add_argument("--mode", default="shard")
    ap.add_argument("--per-python", type=Path, default=None)
    ap.add_argument("--eval-python", type=Path, default=None)
    ap.add_argument("--timeout", type=float, default=12 * 3600)
    ap.add_argument("--no-collect", action="store_true")
    ap.add_argument("--merge-existing", action="store_true",
                    help="retain existing public scoring rows for candidates absent from local state")
    args = ap.parse_args()
    state = args.state_root
    scores_root = args.scores_root or (state / "scores")
    q3o_root = args.q3o_root or (scores_root / "q3o_runs")
    scores_root.mkdir(parents=True, exist_ok=True)
    eval_root = args.eval_root
    metrics_py = args.per_python or (eval_root / ".venvs/metrics/bin/python")
    eval_py = args.eval_python or (eval_root / ".venvs/eval/bin/python")
    requested = tuple(x.strip() for x in args.metrics.split(",") if x.strip())
    bad_metrics = [m for m in requested if m not in ALL_METRICS]
    if not requested or bad_metrics:
        raise SystemExit(f"invalid metrics {args.metrics!r}")
    requested = tuple(dict.fromkeys(requested))
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    if any(a not in ("A", "B") for a in arms) or len(arms) != len(set(arms)):
        raise SystemExit(f"invalid arms {args.arms!r}")
    # Persistent B-only campaign mode. When present (all production runs), it
    # overrides any stale --arms/env and rejects A or non-five-metric paths.
    mode_candidate = args.mode_file or (
        Path(os.environ["YUE2_CAMPAIGN_MODE_FILE"]) if os.environ.get("YUE2_CAMPAIGN_MODE_FILE")
        else (state / "campaign_mode.json" if (state / "campaign_mode.json").is_file() else None))
    if mode_candidate is not None:
        mode_file, mode = b_only.ensure_mode_file(state, Q, explicit=Path(mode_candidate))
        b_only.enforce_environment(mode_file, state)
        if arms != ["B"]:
            raise SystemExit(f"B-only campaign mode forbids scoring arms={arms!r}; allowed ['B']")
        if set(requested) - set(b_only.METRICS):
            raise SystemExit(f"B-only campaign mode forbids metrics={requested!r}")
        arms = ["B"]
    main_metrics = tuple(m for m in requested if m != "q3o")
    q3o_separate = ("q3o" in requested) and bool(main_metrics)
    if not main_metrics:
        main_metrics = ("q3o",)  # Q3O-only invocation writes directly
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
    q3o_launcher = make_q3o_launcher(state, eval_root) if "q3o" in requested else None

    def validate_output(arm, per_song, expected_keys, metric_list, stage, tag):
        if not per_song.is_file() or per_song.stat().st_size == 0:
            fail(arm, stage, "missing_or_empty_per_song")
            return None
        try:
            rows = read_jsonl(per_song)
        except Exception as exc:
            fail(arm, stage, f"invalid_per_song_json:{type(exc).__name__}",
                 detail=str(exc)[-500:])
            return None
        seen = {}
        for idx, row in enumerate(rows, 1):
            try:
                key = (int(row["prompt_index"]), int(row["candidate_index"]))
                seed = int(row["seed"])
            except Exception:
                fail(arm, stage, f"bad_row_key:row_{idx}")
                continue
            if key in seen:
                fail(arm, stage, "duplicate_row", prompt_index=key[0], candidate_index=key[1])
                continue
            seen[key] = row
            expected = expected_keys.get(key)
            if expected is None:
                fail(arm, stage, "unknown_candidate_row", prompt_index=key[0],
                     candidate_index=key[1])
                continue
            if seed != int(expected["seed"]):
                fail(arm, stage, "seed_mismatch", prompt_index=key[0],
                     candidate_index=key[1], got=seed, expected=int(expected["seed"]))
            if not isinstance(row.get("audio_sha256"), str):
                fail(arm, stage, "missing_audio_hash", prompt_index=key[0],
                     candidate_index=key[1])
            metrics = row.get("metrics") or {}
            for m in metric_list:
                ok, why = metric_ok(metrics, m)
                if not ok:
                    fail(arm, stage, f"metric_incomplete:{m}:{why}",
                         prompt_index=key[0], candidate_index=key[1],
                         status=(metrics.get(m) or {}).get("status")
                         if isinstance(metrics.get(m), dict) else None)
        missing = sorted(set(expected_keys) - set(seen))
        if missing:
            fail(arm, stage, "count_insufficient", expected=len(expected_keys),
                 got=len(seen), missing=[list(x) for x in missing[:20]])
        return seen if len(seen) == len(expected_keys) else None

    def run_group(arm, inp, out_dir, metric_list, worker_python, stage, tag, expected_keys):
        out_dir.mkdir(parents=True, exist_ok=True)
        per_song = out_dir / "per_song.jsonl"
        started = time.time()
        env = os.environ.copy()
        for _k in ("LD_LIBRARY_PATH", "PYTHONHOME", "ROCK_HOME", "ROCM_PATH"):
            env.pop(_k, None)
        env.update({
            "PYTHONPATH": str(Q / "scripts"),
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
               "--mode", args.mode, "--metrics", ",".join(metric_list),
               "--eval-python", str(eval_py), "--per-python", str(worker_python)]
        log = scores_root / f"score_{arm}{tag}.log"
        rc = None
        try:
            with log.open("ab") as f:
                p = subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT,
                                   timeout=args.timeout)
            rc = p.returncode
            print(f"arm {arm} {stage}: wsb_eval exit {rc} (log {log})", flush=True)
        except subprocess.TimeoutExpired:
            fail(arm, stage, "timeout", timeout_s=args.timeout)
            return None
        except Exception as exc:
            fail(arm, stage, f"exception:{type(exc).__name__}", detail=str(exc)[-500:])
            return None
        if rc != 0:
            tail = log.read_text(errors="replace")[-1500:] if log.is_file() else ""
            fail(arm, stage, "nonzero_exit", returncode=rc, log_tail=tail)
        if not per_song.is_file() or per_song.stat().st_size == 0:
            fail(arm, stage, "missing_or_empty_per_song")
            return None
        if per_song.stat().st_mtime < started - 2.0:
            fail(arm, stage, "stale_per_song_cache",
                 mtime=per_song.stat().st_mtime, started=started)
            return None
        # Empty stdout is allowed for verified cache hits; empty/missing tables
        # are never accepted.
        return validate_output(arm, per_song, expected_keys, metric_list, stage, tag)

    try:
        for arm in arms:
            if mode_candidate is not None and arm != "B":
                fail(arm, "mode", "A_not_allowed_in_b_only")
                continue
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
            worker_python = q3o_launcher if (main_metrics == ("q3o",) and q3o_launcher) else metrics_py
            tag = "" if main_metrics != ("q3o",) else "_q3o"
            main_seen = run_group(arm, inp, out_dir, main_metrics, worker_python,
                                  "wsb_eval", tag, expected_keys)
            if not main_seen:
                continue
            if q3o_separate:
                qdir = q3o_root / arm
                qseen = run_group(arm, inp, qdir, ("q3o",), q3o_launcher,
                                  "wsb_eval_q3o", "_q3o", expected_keys)
                if not qseen:
                    continue
                # Merge official Q3O receipts and metric payloads into main table.
                per_song = out_dir / "per_song.jsonl"
                merged = []
                for key in sorted(main_seen):
                    row = main_seen[key]
                    qrow = qseen.get(key)
                    if qrow and isinstance(qrow.get("metrics"), dict) and "q3o" in qrow["metrics"]:
                        row.setdefault("metrics", {})["q3o"] = qrow["metrics"]["q3o"]
                    merged.append(row)
                atomic_text(per_song, "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n"
                                               for r in merged))
                for row in merged:
                    ident = row.get("id")
                    src = qdir / "receipts" / ident / "q3o.json"
                    if ident and src.is_file():
                        dst = out_dir / "receipts" / ident / "q3o.json"
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        dst.write_bytes(src.read_bytes())
                # Also validate merged 5-metric rows.
                seen_after = validate_output(arm, per_song, expected_keys, requested,
                                             "validate_merged", "_merged")
                if not seen_after:
                    continue
    finally:
        atomic_text(scores_root / "run_failures.jsonl",
                    "".join(json.dumps(x, ensure_ascii=False, sort_keys=True) + "\n"
                            for x in failures))
    if not args.no_collect:
        out_root = Q / "evidence" / "scoring"
        cmd = [sys.executable, str(Q / "scripts" / "collect_scores.py"),
               "--state-root", str(state), "--scores-root", str(scores_root),
               "--out-root", str(out_root),
               "--run-failures", str(scores_root / "run_failures.jsonl"),
               "--evaluator-id", "wsb_metrics-2026.09.09.2-rocm101-patched-v14",
               "--config-id", "qualification-v1.4"]
        if args.merge_existing:
            cmd.append("--merge-existing")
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
