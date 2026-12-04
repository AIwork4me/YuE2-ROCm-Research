#!/usr/bin/env python3
"""Resumable driver for one arm's full Q3O campaign (Mission M5).

Runs the frozen official evaluator CLI end-to-end for one arm:

    wsb_eval.py score --input <arm>/evaluation_inputs.jsonl \
        --per-results <arm>/scores/per_song.jsonl \
        --output <out> --metrics q3o --per-python <generated launcher>

The generated launcher makes the frozen `_worker --metric q3o` subprocess load
`scripts/q3o_rocm_engine.py`'s ROCm judge (see that file's header for exactly
what is and is not replaced). Everything else — input verification, MP3
encoding receipts, PER reuse + official selection, identity hashing, receipt
caching, per_song.jsonl, summary aggregation — is the frozen official code
path, resumed automatically: the official CLI only queues jobs whose receipts
are missing, and a crashed worker leaves no receipt for the in-flight song.

This driver adds campaign mechanics around it:
  * single-GPU lock (scripts/gpu_lock.py) held for the whole campaign;
  * a pre-seeded official audio cache (copies the arm's frozen additional/
    audio mp3+encoding receipts; the official code re-validates every hash);
  * append-only journal + progress snapshots;
  * stall detection (bounded by real per-song timing, not guesses) and
    bounded restarts with per-song attempt counting;
  * exact progress: which of the 192 selected songs are complete/failed.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
sys.path[:0] = [str(SCRIPTS)]

ARM_DIRS = {"A": "/data/yue2-runs/armA_wsb_full", "B": "/data/yue2-runs/armB_wsb_full"}


def jload(p: Path):
    return json.loads(Path(p).read_text())


def jlines(p: Path):
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]


class Journal:
    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = path.open("a", encoding="utf-8")

    def __call__(self, event: dict):
        rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **event}
        self._fh.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
        self._fh.flush()
        os.fsync(self._fh.fileno())

    def tail_events(self, n=1):
        try:
            lines = self.path.read_text().splitlines()
            return [json.loads(l) for l in lines[-n:]]
        except (OSError, ValueError):
            return []


def official_status(out: Path) -> dict:
    """Count real receipts the same way the official CLI will (read_cached)."""
    sys.path[:0] = [str(SCRIPTS)]
    rows = jlines(out / "audio_manifest.jsonl") if (out / "audio_manifest.jsonl").exists() else []
    done, failed, pending = [], [], []
    for r in rows:
        p = out / "receipts" / r["id"] / "q3o.json"
        try:
            doc = json.loads(p.read_text())
            status = doc.get("result", {}).get("status")
        except (OSError, ValueError):
            status = None
        if status in ("complete", "not_applicable"):
            done.append(r["id"])
        elif p.exists():
            failed.append(r["id"])
        else:
            pending.append(r["id"])
    return {"total": len(rows), "complete": done, "failed": failed, "pending": pending}


def seed_audio_cache(arm_dir: Path, out: Path, journal) -> None:
    """Copy the frozen additional/ audio cache so the official prepare_inputs
    skips re-encoding (it still verifies identity + sha256 per file)."""
    src = arm_dir / "additional/audio"
    dst = out / "audio"
    if not src.is_dir():
        return
    copied = 0
    for enc in src.glob("*/encoding.json"):
        ident = enc.parent.name
        d = dst / ident
        if (d / "encoding.json").exists() and (d / "audio.mp3").exists():
            continue
        d.mkdir(parents=True, exist_ok=True)
        shutil.copy2(enc, d / "encoding.json")
        mp3 = enc.parent / "audio.mp3"
        if mp3.is_file():
            shutil.copy2(mp3, d / "audio.mp3")
            copied += 1
    journal({"event": "audio_cache_seeded", "copied": copied})


def make_launcher(out: Path, workspace: Path, placement: str, journal_path: Path) -> Path:
    root = workspace / "benchmark/WildSongBench/wsb_metrics"
    venv = root / ".venvs/metrics/bin/python"
    launcher = out / "q3o_per_python"
    launcher.write_text(
        "#!/usr/bin/env bash\n"
        f"export PYTHONPATH={SCRIPTS}:$PYTHONPATH\n"
        "export FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE\n"
        "export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True\n"
        f"export Q3O_PLACEMENT_MODE={placement}\n"
        f"export Q3O_JOURNAL={journal_path}\n"
        f'exec "{venv}" "{SCRIPTS}/q3o_rocm_runner.py" worker "$@"\n'
    )
    launcher.chmod(0o755)
    return launcher


def run_campaign(args) -> int:
    arm = args.arm.upper()
    arm_dir = Path(args.arm_dir or ARM_DIRS[arm]).resolve()
    workspace = Path(args.workspace or os.environ.get("YUE2_WORKSPACE") or "/data/yue2").resolve()
    wsb = workspace / "benchmark/WildSongBench/wsb_metrics"
    eval_python = wsb / ".venvs/eval/bin/python"
    out = Path(args.output or f"/data/yue2-runs/q3o_48g/arm{arm}/additional_q3o").resolve()
    out.mkdir(parents=True, exist_ok=True)
    journal = Journal(out / "q3o_journal.jsonl")
    launcher = make_launcher(out, workspace, args.placement, out / "q3o_journal.jsonl")
    journal({"event": "campaign_start", "arm": arm, "arm_dir": str(arm_dir), "output": str(out), "placement": args.placement})

    seed_audio_cache(arm_dir, out, journal)

    cmd = [
        str(eval_python), str(wsb / "wsb_eval.py"), "score",
        "--input", str(arm_dir / "evaluation_inputs.jsonl"),
        "--per-results", str(arm_dir / "scores/per_song.jsonl"),
        "--output", str(out),
        "--metrics", "q3o",
        "--per-python", str(launcher),
    ]
    env = dict(
        os.environ,
        WSB_ROCM_TORCH_OVERRIDE="1",
        FLASH_ATTENTION_TRITON_AMD_ENABLE="TRUE",
        HF_HOME=str(workspace / "hf-cache"),
    )

    from gpu_lock import gpu_ownership

    attempt = 0
    rc = None
    with gpu_ownership(f"q3o48g-arm{arm}", wait_s=args.lock_wait):
        while attempt < args.max_restarts + 1:
            attempt += 1
            journal({"event": "official_score_attempt", "attempt": attempt, "cmd": cmd})
            t0 = time.time()
            proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            log = (out / "q3o_driver.log").open("a")
            stall_deadline = time.time() + args.stall_minutes * 60
            last_progress = time.time()
            import threading

            def pump():
                assert proc.stdout is not None
                for line in proc.stdout:
                    log.write(line)
                    log.flush()
                    if re.search(r"q3o \d+/\d+", line):
                        journal({"event": "worker_progress_line", "line": line.strip()[-200:]})

            reader = threading.Thread(target=pump, daemon=True)
            reader.start()
            while proc.poll() is None:
                time.sleep(20)
                # progress = any receipt mtime or new journal line
                newest = 0
                rec_dir = out / "receipts"
                if rec_dir.is_dir():
                    for d in rec_dir.iterdir():
                        f = d / "q3o.json"
                        if f.exists():
                            newest = max(newest, f.stat().st_mtime)
                jstat = out / "q3o_journal.jsonl"
                if jstat.exists():
                    newest = max(newest, jstat.stat().st_mtime)
                if newest > last_progress:
                    last_progress = newest
                    stall_deadline = time.time() + args.stall_minutes * 60
                if time.time() > stall_deadline:
                    journal({"event": "stall_detected", "no_progress_seconds": time.time() - last_progress})
                    proc.send_signal(signal.SIGINT)
                    time.sleep(30)
                    if proc.poll() is None:
                        proc.terminate()
                    break
            try:
                proc.wait(timeout=120)
            except subprocess.TimeoutExpired:
                proc.kill()
            rc = proc.returncode
            log.close()
            journal({"event": "official_score_exit", "attempt": attempt, "rc": rc, "wall": round(time.time() - t0, 1)})

            status = official_status(out)
            summary_path = out / "summary.json"
            complete = False
            if summary_path.exists():
                try:
                    complete = bool(jload(summary_path).get("complete"))
                except ValueError:
                    complete = False
            journal({
                "event": "progress", "attempt": attempt,
                "complete_n": len(status["complete"]), "failed_n": len(status["failed"]),
                "pending_n": len(status["pending"]), "summary_complete": complete,
            })
            (out / "q3o_progress.json").write_text(json.dumps({
                "attempt": attempt, "rc": rc, "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                **{k: (v if k in ("complete_n", "failed_n", "pending_n", "summary_complete") else len(v)) for k, v in status.items()},
                "complete_ids": status["complete"], "failed_ids": status["failed"], "pending_ids": status["pending"],
            }, indent=1))
            if complete or (not status["pending"] and not status["failed"]):
                journal({"event": "campaign_complete", "attempts": attempt})
                return 0
            if not status["pending"] and status["failed"]:
                # every song has a receipt but some failed: bounded retry means
                # failed receipts are re-queued by the official CLI automatically
                journal({"event": "all_receipts_present_but_failures", "failed": status["failed"][:20]})
                if attempt >= args.max_restarts + 1:
                    return 1
    journal({"event": "campaign_exhausted", "attempts": attempt})
    return 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm", choices=["A", "B", "a", "b"], required=True)
    ap.add_argument("--arm-dir")
    ap.add_argument("--workspace")
    ap.add_argument("--output")
    ap.add_argument("--placement", choices=["layered", "hybrid"], default="hybrid")
    ap.add_argument("--max-restarts", type=int, default=8)
    ap.add_argument("--stall-minutes", type=int, default=45)
    ap.add_argument("--lock-wait", type=float, default=3600)
    args = ap.parse_args()
    return run_campaign(args)


if __name__ == "__main__":
    raise SystemExit(main())
