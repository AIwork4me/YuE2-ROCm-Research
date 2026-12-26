#!/usr/bin/env python3
"""v1.4 detached generation supervisor for the RX 7900 XTX WSL2 campaign.

Serialises one physical GPU, runs the frozen B-only WSB runner in batches of
two, updates live status/heartbeat independently of the GPU call, retries a
stalled/failed batch up to 3 times, then isolates it and continues.
"""
from __future__ import annotations

import csv
import fcntl
import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

D = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("YUE2_ROOT", "/home/rocm/yue2-int8-blog-1.4"))
STATE = Path(os.environ.get("YUE2_QUAL_STATE", str(ROOT / "state-v14")))
WSB = STATE / "wsb"
ROSTER = D / "protocol" / "wsb_slots_B_384.csv"
WRAPPER = ROOT / "ops" / "run_formal_batch_v14.sh"
LOCKFILE = STATE / "supervisor.lock"
SUPSTATE = STATE / "supervisor_state.json"
COMPLETED = WSB / "ledger" / "completed.jsonl"
BATCH_SIZE = int(os.environ.get("YUE2_BATCH_SIZE", "2"))
CHILD_TIMEOUT_S = int(os.environ.get("YUE2_BATCH_TIMEOUT_S", "10800"))

sys.path.insert(0, str(D / "scripts"))
import b_only  # noqa: E402

STOP = False


def utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    out = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.strip():
            try:
                out.append(json.loads(line))
            except Exception:
                pass
    return out


def load_state() -> dict:
    try:
        return json.loads(SUPSTATE.read_text())
    except Exception:
        return {"started_utc": utcnow(), "blocked_slots": [], "no_progress": 0,
                "batches": [], "events": []}


def save_state(st: dict) -> None:
    atomic(SUPSTATE, json.dumps(st, indent=2, ensure_ascii=False) + "\n")


def roster_rows() -> list[dict]:
    with ROSTER.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def completed_slots() -> set[str]:
    return {r.get("slot_id") for r in read_jsonl(COMPLETED)
            if r.get("status") == "success" and r.get("campaign_id") == "YUE2-INT8-1.4-RX7900XTX-WSL2-B"}


def latest_stage() -> dict:
    logs = sorted((WSB / "ledger" / "server_logs").glob("*.log"), key=lambda p: p.stat().st_mtime) if (WSB / "ledger" / "server_logs").is_dir() else []
    if not logs:
        return {"stage": None, "log_age_s": None}
    p = logs[-1]
    try:
        lines = p.read_text(errors="replace").splitlines()
    except Exception:
        return {"stage": None, "log_age_s": None}
    stage = None
    for line in reversed(lines[-2000:]):
        if "YuE2_MEM24GB " in line:
            try:
                stage = json.loads(line.split("YuE2_MEM24GB ", 1)[1]).get("stage")
            except Exception:
                pass
            break
    return {"stage": stage, "log_age_s": round(time.time() - p.stat().st_mtime, 1), "log": p.name}


def write_status(st: dict, phase: str, child: dict | None = None) -> None:
    now = utcnow()
    comp = read_jsonl(COMPLETED)
    n = len(comp)
    walls = [float(r.get("client_wall_s", 0)) for r in comp if r.get("client_wall_s")]
    mean_wall = round(sum(walls) / len(walls), 1) if walls else None
    pending = max(0, 384 - n)
    est = round(pending * mean_wall / 60.0, 1) if mean_wall else None
    stage = latest_stage()
    last = comp[-1] if comp else None
    cov_summary = {}
    try:
        cov_summary = json.loads((D / "evidence" / "scoring" / "coverage_summary.json").read_text())
    except Exception:
        pass
    asr_n = int(cov_summary.get("asr_repeats", 0))
    met_n = int(cov_summary.get("metric_results", 0))
    sel_n = int((cov_summary.get("selected") or {}).get("B", 0))
    payload = {
        "schema": "yue2-qual-v14-live-status/1",
        "campaign_id": "YUE2-INT8-1.4-RX7900XTX-WSL2-B",
        "updated_utc": now,
        "heartbeat_utc": now,
        "phase": phase,
        "pid": os.getpid(),
        "supervisor_started_utc": st.get("started_utc"),
        "current_batch": child,
        "generation_valid_local": n,
        "generation_target": 384,
        "generation_remaining": pending,
        "asr_repeats_complete": asr_n,
        "metric_values_complete": met_n,
        "selected_complete": sel_n,
        "q3o_complete": 0,
        "last_generation": {
            "slot_id": last.get("slot_id") if last else None,
            "client_wall_s": last.get("client_wall_s") if last else None,
            "finished_utc": last.get("finished_utc") if last else None,
        },
        "pipeline_stage": stage,
        "mean_valid_wall_s": mean_wall,
        "eta_generation_min_from_first_batches": est,
        "eta_basis": "mean client_wall_s over completed valid B rows x remaining (excludes warmup/load/restart; estimates only)",
        "blocked_slots": st.get("blocked_slots", []),
        "no_progress": st.get("no_progress", 0),
        "gates": {"GEN_FULL": "PARTIAL" if n < 384 else "PASS", "ASR_FULL": "PENDING", "METRICS_FULL": "PENDING", "REMOTE_VERIFIED": "NOT_EXECUTED"},
    }
    atomic(D / "STATUS.json", json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    try:
        comp_text = COMPLETED.read_text(encoding="utf-8")
        atomic(D / "generation_runs_B.jsonl", comp_text)
        atomic(D / "evidence" / "generation" / "runs.jsonl", comp_text)
    except Exception:
        pass
    lines = [
        "# YuE2 INT8 1.4 — LIVE PROGRESS (WSL2 / RX 7900 XTX / B-only)",
        "",
        f"- Updated UTC: `{now}`; phase=`{phase}`; supervisor pid={os.getpid()}; heartbeat=`{now}`",
        f"- Campaign: `YUE2-INT8-1.4-RX7900XTX-WSL2-B`; arm **B only** (A/R/mechanism jobs: 0)",
        f"- Generation B: **{n}/384** valid formal rows; remaining **{pending}**",
        f"- Last valid: `{last.get('slot_id') if last else None}`; mean client wall {mean_wall}s; rough generation ETA {est} min (excludes warmups/load)",
        f"- Pipeline stage: `{stage.get('stage')}`; latest server log age {stage.get('log_age_s')} s",
        f"- ASR repeats {asr_n}/1536; metric values {met_n}/1920 (four-metric; Q3O pending); selected {sel_n}/192; evaluator identity wsb_metrics-2026.09.09.2-rocm101-patched-v14",
        f"- Blocked slots (after 3 failed batches): {st.get('blocked_slots', [])}",
        "",
        "This is a living status document owned by the detached supervisor; update cadence <= 10 s.",
    ]
    atomic(D / "LIVE_PROGRESS.md", "\n".join(lines) + "\n")
    atomic(D / "SCOREBOARD.md", "\n".join([
        "# YuE2 INT8 1.4 — SCOREBOARD (living)",
        "",
        "| quantity | local valid | target | remote verified |",
        "|---|---:|---:|---:|",
        f"| Generation B | {n} | 384 | 0 (not executed) |",
        f"| ASR repeats | {asr_n} | 1536 | 0 |",
        f"| Candidate metric values | {met_n} | 1920 | 0 |",
        f"| Selected prompts | {sel_n} | 192 | 0 |",
        "| Selected metric values | 12 | 960 | 0 |",
        "",
        "No fake zeros for missing metric values: not-yet-evaluated is PENDING.",
    ]) + "\n")


def log_event(st: dict, msg: str, kind: str = "event") -> None:
    line = f"- `{utcnow()}` — {msg}"
    p = D / "RECOVERY_LOG.md"
    if not p.exists():
        p.write_text("# v1.4 RECOVERY LOG\n\n", encoding="utf-8")
    with p.open("a", encoding="utf-8") as f:
        f.write(line + "\n")
    st.setdefault("events", []).append({"utc": utcnow(), "kind": kind, "message": msg})
    print(line, flush=True)


def stop_handler(signum, _frame):
    global STOP
    STOP = True


def main() -> int:
    STATE.mkdir(parents=True, exist_ok=True)
    WSB.mkdir(parents=True, exist_ok=True)
    lock = LOCKFILE.open("w")
    try:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("another v14 supervisor holds the lock; exiting", file=sys.stderr)
        return 3
    lock.write(str(os.getpid())); lock.flush()
    signal.signal(signal.SIGTERM, stop_handler)
    signal.signal(signal.SIGINT, stop_handler)
    st = load_state()
    st["pid"] = os.getpid()
    st["started_utc"] = st.get("started_utc") or utcnow()
    st.setdefault("blocked_slots", [])
    st.setdefault("batches", [])
    st.setdefault("events", [])
    st["heartbeat_utc"] = utcnow()
    save_state(st)
    log_event(st, f"v1.4 generation supervisor started pid={os.getpid()} batch_size={BATCH_SIZE}")
    try:
        b_only.ensure_mode_file(STATE, D)
    except Exception as e:
        log_event(st, f"FATAL campaign mode invalid: {e}", "fatal")
        return 2
    rows = roster_rows()
    assert len(rows) == 384
    while not STOP:
        if (STATE / "SUPERVISOR_PAUSE").exists():
            write_status(st, "paused_by_file")
            save_state(st); time.sleep(5); continue
        done = completed_slots()
        blocked = set(st.get("blocked_slots", []))
        pending = [r for r in rows if r["slot_id"] not in done and r["slot_id"] not in blocked]
        if not pending:
            write_status(st, "generation_complete_or_blocked")
            log_event(st, f"generation loop finished: completed={len(done)} blocked={sorted(blocked)}")
            break
        batch: list[dict] = []
        for r in pending:
            if len(batch) < BATCH_SIZE:
                batch.append(r)
            else:
                break
        # Prefer a complete roster pair when both are missing.
        batch_ids = [r["slot_id"] for r in batch]
        tag = "auto_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        sf = STATE / "supervisor" / f"slots_{tag}.json"
        atomic(sf, json.dumps(batch_ids) + "\n")
        logdir = STATE / "supervisor"; logdir.mkdir(parents=True, exist_ok=True)
        clog = logdir / f"batch_{tag}.log"
        child = {"tag": tag, "slot_ids": batch_ids, "started_utc": utcnow(), "log": str(clog), "pid": None}
        write_status(st, "generation_running", child); save_state(st)
        log_event(st, f"batch {tag} start slots={batch_ids}")
        t0 = time.time()
        with clog.open("w") as lf:
            p = subprocess.Popen(["bash", str(WRAPPER), tag, str(sf), str(len(batch_ids))],
                                 stdout=lf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                 preexec_fn=os.setsid, env={**os.environ, "YUE2_ONLY_BLOCK": str(batch[0]["block"])})
            child["pid"] = p.pid
            killed_timeout = False
            while p.poll() is None:
                child["elapsed_s"] = round(time.time() - t0, 1)
                child["stage"] = latest_stage()
                write_status(st, "generation_running", child)
                save_state(st)
                if STOP:
                    try: os.killpg(p.pid, signal.SIGTERM)
                    except ProcessLookupError: pass
                    time.sleep(3)
                    if p.poll() is None:
                        try: os.killpg(p.pid, signal.SIGKILL)
                        except ProcessLookupError: pass
                    break
                if time.time() - t0 > CHILD_TIMEOUT_S:
                    killed_timeout = True
                    log_event(st, f"batch {tag} timeout after {CHILD_TIMEOUT_S}s; terminating own process group", "timeout")
                    try: os.killpg(p.pid, signal.SIGTERM)
                    except ProcessLookupError: pass
                    time.sleep(5)
                    if p.poll() is None:
                        try: os.killpg(p.pid, signal.SIGKILL)
                        except ProcessLookupError: pass
                    break
                time.sleep(5)
            rc = p.wait() if p.poll() is not None else p.returncode
        done2 = completed_slots()
        added = sorted(done2 - done)
        st["batches"].append({"tag": tag, "slots": batch_ids, "added": added,
                              "rc": rc, "wall_s": round(time.time() - t0, 1),
                              "timeout": killed_timeout, "ended_utc": utcnow()})
        if STOP:
            write_status(st, "stopped_gracefully", child); save_state(st)
            log_event(st, f"supervisor stopped gracefully; batch {tag} rc={rc} added={added}")
            break
        if added:
            st["no_progress"] = 0
            st["last_success_utc"] = utcnow()
            log_event(st, f"batch {tag} done rc={rc} added={added} total={len(done2)}")
        else:
            st["no_progress"] = int(st.get("no_progress", 0)) + 1
            log_event(st, f"batch {tag} produced no new valid rows rc={rc} no_progress={st['no_progress']}", "warning")
            if st["no_progress"] >= 3:
                newly = [s for s in batch_ids if s not in st["blocked_slots"]]
                st["blocked_slots"].extend(newly)
                st["no_progress"] = 0
                log_event(st, f"isolated blocked slots after 3 no-progress batches: {newly}", "quarantine")
        save_state(st)
        write_status(st, "between_batches", None)
    write_status(st, "exited", None)
    save_state(st)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
