#!/usr/bin/env python3
"""Long-running full-campaign supervisor for YuE2 INT8 WSB qualification.

Responsibilities:
  * single-instance process lock + persistent runtime state/heartbeat
  * physical GPU mutex via lock file and one child server at a time
  * resumable, bounded-batch WSB generation (missing slots only)
  * incremental scoring when evaluator environments are ready (never blocks GPU)
  * serialized GitHub publishing with remote readback verification
  * live public progress / campaign state / failure ledger / recovery log

All host-specific paths come from environment variables. Public files written
by this script contain counts, statuses and sanitized reasons only.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import fcntl
import json
import math
import os
import re
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path

Q = Path(__file__).resolve().parents[1]
REPO = Q.parents[2]
BJ = timezone(timedelta(hours=8))
PLAN_TOTAL = 768
HISTORICAL_MIN = 10


def utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def bjnow() -> str:
    return datetime.now(BJ).strftime("%Y-%m-%d %H:%M:%S +08:00")


def read_json(path: Path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    out = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except Exception:
            continue
    return out


def atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    with tmp.open("rb") as f:
        os.fsync(f.fileno())
    tmp.replace(path)


def atomic_json(path: Path, value) -> None:
    atomic_write(path, json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True) + "\n")


def append_jsonl(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n")
        f.flush()
        os.fsync(f.fileno())


def sanitize(text: str, maxlen: int = 500) -> str:
    text = str(text)
    text = re.sub(r"https?://[^\s\"']+", "<url>", text)
    text = re.sub(r"gh[pousr]_[A-Za-z0-9_]+", "<token>", text)
    text = re.sub(r"/[A-Za-z0-9_.\-]+(?:/[A-Za-z0-9_.\-]+){1,}", "<path>", text)
    text = text.replace("\n", " ").strip()
    return text[:maxlen]


class Supervisor:
    def __init__(self, args):
        self.args = args
        self.state = Path(args.state_root).resolve()
        self.q = Q.resolve()
        self.repo = REPO.resolve()
        self.logs = self.state / "logs"
        self.locks = self.state / "locks"
        self.runtime = self.state / "runtime"
        for d in (self.logs, self.locks, self.runtime):
            d.mkdir(parents=True, exist_ok=True)
        self.wsb_state = self.state / "wsb"
        self.ledger = self.wsb_state / "ledger"
        self.model_root = Path(os.environ.get("MODEL_ROOT", str(self.state / "models")))
        self.int8_link_root = Path(os.environ.get("INT8_LINK_ROOT", str(self.state / "models_int8")))
        self.sglang_repo = Path(os.environ.get("SGLANG_REPO", str(self.state / "sglang-yue2")))
        self.flash_float_repo = Path(os.environ.get("FLASH_FLOAT_REPO", str(self.state / "flash-float")))
        self.torch_ext_dir = Path(os.environ.get("TORCH_EXTENSIONS_DIR", str(self.runtime / "torch_extensions")))
        self.eval_root = Path(os.environ.get("WSB_EVAL_ROOT", str(self.state / "wsb_eval_rocm")))
        self.wsb_manifest = Path(os.environ.get("WSB_MANIFEST",
                                                str(self.state / "inputs" / "reproduction_manifest.jsonl")))
        self.upstream_song = Path(os.environ.get("YUE2_UPSTREAM_SONG",
                                                 str(self.state / "inputs" / "upstream_song.json")))
        self.q3o_dir = Path(os.environ.get("Q3O_MODEL_DIR",
                                           str(self.model_root / "Qwen3-Omni-30B-A3B-Instruct")))
        self.q3o_expected_bytes = int(os.environ.get("Q3O_EXPECTED_BYTES", "70530503800"))
        self.batch_size = int(args.batch_size)
        self.target_arms = tuple(a.strip() for a in os.environ.get("YUE2_ARMS", "A,B").split(",") if a.strip())
        if not self.target_arms or any(a not in ("A", "B") for a in self.target_arms):
            raise ValueError(f"invalid YUE2_ARMS={self.target_arms!r}; expected subset of A,B")
        self.port = int(args.port)
        self.phase = "INIT"
        self.status = "RUNNING"
        self.current_task = "initializing"
        self.last_success_slot = None
        self.last_error = None
        self.last_recovery = None
        self.last_heartbeat = utcnow()
        self.started_utc = utcnow()
        self.stop_requested = False
        self.child: subprocess.Popen | None = None
        self.batches_done = 0
        self.last_publish_monotonic = 0.0
        self.last_scoring_attempt_monotonic = 0.0
        self.last_scoring_error = None
        self.last_publish_result = None
        self.slot_attempts: dict[str, int] = read_json(self.runtime / "slot_attempts.json", {}) or {}
        self.quarantined: dict[str, str] = read_json(self.runtime / "quarantined_slots.json", {}) or {}
        self.all_slots = list(csv.DictReader((self.q / "protocol" / "wsb_slots.csv").open()))
        historical = set()
        for r in read_jsonl(self.q / "evidence" / "generation" / "runs.jsonl"):
            if r.get("status") == "success" and r.get("slot_id"):
                historical.add(r["slot_id"])
        self.historical_slots = historical
        _completed = read_jsonl(self.ledger / "completed.jsonl")
        if _completed:
            _latest = max(_completed, key=lambda r: r.get("finished_utc") or "")
            self.last_success_slot = _latest.get("slot_id")
        self.lock_path = self.locks / "supervisor.lock"
        self._lf = None
        self._hb_thread = None
        self._hb_stop = threading.Event()

    # ----------------------------- lock & signals -----------------------------
    def gpu_lock_path(self) -> Path:
        return Path(os.environ.get("YUE2_GPU_LOCK", str(self.locks / "gpu_shared.lock")))

    @contextlib.contextmanager
    def hold_gpu_lock(self, name: str):
        path = self.gpu_lock_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        fh = path.open("w")
        acquired = False
        try:
            try:
                fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
                acquired = True
            except BlockingIOError:
                acquired = False
            if acquired:
                fh.write(f"{name} {os.getpid()}\n")
                fh.flush()
            yield acquired
        finally:
            if acquired:
                try:
                    fcntl.flock(fh, fcntl.LOCK_UN)
                except Exception:
                    pass
            fh.close()

    def acquire_lock(self) -> bool:
        self._lf = self.lock_path.open("w")
        try:
            fcntl.flock(self._lf, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return False
        self._lf.write(str(os.getpid()) + "\n")
        self._lf.flush()
        return True

    def release_lock(self) -> None:
        try:
            if self._lf:
                fcntl.flock(self._lf, fcntl.LOCK_UN)
                self._lf.close()
        except Exception:
            pass

    def install_signals(self) -> None:
        def handler(signum, _frame):
            self.stop_requested = True
            self.log_recovery(f"signal {signum} received; graceful stop requested")
            self.phase = "RECOVERING"
        for sig in (signal.SIGTERM, signal.SIGINT):
            try:
                signal.signal(sig, handler)
            except Exception:
                pass

    def start_heartbeat(self) -> None:
        def loop():
            while not self._hb_stop.wait(10):
                self.last_heartbeat = utcnow()
                try:
                    self.write_runtime_state()
                    if self.phase in {"RUNNING", "SCORING", "PUBLISHING"}:
                        self.write_live_progress()
                except Exception:
                    pass
        self._hb_thread = threading.Thread(target=loop, name="heartbeat", daemon=True)
        self._hb_thread.start()

    def write_runtime_state(self) -> None:
        payload = {
            "schema": "yue2-qual-supervisor-state/1",
            "pid": os.getpid(),
            "started_utc": self.started_utc,
            "heartbeat_utc": self.last_heartbeat,
            "phase": self.phase,
            "status": self.status,
            "current_task": self.current_task,
            "batches_done": self.batches_done,
            "last_success_slot": self.last_success_slot,
            "last_error": self.last_error,
            "last_recovery": self.last_recovery,
            "child_pid": self.child.pid if self.child and self.child.poll() is None else None,
        }
        atomic_json(self.runtime / "supervisor_state.json", payload)
        atomic_json(self.state / "supervisor_state.json", payload)

    def orphan_server_pids(self) -> list[int]:
        pids = []
        for entry in Path("/proc").iterdir():
            if not entry.name.isdigit():
                continue
            try:
                args = (entry / "cmdline").read_bytes().split(b"\0")
                argv = [a.decode(errors="replace") for a in args if a]
            except Exception:
                continue
            if not any("sglang_entry.py" in a for a in argv):
                continue
            if "--port" in argv:
                try:
                    p = argv[argv.index("--port") + 1]
                except Exception:
                    p = ""
                if p != str(self.port):
                    continue
            pids.append(int(entry.name))
        return pids

    def cleanup_orphan_servers(self) -> int:
        killed = 0
        for pid in self.orphan_server_pids():
            try:
                pgid = os.getpgid(pid)
            except Exception:
                pgid = pid
            try:
                os.killpg(pgid, signal.SIGTERM)
            except Exception:
                try:
                    os.kill(pid, signal.SIGTERM)
                except Exception:
                    pass
            killed += 1
        if killed:
            time.sleep(3)
            for pid in self.orphan_server_pids():
                try:
                    os.killpg(os.getpgid(pid), signal.SIGKILL)
                except Exception:
                    pass
        return killed

    def recover_orphans(self) -> None:
        # Remove only stale PID-style wsb lock whose owner is gone.
        lock = self.wsb_state / "gpu.lock"
        if lock.exists():
            try:
                pid = int(lock.read_text().strip())
                os.kill(pid, 0)
            except Exception:
                lock.unlink(missing_ok=True)
        n = self.cleanup_orphan_servers()
        if n:
            self.log_recovery(f"cleaned {n} orphan YuE2 server process(es) on port {self.port} before starting")

    # ----------------------------- ledgers / progress -----------------------------
    def local_completed_keys(self) -> set[tuple[str, str]]:
        keys = set()
        for r in read_jsonl(self.ledger / "completed.jsonl"):
            if r.get("status") == "success":
                keys.add((r.get("arm"), r.get("slot_id")))
        for arm in ("A", "B"):
            croot = self.wsb_state / "candidates" / arm
            if not croot.is_dir():
                continue
            for d in croot.iterdir():
                if not d.is_dir() or d.name.endswith(".partial"):
                    continue
                if (d / "result.json").is_file() and (d / "public_record.json").is_file():
                    keys.add((arm, d.name))
        return keys

    def focus_completed_keys(self) -> set[tuple[str, str]]:
        return {k for k in self.local_completed_keys() if k[0] in self.target_arms}

    def slot_valid_local(self, arm: str, slot_id: str) -> bool:
        d = self.wsb_state / "candidates" / arm / slot_id
        return (d / "result.json").is_file() and (d / "public_record.json").is_file()

    def missing_slots(self, include_quarantined: bool = False) -> list[dict]:
        done = self.local_completed_keys()
        pending = []
        for s in self.all_slots:
            arm, sid = s["arm"], s["slot_id"]
            if arm not in self.target_arms:
                continue
            if (arm, sid) in done or self.slot_valid_local(arm, sid):
                continue
            if not include_quarantined and sid in self.quarantined:
                continue
            pending.append(s)
        return pending

    def next_batch_slots(self, n: int) -> list[dict]:
        pending = self.missing_slots()
        if not pending:
            return []
        # Prefer slots beyond the historical public set first so coverage grows
        # immediately; regenerate historical slots afterwards with original
        # parameters/seeds because their local audio was not preserved.
        non_hist = [s for s in pending if s["slot_id"] not in self.historical_slots]
        hist = [s for s in pending if s["slot_id"] in self.historical_slots]
        ordered = non_hist + hist
        return ordered[:n]

    def scoring_counts(self) -> dict:
        asr = read_jsonl(self.q / "evidence" / "scoring" / "asr_repeats.jsonl")
        mres = read_jsonl(self.q / "evidence" / "scoring" / "metric_results.jsonl")
        cov = read_json(self.q / "evidence" / "scoring" / "coverage_summary.json", {}) or {}
        metrics = {"PER": 0, "SongBench": 0, "MuQ-MuLan": 0, "AllMusicCaps": 0, "Q3O": 0}
        for r in mres:
            if r.get("status") == "complete" and isinstance(r.get("value"), (int, float)):
                m = r.get("metric")
                if m in metrics:
                    metrics[m] += 1
        return {"asr_repeats": len(asr), "metrics": metrics,
                "metric_values_total": sum(metrics.values()),
                "coverage_summary": cov}

    def q3o_progress(self) -> dict:
        got = 0
        files = 0
        if self.q3o_dir.is_dir():
            for p in self.q3o_dir.rglob("*"):
                if p.is_file():
                    files += 1
                    try:
                        got += p.stat().st_size
                    except OSError:
                        pass
        pct = min(100.0, 100.0 * got / self.q3o_expected_bytes) if self.q3o_expected_bytes else 0.0
        return {"bytes": got, "expected_bytes": self.q3o_expected_bytes,
                "percent": round(pct, 2), "files": files, "complete": got >= self.q3o_expected_bytes}

    def gpu_status(self) -> str:
        try:
            p = subprocess.run(["rocm-smi", "--showuse", "--showmemuse"],
                               capture_output=True, text=True, timeout=6)
            use = re.search(r"GPU use \(%\):\s*(\d+)", p.stdout)
            mem = re.search(r"GPU Memory Allocated \(VRAM%\):\s*(\d+)", p.stdout)
            if use:
                return f"GPU0 use={use.group(1)}% vram={mem.group(1) if mem else '?'}%"
        except Exception:
            pass
        return "GPU status unavailable"

    def gpu_other_owner(self) -> bool:
        # Our own child may hold the GPU; otherwise detect a live YuE2 server.
        if self.child and self.child.poll() is None:
            return False
        try:
            p = subprocess.run(["pgrep", "-af", "sglang_entry.py serve"],
                               capture_output=True, text=True, timeout=5)
            return bool(p.stdout.strip())
        except Exception:
            return False

    def focus_scoring_progress(self) -> dict:
        focus = self.focus_completed_keys()
        need = ("PER", "SongBench", "MuQ-MuLan", "AllMusicCaps", "Q3O")
        done_by = {}
        for r in read_jsonl(self.q / "evidence" / "scoring" / "metric_results.jsonl"):
            if r.get("status") == "complete" and isinstance(r.get("value"), (int, float)):
                try:
                    k = (r.get("arm"), int(r.get("prompt_index", -1)), int(r.get("candidate_index", -1)))
                except Exception:
                    continue
                done_by.setdefault(k, set()).add(r.get("metric"))
        full = 0
        missing = []
        for arm, sid in sorted(focus):
            m = re.match(r"([AB])_p(\d+)_c(\d+)", sid)
            if not m:
                continue
            k = (arm, int(m.group(2)), int(m.group(3)))
            if all(x in done_by.get(k, set()) for x in need):
                full += 1
            else:
                missing.append(sid)
        return {"focus_candidates": len(focus), "focus_five_metric_complete": full,
                "missing": missing}

    def publish_status(self) -> dict:
        rv = read_json(self.state / "publisher" / "remote_verified.json", {}) or {}
        return rv

    def write_live_progress(self) -> None:
        done_all = self.local_completed_keys()
        done = self.focus_completed_keys()
        local_n = len(done_all)
        focus_n = len(done)
        target_planned = sum(1 for s in self.all_slots if s["arm"] in self.target_arms)
        focus_remaining = max(0, target_planned - focus_n)
        arm_a = sum(1 for a, _ in done if a == "A")
        arm_b = sum(1 for a, _ in done if a == "B")
        pairs = {}
        for a, sid in done_all:
            m = re.match(r"([AB])_p(\d+)_c(\d+)", sid)
            if m:
                pairs.setdefault((int(m.group(2)), int(m.group(3))), set()).add(a)
        pair_n = sum(1 for v in pairs.values() if v == {"A", "B"})
        pending = self.missing_slots()
        priority = self.next_batch_slots(1)
        next_slot = priority[0]["slot_id"] if priority else (pending[0]["slot_id"] if pending else "NONE")
        sc = self.scoring_counts()
        q3o = self.q3o_progress()
        rv = self.publish_status()
        idx = read_json(self.q / "evidence" / "shards" / "shard_index.json", {}) or {}
        remote_ids = set((idx.get("published_record_hashes") or {}).keys())
        if not remote_ids:
            remote_ids = set(idx.get("published_slot_ids") or [])
        local_ids = {f"{a}:{s}" for a, s in done_all}
        remote_n = len(remote_ids)
        pending_pub = len(local_ids - remote_ids)
        failures = read_jsonl(self.ledger / "failures.jsonl")
        last_fail = failures[-1] if failures else None
        wall = [float(r.get("client_wall_s") or 0) for r in read_jsonl(self.ledger / "completed.jsonl")
                if r.get("status") == "success" and r.get("arm") in self.target_arms and r.get("client_wall_s")]
        if not wall:
            wall = [float(r.get("client_wall_s") or 0) for r in read_jsonl(self.ledger / "completed.jsonl")
                    if r.get("status") == "success" and r.get("client_wall_s")]
        mean_s = sum(wall) / len(wall) if wall else 0.0
        remaining = focus_remaining
        eta_h = (remaining * mean_s / 3600.0) if mean_s else None
        gpu = self.gpu_status()
        now_bj = bjnow()
        state_payload = {
            "schema": "yue2-qual-campaign-state/1",
            "updated_utc": utcnow(),
            "beijing_time": now_bj,
            "phase": self.phase,
            "status": self.status,
            "current_task": self.current_task,
            "gpu": gpu,
            "supervisor_pid": os.getpid(),
            "supervisor_heartbeat_utc": self.last_heartbeat,
            "batches_done": self.batches_done,
            "generation": {
                "planned": PLAN_TOTAL, "focus_arms": list(self.target_arms),
                "focus_planned": target_planned, "focus_local_completed": focus_n,
                "focus_remaining": focus_remaining,
                "local_completed": local_n,
                "arm_A": sum(1 for a, _ in done_all if a == "A"),
                "arm_B": sum(1 for a, _ in done_all if a == "B"),
                "pairs_complete": pair_n,
                "remaining": remaining, "failed_slots": len(failures),
                "quarantined_slots": len(self.quarantined),
                "last_success_slot": self.last_success_slot,
                "next_slot": next_slot,
                "mean_client_wall_s": round(mean_s, 2),
                "eta_hours_generation_only": round(eta_h, 2) if eta_h is not None else None,
            },
            "publishing": {
                "local_completed_unique": local_n,
                "github_verified_unique": remote_n,
                "pending_publish": pending_pub,
                "last_verified_commit": rv.get("commit"),
                "last_verified_utc": rv.get("verified_utc"),
            },
            "scoring": {
                "asr_repeats_completed": sc["asr_repeats"],
                "asr_repeats_planned": 3072,
                "metrics": sc["metrics"],
                "metric_values_total": sc["metric_values_total"],
                "metric_values_planned": 3840,
                "focus_five_metric_complete": self.focus_scoring_progress()["focus_five_metric_complete"],
            },
            "q3o": {**q3o, "path_alias": "local-q3o-model-cache"},
            "last_failure": {
                "timestamp_utc": last_fail.get("timestamp_utc") or last_fail.get("timestamp"),
                "arm": last_fail.get("arm"), "slot_id": last_fail.get("slot_id"),
                "errors": sanitize(last_fail.get("errors") or last_fail.get("error") or ""),
            } if last_fail else None,
            "last_error": sanitize(self.last_error) if self.last_error else None,
            "last_recovery": sanitize(self.last_recovery) if self.last_recovery else None,
            "throughput": {
                "mean_client_wall_s_per_candidate": round(mean_s, 2),
                "candidates_per_hour": round(3600.0 / mean_s, 2) if mean_s else None,
            },
        }
        atomic_json(self.q / "CAMPAIGN_STATE.json", state_payload)
        atomic_json(self.q / "execution-v1.2" / "RUNTIME_STATE.json", {
            "schema": "yue2-qual-execution-v12-runtime/1",
            "updated_utc": utcnow(), "beijing_time": now_bj,
            "phase": self.phase, "status": self.status,
            "current_task": self.current_task, "generation": state_payload["generation"],
            "focus_arms": list(self.target_arms),
            "publishing": state_payload["publishing"], "scoring": state_payload["scoring"],
            "q3o": state_payload["q3o"], "gpu": gpu,
            "last_error": state_payload["last_error"],
            "last_recovery": state_payload["last_recovery"],
        })
        lines = [
            "# YuE2 INT8 1.2 — LIVE PROGRESS", "",
            f"- **北京时间**: {now_bj}",
            f"- **UTC**: {utcnow()}",
            f"- **状态**: `{self.status}` / 阶段 `{self.phase}`",
            f"- **当前任务**: {self.current_task}",
            f"- **GPU**: {gpu}",
            f"- **最后成功槽位**: `{self.last_success_slot or 'NONE'}`",
            f"- **下一槽位**: `{next_slot}`",
            f"- **当前聚焦实验臂**: `{','.join(self.target_arms)}`"
            + (" (INT8 H128 + fused HIP quant)" if self.target_arms == ("B",) else ""),
            f"- **聚焦生成完成（本地有效）**: {focus_n}/{target_planned}",
            f"- **聚焦生成剩余**: {focus_remaining}; 聚焦臂 A={arm_a}, B={arm_b}",
            f"- **全本地有效候选（含非聚焦保留）**: {local_n}/768 (A {sum(1 for a,_ in done_all if a=='A')}, B {sum(1 for a,_ in done_all if a=='B')})",
            f"- **配对完成**: {pair_n}/384",
            f"- **GitHub 已验证唯一记录**: {remote_n}/768",
            f"- **待发布**: {pending_pub}",
            f"- **失败记录**: {len(failures)}; 隔离槽位: {len(self.quarantined)}",
            f"- **原生 ASR 重复**: {sc['asr_repeats']}/3072",
            f"- **聚焦候选五项完整**: {self.focus_scoring_progress()['focus_five_metric_complete']}/{len(done)}",
            f"- **指标值**: {sc['metric_values_total']}/3840 "
            f"(PER {sc['metrics']['PER']}, SongBench {sc['metrics']['SongBench']}, "
            f"MuQ-MuLan {sc['metrics']['MuQ-MuLan']}, AllMusicCaps {sc['metrics']['AllMusicCaps']}, "
            f"Q3O {sc['metrics']['Q3O']})",
            f"- **Q3O 下载**: {q3o['bytes']/1e9:.2f}/{q3o['expected_bytes']/1e9:.2f} GB ({q3o['percent']}%)",
            f"- **实测吞吐**: {state_payload['throughput']['candidates_per_hour'] or 0} 首/小时 "
            f"(mean {round(mean_s, 1)} s/candidate)",
            f"- **剩余生成（聚焦臂）**: {remaining} 槽位; 仅生成 ETA: "
            f"{state_payload['generation']['eta_hours_generation_only']} 小时（不含评分/下载）",
            f"- **最近故障**: {state_payload['last_failure']['errors'] if state_payload['last_failure'] else 'NONE'}",
            f"- **最近自动修复**: {state_payload['last_recovery'] or 'NONE'}",
            "", "> 状态与心跳由 `scripts/full_campaign_supervisor.py` 自动刷新；"
                "缺失评分保持 PENDING，永不填零。", "",
        ]
        atomic_write(self.q / "LIVE_PROGRESS.md", "\n".join(lines))

    def log_failure(self, arm, slot_id, stage, reason, extra=None, recovery="PENDING"):
        rec = {
            "timestamp_utc": utcnow(), "beijing_time": bjnow(),
            "arm": arm, "slot_id": slot_id, "stage": stage,
            "reason": sanitize(reason, 300), "extra": sanitize(json.dumps(extra or {}, ensure_ascii=False), 400),
            "recovery_action": sanitize(recovery, 300), "recovery_status": "RECORDED",
        }
        append_jsonl(self.q / "FAILURE_LEDGER.jsonl", rec)
        append_jsonl(self.q / "execution-v1.2" / "FAILURE_LEDGER.jsonl", rec)
        self.last_error = rec["reason"]

    def log_recovery(self, message: str) -> None:
        msg = sanitize(message, 300)
        self.last_recovery = msg
        path = self.q / "RECOVERY_LOG.md"
        if not path.is_file():
            atomic_write(path, "# YuE2 INT8 1.2 — RECOVERY LOG\n\n")
        with path.open("a", encoding="utf-8") as f:
            f.write(f"- `{bjnow()}` — {msg}\n")
            f.flush(); os.fsync(f.fileno())
        with (self.q / "execution-v1.2" / "RECOVERY_LOG.md").open("a", encoding="utf-8") as f:
            f.write(f"- `{bjnow()}` — {msg}\n")

    # ----------------------------- generation -----------------------------
    def child_env(self) -> dict:
        env = os.environ.copy()
        env.update({
            "YUE2_QUAL_STATE": str(self.state),
            "MODEL_ROOT": str(self.model_root),
            "INT8_LINK_ROOT": str(self.int8_link_root),
            "SGLANG_REPO": str(self.sglang_repo),
            "FLASH_FLOAT_REPO": str(self.flash_float_repo),
            "TORCH_EXTENSIONS_DIR": str(self.torch_ext_dir),
            "WSB_EVAL_ROOT": str(self.eval_root),
            "WSB_MANIFEST": str(self.wsb_manifest),
            "YUE2_UPSTREAM_SONG": str(self.upstream_song),
            "PYTHONPATH": f"{self.sglang_repo / 'python'}:{self.flash_float_repo}" +
                          (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""),
        })
        return env

    def _child_worker(self, cmd, log_path, timeout_s):
        with log_path.open("ab") as lf:
            lf.write(f"\n=== supervisor batch start {utcnow()} ===\n".encode())
            lf.flush()
            p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT,
                                 stdin=subprocess.DEVNULL, start_new_session=True,
                                 env=self.child_env(), cwd=self.repo)
            self.child = p
            t0 = time.monotonic()
            rc = None
            while True:
                rc = p.poll()
                if rc is not None:
                    break
                if self.stop_requested:
                    self._terminate_child(p)
                    rc = p.wait(timeout=30)
                    break
                if time.monotonic() - t0 > timeout_s:
                    self._terminate_child(p)
                    rc = p.wait(timeout=30)
                    self.log_failure(None, None, "generation_watchdog", f"batch timeout after {timeout_s}s",
                                     recovery="terminated stalled batch process group")
                    break
                self.last_heartbeat = utcnow()
                time.sleep(1.0)
            self.child = None
            if self.stop_requested:
                self.cleanup_orphan_servers()
            return rc

    @staticmethod
    def _terminate_child(p: subprocess.Popen) -> None:
        try:
            os.killpg(p.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
        try:
            p.wait(timeout=15)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass

    def run_generation_batch(self, slots: list[dict]) -> bool | None:
        with self.hold_gpu_lock("wsb-generation-batch") as gpu_ok:
            if not gpu_ok:
                self.phase = "WAITING_FOR_GPU"
                self.status = "WAITING_FOR_GPU"
                self.current_task = "GPU lock held by another task; waiting"
                self.write_runtime_state()
                return None
            return self._run_generation_batch_locked(slots)

    def _run_generation_batch_locked(self, slots: list[dict]) -> bool:
        slot_file = self.runtime / f"batch_slots_{int(time.time())}.json"
        atomic_write(slot_file, json.dumps([s["slot_id"] for s in slots]) + "\n")
        log_path = self.logs / f"wsb_batch_{int(time.time())}.log"
        cmd = [
            sys.executable, str(self.q / "scripts" / "run_wsb_full.py"),
            "--state-root", str(self.wsb_state), "--port", str(self.port),
            "--vae-dir", str(self.model_root / "YuE2-Vae-legacy"),
            "--manifest", str(self.wsb_manifest),
            "--upstream-song", str(self.upstream_song),
            "--slot-list-file", str(slot_file),
        ]
        before = len(self.local_completed_keys())
        self.phase = "RUNNING"
        self.status = "RUNNING"
        self.current_task = "WSB generation batch: " + ",".join(s["slot_id"] for s in slots[:4]) + \
                            ("..." if len(slots) > 4 else "")
        self.write_runtime_state()
        self.write_live_progress()
        timeout_s = float(os.environ.get("YUE2_BATCH_TIMEOUT_S", str(8 * 3600)))
        rc = self._child_worker(cmd, log_path, timeout_s)
        after_keys = self.local_completed_keys()
        after = len(after_keys)
        added = after - before
        self.batches_done += 1
        # update last success
        completed = read_jsonl(self.ledger / "completed.jsonl")
        if completed:
            latest = max(completed, key=lambda r: r.get("finished_utc") or "")
            self.last_success_slot = latest.get("slot_id")
        for s in slots:
            if self.slot_valid_local(s["arm"], s["slot_id"]):
                self.slot_attempts.pop(s["slot_id"], None)
        if rc == 0 or added > 0:
            self.log_recovery(f"generation batch finished rc={rc}, +{added} slots, total={after}")
            self._write_slot_attempts()
            return added > 0
        # failure handling: retry/quarantine on repeated no-progress failures
        for s in slots:
            self.slot_attempts[s["slot_id"]] = int(self.slot_attempts.get(s["slot_id"], 0)) + 1
        first = slots[0]["slot_id"] if slots else None
        self.log_failure(slots[0]["arm"] if slots else None, first, "generation_batch",
                         f"batch exited rc={rc} with no progress",
                         extra={"slot_ids": [s["slot_id"] for s in slots]},
                         recovery="retrying same slots on same seeds/parameters")
        self._write_slot_attempts()
        if slots and int(self.slot_attempts.get(first, 0)) >= 3:
            self.quarantined[first] = f"rc={rc}; attempts={self.slot_attempts.get(first)}"
            atomic_json(self.runtime / "quarantined_slots.json", self.quarantined)
            self.log_recovery(f"quarantined slot {first} after repeated no-progress failures; continuing others")
        return False

    def _write_slot_attempts(self) -> None:
        atomic_json(self.runtime / "slot_attempts.json", self.slot_attempts)

    # ----------------------------- scoring -----------------------------
    def evaluator_ready(self) -> tuple[bool, str]:
        if not self.eval_root.is_dir():
            return False, "evaluator root missing"
        for role in ("metrics", "eval"):
            py = self.eval_root / ".venvs" / role / "bin" / "python"
            if not py.is_file():
                return False, f"evaluator venv missing: {role}"
        wsb_eval = self.eval_root / "wsb_eval.py"
        if not wsb_eval.is_file():
            return False, "wsb_eval.py missing"
        # asset presence check (cheap structural check)
        assets_manifest = self.eval_root / "assets.lock.json"
        if not assets_manifest.is_file():
            return False, "assets.lock.json missing"
        return True, "ready"

    def maybe_score(self, force: bool = False) -> None:
        done = len(self.focus_completed_keys())
        score_state = read_json(self.runtime / "scoring_state.json", {}) or {}
        if not force and done <= int(score_state.get("last_scored_candidates", 0)) and \
                not score_state.get("pending_retry", False):
            return
        ready, why = self.evaluator_ready()
        if not ready:
            self.last_scoring_error = why
            score_state.update({"updated_utc": utcnow(), "evaluator_ready": False,
                                "evaluator_reason": why, "last_scored_candidates": done,
                                "pending_retry": False})
            atomic_json(self.runtime / "scoring_state.json", score_state)
            return
        if self.last_scoring_attempt_monotonic and \
                (time.monotonic() - self.last_scoring_attempt_monotonic) < 900 and not force:
            return
        self.last_scoring_attempt_monotonic = time.monotonic()
        with self.hold_gpu_lock("incremental-scoring") as gpu_ok:
            if not gpu_ok:
                self.last_scoring_attempt_monotonic = 0.0
                score_state.update({"updated_utc": utcnow(), "evaluator_ready": True,
                                    "pending_retry": True, "reason": "gpu_lock_busy"})
                atomic_json(self.runtime / "scoring_state.json", score_state)
                return
            self._score_locked(done, score_state, metrics=os.environ.get("YUE2_SCORE_METRICS", "per,songbench,mulan,allmusiccaps"))

    def _score_locked(self, done: int, score_state: dict, metrics: str) -> None:
        self.phase = "SCORING"
        self.status = "SCORING"
        self.current_task = "incremental scoring of completed candidates"
        self.write_runtime_state()
        self.write_live_progress()
        arms = []
        for arm in ("A", "B"):
            if arm not in self.target_arms:
                continue
            croot = self.wsb_state / "candidates" / arm
            if croot.is_dir() and any(d.is_dir() and not d.name.endswith(".partial")
                                      and (d / "result.json").is_file() for d in croot.iterdir()):
                arms.append(arm)
        if not arms:
            return
        cmd = [sys.executable, str(self.q / "scripts" / "score_and_collect.py"),
               "--state-root", str(self.wsb_state), "--eval-root", str(self.eval_root),
               "--metrics", metrics, "--arms", ",".join(arms), "--merge-existing"]
        log_path = self.logs / f"scoring_{int(time.time())}.log"
        rc = None
        try:
            with log_path.open("ab") as lf:
                p = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT,
                                   timeout=float(os.environ.get("YUE2_SCORE_TIMEOUT_S", str(6 * 3600))),
                                   env=self.child_env(), cwd=self.repo)
                rc = p.returncode
        except Exception as exc:
            self.log_failure(None, None, "scoring", f"exception {type(exc).__name__}: {exc}",
                             recovery="will retry scoring after next batch")
            score_state.update({"updated_utc": utcnow(), "evaluator_ready": True,
                                "last_scored_candidates": int(score_state.get("last_scored_candidates", 0)),
                                "pending_retry": True})
            atomic_json(self.runtime / "scoring_state.json", score_state)
            return
        if rc == 0:
            self.log_recovery(f"incremental scoring rc=0 for {done} local candidates ({metrics})")
            score_state.update({"updated_utc": utcnow(), "evaluator_ready": True,
                                "evaluator_reason": "ready", "last_scored_candidates": done,
                                "pending_retry": False, "last_rc": rc, "last_metrics": metrics})
        else:
            self.log_failure(None, None, "scoring", f"score_and_collect rc={rc}",
                             recovery="preserved partial valid sub-results; will retry")
            score_state.update({"updated_utc": utcnow(), "evaluator_ready": True,
                                "last_scored_candidates": int(score_state.get("last_scored_candidates", 0)),
                                "pending_retry": True, "last_rc": rc, "last_metrics": metrics})
        atomic_json(self.runtime / "scoring_state.json", score_state)

    # ----------------------------- publishing -----------------------------
    def maybe_publish(self, force: bool = False) -> bool:
        st = read_json(self.state / "publisher" / "state.json", {}) or {}
        reqs = read_jsonl(self.ledger / "publish_requests.jsonl")
        pending_new = len(reqs) > int(st.get("consumed_requests", 0))
        rv = self.publish_status()
        local_n = len(self.local_completed_keys())
        pending_remote = local_n > int(rv.get("remote_unique", 0)) if rv else local_n > 0
        if not (force or pending_new or pending_remote):
            return True
        self.phase = "PUBLISHING"
        self.status = "PUBLISHING"
        self.current_task = "GitHub publish + remote readback verification"
        self.write_runtime_state()
        self.write_live_progress()
        cmd = [sys.executable, str(self.q / "scripts" / "publisher.py"),
               "--state-root", str(self.state), "--force"]
        try:
            p = subprocess.run(cmd, cwd=self.repo, env=self.child_env(),
                               capture_output=True, text=True, timeout=900)
            self.last_publish_monotonic = time.monotonic()
            out = (p.stdout or "").strip()
            self.last_publish_result = out[-1000:]
            if p.returncode == 0 and '"publish_failed"' not in out:
                self.log_recovery(f"published and read back verified; local={local_n} remote={int((self.publish_status() or {}).get('remote_unique', 0))}")
                return True
            self.log_failure(None, None, "publisher", f"publisher rc={p.returncode}: {(p.stderr or out)[-300:]}",
                             recovery="local outbox kept; retry on next cycle")
            return False
        except Exception as exc:
            self.last_publish_monotonic = time.monotonic()
            self.log_failure(None, None, "publisher", f"exception {type(exc).__name__}: {exc}",
                             recovery="local outbox kept; retry on next cycle")
            return False

    # ----------------------------- main loop -----------------------------
    def run(self) -> int:
        if not self.acquire_lock():
            print(json.dumps({"error": "another supervisor holds the lock"}))
            return 2
        self.install_signals()
        self.recover_orphans()
        self.start_heartbeat()
        self.log_recovery(f"supervisor started pid={os.getpid()}")
        self.write_runtime_state()
        self.write_live_progress()
        try:
            while not self.stop_requested:
                pending = self.missing_slots()
                if not pending:
                    focus_done = len(self.focus_completed_keys())
                    prog = self.focus_scoring_progress()
                    if prog["focus_five_metric_complete"] < focus_done:
                        self.phase = "SCORING"
                        self.status = "SCORING"
                        self.current_task = (
                            f"B generation complete; five-metric scoring "
                            f"{prog['focus_five_metric_complete']}/{focus_done} candidates complete")
                        self.write_runtime_state()
                        self.write_live_progress()
                        self.maybe_score(force=False)
                        self.maybe_publish(force=False)
                    else:
                        self.maybe_score(force=False)
                        ok_pub = self.maybe_publish(force=False)
                        rv = self.publish_status() or {}
                        if ok_pub and rv.get("pending_unique", 1) == 0 and rv.get("commit"):
                            self.phase = "COMPLETED"
                            self.status = "COMPLETED"
                            self.current_task = (
                                f"INT8 B generation + five-metric evaluation complete "
                                f"({focus_done}/{focus_done}); remote verified {rv.get('commit')}")
                        else:
                            self.phase = "PUBLISHING"
                            self.status = "PUBLISHING"
                            self.current_task = (
                                f"B scoring complete ({focus_done}/{focus_done}); "
                                f"awaiting remote publication verification")
                        self.write_runtime_state()
                        self.write_live_progress()
                    time.sleep(30)
                    if self.args.once:
                        break
                    continue
                if self.gpu_other_owner():
                    self.phase = "WAITING_FOR_GPU"
                    self.status = "WAITING_FOR_GPU"
                    self.current_task = "another live GPU server detected; waiting"
                    self.write_runtime_state()
                    self.write_live_progress()
                    time.sleep(15)
                    continue
                slots = self.next_batch_slots(self.batch_size)
                if not slots:
                    # remaining pending are all quarantined
                    self.phase = "EXTERNAL_BLOCKER"
                    self.status = "EXTERNAL_BLOCKER"
                    self.current_task = "all remaining slots quarantined; manual review required"
                    self.write_runtime_state()
                    self.write_live_progress()
                    time.sleep(60)
                    continue
                ok = self.run_generation_batch(slots)
                if ok is None:
                    time.sleep(10)
                    continue
                if self.stop_requested:
                    break
                self.maybe_publish(force=True)
                self.maybe_score(force=False)
                self.maybe_publish(force=True)
                self.write_live_progress()
                if self.args.once or (self.args.max_batches and self.batches_done >= self.args.max_batches):
                    break
                if not ok:
                    time.sleep(10)
            self.phase = "RECOVERING" if self.stop_requested else self.phase
            self.current_task = "supervisor exiting" if self.stop_requested else "supervisor idle"
            self.write_runtime_state()
            self.write_live_progress()
            return 0
        finally:
            self._hb_stop.set()
            self.release_lock()


def status_text(sup: Supervisor) -> str:
    cs = read_json(sup.q / "CAMPAIGN_STATE.json", {}) or {}
    rs = read_json(sup.runtime / "supervisor_state.json", {}) or {}
    alive = False
    pid = rs.get("pid")
    if pid:
        try:
            os.kill(int(pid), 0)
            stat = Path(f"/proc/{int(pid)}/stat").read_text().split()
            alive = len(stat) > 2 and stat[2] != "Z"
        except Exception:
            alive = False
    lines = [
        "=== YuE2 INT8 1.2 campaign status ===",
        f"supervisor: pid={pid} alive={alive} phase={rs.get('phase')} status={rs.get('status')}",
        f"heartbeat_utc={rs.get('heartbeat_utc')} current={rs.get('current_task')}",
        f"campaign_state={json.dumps(cs.get('generation', {}), ensure_ascii=False)}",
        f"publishing={json.dumps(cs.get('publishing', {}), ensure_ascii=False)}",
        f"scoring={json.dumps(cs.get('scoring', {}), ensure_ascii=False)}",
        f"q3o={json.dumps(cs.get('q3o', {}), ensure_ascii=False)}",
        f"gpu={cs.get('gpu')}",
        f"last_error={cs.get('last_error')} last_recovery={cs.get('last_recovery')}",
    ]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state-root", type=Path, default=Path(os.environ.get("YUE2_QUAL_STATE", "qualification-state")))
    ap.add_argument("--batch-size", type=int, default=int(os.environ.get("YUE2_BATCH_SIZE", "8")))
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", "30085")))
    ap.add_argument("--max-batches", type=int, default=0)
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--write-progress", action="store_true")
    args = ap.parse_args()
    sup = Supervisor(args)
    if args.status:
        print(status_text(sup))
        return 0
    if args.write_progress:
        sup.write_live_progress()
        print(status_text(sup))
        return 0
    return sup.run()


if __name__ == "__main__":
    raise SystemExit(main())
