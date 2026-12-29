#!/usr/bin/env python3
"""Run the 93-slot A/R/B mechanism qualification matrix with independent
server processes, live identity validation, warmups and durable ledgers.

Raw outputs stay on the large local volume; small public projections are
written separately by the publish pipeline.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import soundfile as sf

Q = Path(__file__).resolve().parents[1]
EXPECTED = {
    "base_sha256": "1d55c42c1a9875c34f5d736e15078449992b044e807ce2a138e6cf289a1e59e9",
    "delta_sha256": "20a95c25c4d0ebdeea164661adcfb8a6677b2a0a208e58634aabedd40fd5086d",
    "vae_default_sha256": "807ce9d5149fa27c5ad3e6582058469852e908f6c5acc8c8aa338e7ab7751346",
    "vae_legacy_sha256": "b6d283628913bb41145ba99e2314eef613905ee95f690eb70e8212d5f4965044",
}


def active_vram_path():
    try:
        import torch
        p = torch.cuda.get_device_properties(0)
        bus = p.pci_bus_id
        domain = getattr(p, "pci_domain_id", 0)
        want = f"{domain:04x}:{bus:02x}:"
        for card in sorted(Path("/sys/class/drm").glob("card*/device")):
            try:
                target = os.path.basename(os.path.realpath(card))
                if target.lower().startswith(want):
                    f = card / "mem_info_vram_used"
                    if f.is_file():
                        return f
            except OSError:
                pass
    except Exception:
        pass
    paths = sorted(Path("/sys/class/drm").glob("card*/device/mem_info_vram_used"))
    return paths[0] if paths else None


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def append_jsonl(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n")
        f.flush()
        os.fsync(f.fileno())


def http_json(url: str, payload: dict | None = None, timeout: float = 60.0) -> tuple[int, dict]:
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(
        url, data=data, method="GET" if payload is None else "POST",
        headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        body = exc.read().decode(errors="replace")[:2000]
        return exc.code, {"http_error": body}


class VramSampler:
    def __init__(self):
        self.path = active_vram_path()
        self.peak = 0
        self.samples = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.is_set():
            if self.path is not None:
                try:
                    self.peak = max(self.peak, int(self.path.read_text()))
                except (OSError, ValueError):
                    pass
            self.samples += 1
            self._stop.wait(0.05)

    def start(self):
        self.peak = 0
        self.samples = 0
        self._stop.clear()
        self._thread.start()

    def stop(self) -> dict:
        self._stop.set()
        self._thread.join(timeout=2)
        return {"peak_vram_bytes": self.peak, "samples": self.samples,
                "available": self.path is not None}


def parse_prompt(path: Path) -> dict:
    if path.suffix == ".json":
        d = json.loads(path.read_text())
        return {"style": d["style"], "lyrics": d["lyrics"]}
    lines = path.read_text().splitlines()
    if not lines or not lines[0].startswith("STYLE:"):
        raise ValueError(f"bad prompt {path}")
    style = lines[0][len("STYLE:"):].strip()
    idx = next(i for i, x in enumerate(lines) if x.strip() == "LYRICS:")
    return {"style": style, "lyrics": "\n".join(lines[idx + 1:]).strip()}


def audio_info(path: Path) -> dict:
    info = sf.info(str(path))
    data, sr = sf.read(str(path), always_2d=True, dtype="float64")
    if sr != 48000 or data.shape[1] != 2:
        raise ValueError(f"audio must be 48 kHz stereo, got sr={sr} ch={data.shape[1]}")
    if not np.isfinite(data).all():
        raise ValueError("non-finite audio samples")
    mono = data.mean(axis=1)
    return {
        "sha256": sha256_file(path),
        "bytes": path.stat().st_size,
        "sample_rate": sr,
        "channels": int(data.shape[1]),
        "frames": int(data.shape[0]),
        "duration_s": round(data.shape[0] / sr, 6),
        "subtype": info.subtype,
        "format": info.format,
        "rms": round(float(np.sqrt(np.mean(mono * mono))), 8),
        "peak": round(float(np.max(np.abs(data))), 8),
        "clip_fraction": round(float(np.mean(np.abs(data) >= 0.999)), 10),
        "silence_fraction": round(float(np.mean(np.abs(mono) < 1e-4)), 8),
    }


def identity_checks(identity: dict, arm: str, vae_sha: str) -> list[str]:
    errors = []
    base_files = identity.get("base_model", {}).get("files", {})
    if base_files.get("model.safetensors", {}).get("sha256") != EXPECTED["base_sha256"]:
        errors.append("base_model_weight_sha_mismatch")
    vae_files = identity.get("vae", {}).get("weights", {})
    if vae_files.get("model.safetensors", {}).get("sha256") != vae_sha:
        errors.append("vae_weight_sha_mismatch")
    env = identity.get("execution_environment", {})
    qc = identity.get("int8_delta", {}).get("quant_config")
    delta_files = identity.get("int8_delta", {}).get("files", {})
    worker = (identity.get("worker_runtime") or {}).get("runtime") or {}
    if arm == "A":
        if env.get("SGLANG_YUE2_INT8") not in ("0", None):
            errors.append("arm_A_not_bf16")
        if qc is not None:
            errors.append("arm_A_delta_present")
        if worker.get("int8_enabled"):
            errors.append("arm_A_int8_enabled")
    else:
        if env.get("SGLANG_YUE2_INT8") != "1":
            errors.append("int8_not_enabled")
        if qc is None or delta_files.get("ar_int8.safetensors", {}).get("sha256") != EXPECTED["delta_sha256"]:
            errors.append("delta_sha_mismatch")
        if identity.get("server_args", {}).get("model_path_is_symlink") is not True:
            errors.append("int8_model_path_not_symlink")
        patch = worker.get("patch_info") or {}
        if patch.get("patched_modules") != 165:
            errors.append(f"patched_modules={patch.get('patched_modules')}")
        dispatch = worker.get("quant_dispatch") or {}
        if arm == "R":
            if env.get("SGLANG_YUE2_INT8_FUSED_QUANT") != "0":
                errors.append("R_fused_env_not_0")
            if dispatch.get("fused") is not False or dispatch.get("mode") != "reference":
                errors.append("R_dispatch_not_reference")
        if arm == "B":
            if env.get("SGLANG_YUE2_INT8_FUSED_QUANT") != "1":
                errors.append("B_fused_env_not_1")
            if dispatch.get("fused") is not True or dispatch.get("mode") != "fused":
                errors.append("B_dispatch_not_fused")
            syms = worker.get("extension_symbols") or {}
            if not (syms.get("linear") and syms.get("quantize_act_h128")):
                errors.append("B_extension_symbols_missing")
    return errors


def stop_process(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait(timeout=10)


def start_server(arm: str, vae_dir: Path, server_dir: Path, log_path: Path,
                 port: int, runtime_env: dict) -> tuple[subprocess.Popen, dict]:
    env = os.environ.copy()
    env.update(runtime_env)
    env.update({
        "PORT": str(port),
        "OUT_DIR": str(server_dir),
        "LOG": str(log_path),
        "SGLANG_YUE2_VAE_DIR": str(vae_dir),
        "SGLANG_YUE2_WORKER_IDENTITY_FILE": str(server_dir / f"worker_identity_{port}.json"),
        "MIOPEN_FIND_MODE": "FAST",
        "SGLANG_USE_ROCM_CUDNN_BENCHMARK": "0",
    })
    cmd = ["bash", str(Q / "scripts" / "serve_yue2_qual.sh"), arm]
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL, start_new_session=True)
    deadline = time.time() + 600
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited {proc.returncode}; see {log_path}")
        try:
            code, body = http_json(f"http://127.0.0.1:{port}/health", timeout=3)
            if code == 200 and body.get("status") == "ok":
                break
        except Exception:
            pass
        time.sleep(2)
    else:
        stop_process(proc)
        raise TimeoutError("server health timeout")
    # wait for worker identity file then fetch identity (first call hashes weights)
    id_path = server_dir / f"worker_identity_{port}.json"
    for _ in range(60):
        if id_path.is_file():
            break
        time.sleep(1)
    code, identity = http_json(f"http://127.0.0.1:{port}/v1/audio/identity", timeout=120)
    if code != 200:
        stop_process(proc)
        raise RuntimeError(f"identity failed: {code} {identity}")
    return proc, identity


def run_request(base_url: str, payload: dict, timeout: float, vram: VramSampler,
                log_path: Path, response_path: Path) -> dict:
    log_start = log_path.stat().st_size if log_path.exists() else 0
    vram.start()
    started_utc = utcnow()
    t0 = time.perf_counter()
    status, response = http_json(base_url + "/v1/audio/generations", payload, timeout=timeout)
    wall = time.perf_counter() - t0
    finished_utc = utcnow()
    vram_stats = vram.stop()
    log_end = log_path.stat().st_size if log_path.exists() else log_start
    response_path.parent.mkdir(parents=True, exist_ok=True)
    response_path.write_text(json.dumps(response, indent=2, ensure_ascii=False) + "\n")
    return {
        "http_status": status,
        "response": response,
        "client_wall_s": round(wall, 6),
        "started_utc": started_utc,
        "finished_utc": finished_utc,
        "peak_vram": vram_stats,
        "server_log_offset": log_start,
        "server_log_end_offset": log_end,
    }


def artifact_hashes(directory: Path) -> dict:
    out = {}
    if directory.is_dir():
        for p in sorted(directory.iterdir()):
            if p.is_file():
                out[p.name] = {"bytes": p.stat().st_size, "sha256": sha256_file(p)}
    return out


def slot_valid(run_dir: Path, arm: str, vae_sha: str) -> dict | None:
    meta_path = run_dir / "meta.json"
    if not meta_path.is_file():
        return None
    try:
        meta = json.loads(meta_path.read_text())
        if meta.get("status") != "success" or meta.get("arm") != arm:
            return None
        if identity_checks(meta.get("identity", {}), arm, vae_sha):
            return None
        audio_path = run_dir / "audio.wav"
        if not audio_path.is_file() or sha256_file(audio_path) != meta["audio"]["sha256"]:
            return None
        for name, ent in meta.get("artifacts", {}).items():
            p = run_dir / "artifacts" / name
            if not p.is_file() or p.stat().st_size != ent["bytes"] or sha256_file(p) != ent["sha256"]:
                return None
        return meta
    except Exception:
        return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state-root", type=Path, required=True)
    ap.add_argument("--port", type=int, default=30075)
    ap.add_argument("--timeout", type=float, default=2400)
    ap.add_argument("--warmups", type=int, default=2)
    ap.add_argument("--only-group", default="")
    ap.add_argument("--only-spec", default="")
    ap.add_argument("--vae-dir", type=Path, default=Path(os.environ.get("MODEL_ROOT", "models")) / "YuE2-Vae")
    ap.add_argument("--upstream-song", type=Path,
                    default=Path(os.environ.get("YUE2_UPSTREAM_SONG", "inputs/upstream_song.json")))
    ap.add_argument("--max-retries", type=int, default=2)
    ap.add_argument("--resume", action="store_true",
                    help="resume: skip hash-valid completed runs (default behavior; accepted by resume.sh)")
    args = ap.parse_args()

    protocol = json.loads((Q / "protocol" / "PREREGISTRATION.json").read_text())
    specs = {s["spec_id"]: s for s in protocol["mechanism_specs"]}
    slots = list(csv.DictReader((Q / "protocol" / "mechanism_slots.csv").open()))
    state = args.state_root
    state.mkdir(parents=True, exist_ok=True)
    ledger = state / "ledger"
    ledger.mkdir(exist_ok=True)
    lock_path = state / "gpu.lock"
    if lock_path.exists():
        try:
            old_pid = int(lock_path.read_text().strip())
            os.kill(old_pid, 0)
            raise SystemExit(f"GPU lock held by live pid {old_pid}")
        except (ValueError, ProcessLookupError, OSError):
            lock_path.unlink(missing_ok=True)
    lock_path.write_text(str(os.getpid()))
    vae_sha = EXPECTED["vae_default_sha256"] if args.vae_dir.name == "YuE2-Vae" else EXPECTED["vae_legacy_sha256"]
    runtime_env = dict(os.environ)
    base_url = f"http://127.0.0.1:{args.port}"
    groups = []
    for s in protocol["mechanism_specs"]:
        if s["group"] not in groups:
            groups.append(s["group"])
    if args.only_group:
        groups = [g for g in groups if g == args.only_group]
    order_plan = []
    try:
        for gi, group in enumerate(groups):
            group_specs = [s for s in protocol["mechanism_specs"] if s["group"] == group]
            if args.only_spec:
                group_specs = [s for s in group_specs if s["spec_id"] == args.only_spec]
            if not group_specs:
                continue
            arms = ["A", "R", "B"] if gi % 2 == 0 else ["B", "R", "A"]
            for ai, arm in enumerate(arms):
                pending = []
                for slot in slots:
                    if slot["arm"] != arm or slot["group"] != group:
                        continue
                    if args.only_spec and slot["spec_id"] != args.only_spec:
                        continue
                    spec = specs[slot["spec_id"]]
                    run_dir = state / "runs" / arm / slot["spec_id"]
                    if slot_valid(run_dir, arm, vae_sha):
                        continue
                    pending.append((slot, spec))
                if not pending:
                    continue
                tag = f"{group}_{arm}_{int(time.time())}"
                log_path = ledger / "server_logs" / f"{tag}.log"
                server_dir = state / "server" / tag
                log_path.parent.mkdir(parents=True, exist_ok=True)
                server_dir.mkdir(parents=True, exist_ok=True)
                order_plan.append({"group": group, "arm": arm, "order_index": ai})
                print(f"[start] group={group} arm={arm} pending={len(pending)}", flush=True)
                proc, identity = start_server(arm, args.vae_dir, server_dir, log_path,
                                              args.port, runtime_env)
                try:
                    errors = identity_checks(identity, arm, vae_sha)
                    if errors:
                        raise RuntimeError(f"identity validation failed: {errors}")
                    identity_digest = hashlib.sha256(
                        json.dumps(identity, sort_keys=True).encode()).hexdigest()
                    append_jsonl(ledger / "identities.jsonl", {
                        "recorded_utc": utcnow(), "group": group, "arm": arm,
                        "identity_digest": identity_digest, "identity": identity,
                        "validation": "PASS"})
                    # warmups: same shape/budgets as the first pending spec, 2 seeds
                    warm_spec = pending[0][1]
                    warm_prompt_path = (args.upstream_song if warm_spec["prompt_file"].startswith("restricted:")
                                        else Q / warm_spec["prompt_file"])
                    warm_prompt = parse_prompt(warm_prompt_path)
                    for wi in range(args.warmups):
                        wdir = state / "warmups" / arm / f"{group}_w{wi+1}"
                        wdir.mkdir(parents=True, exist_ok=True)
                        warts = wdir / "artifacts"
                        wpayload = {
                            "style": warm_prompt["style"], "lyrics": warm_prompt["lyrics"],
                            "cot": "full", "cfg_scale": 1.0, "abc": None,
                            "seed": 999001 + wi,
                            "ode_steps": warm_spec["ode_steps"],
                            "abc_max_tokens": warm_spec["abc_max_tokens"],
                            "semantic_max_tokens": warm_spec["semantic_max_tokens"],
                            "vae_core_frames": 1024, "vae_halo_frames": 16,
                            "output_path": str(wdir), "output_file_name": "audio.wav",
                            "artifacts_dir": str(warts),
                            "id": f"warmup_{group}_{arm}_{wi+1}",
                        }
                        t = run_request(base_url, wpayload, args.timeout, VramSampler(),
                                        log_path, wdir / "response.json")
                        wok = t["http_status"] == 200 and (wdir / "audio.wav").is_file()
                        append_jsonl(ledger / "warmups.jsonl", {
                            "timestamp_utc": utcnow(), "group": group, "arm": arm,
                            "warmup_index": wi + 1, "spec_shape": warm_spec["spec_id"],
                            "status": "success" if wok else "failed",
                            "http_status": t["http_status"],
                            "client_wall_s": t["client_wall_s"],
                            "response": t["response"],
                        })
                        print(f"  [warmup {wi+1}/{args.warmups}] {'ok' if wok else 'FAIL'} "
                              f"{t['client_wall_s']:.1f}s", flush=True)
                        if not wok:
                            raise RuntimeError("warmup failed; aborting server session")
                    for slot, spec in pending:
                        run_dir = state / "runs" / arm / slot["spec_id"]
                        if slot_valid(run_dir, arm, vae_sha):
                            continue
                        run_dir.mkdir(parents=True, exist_ok=True)
                        artifacts_dir = run_dir / "artifacts"
                        prompt_path = (args.upstream_song if spec["prompt_file"].startswith("restricted:")
                                       else Q / spec["prompt_file"])
                        prompt = parse_prompt(prompt_path)
                        payload = {
                            "style": prompt["style"], "lyrics": prompt["lyrics"],
                            "cot": "full", "cfg_scale": 1.0, "abc": None,
                            "seed": spec["seed"], "ode_steps": spec["ode_steps"],
                            "abc_max_tokens": spec["abc_max_tokens"],
                            "semantic_max_tokens": spec["semantic_max_tokens"],
                            "vae_core_frames": 1024, "vae_halo_frames": 16,
                            "output_path": str(run_dir), "output_file_name": "audio.wav",
                            "artifacts_dir": str(artifacts_dir),
                            "id": f"{arm}_{spec['spec_id']}",
                        }
                        ok = False
                        last_err = None
                        final = None
                        for attempt in range(args.max_retries + 1):
                            for p in (run_dir / "audio.wav",):
                                if p.exists():
                                    p.unlink()
                            t = run_request(base_url, payload, args.timeout, VramSampler(),
                                            log_path, run_dir / "response.json")
                            response = t["response"]
                            errs = []
                            if t["http_status"] != 200:
                                errs.append(f"http_{t['http_status']}")
                            if not (run_dir / "audio.wav").is_file():
                                errs.append("missing_audio")
                            try:
                                audio = audio_info(run_dir / "audio.wav") if not errs else None
                                if audio and audio["subtype"] != "FLOAT":
                                    errs.append(f"wav_subtype_{audio['subtype']}")
                            except Exception as exc:
                                audio = None
                                errs.append(f"audio_decode:{type(exc).__name__}")
                            arts = artifact_hashes(artifacts_dir)
                            required = {"latent.npy", "semantic.npy", "prefix.npy",
                                        "abc_tokens.npy", "plan.json", "request.json"}
                            if not required <= set(arts):
                                errs.append("missing_artifacts")
                            resp_ok = isinstance(response, dict)
                            timing = response.get("yue2_timing") if resp_ok else None
                            server_s = response.get("inference_time_s") if resp_ok else None
                            if not (isinstance(server_s, (int, float)) and server_s > 0 and np.isfinite(server_s)):
                                errs.append("bad_inference_time")
                            stage = response.get("yue2_stage_seconds") if resp_ok else {}
                            if not isinstance(stage, dict) or not (stage.get("yue2_nar_seconds") is not None):
                                errs.append("missing_stage_times")
                            runtime_resp = response.get("yue2_runtime_identity") if resp_ok else None
                            if not runtime_resp or runtime_resp.get("quant_dispatch") != (identity.get("worker_runtime") or {}).get("runtime", {}).get("quant_dispatch"):
                                errs.append("response_runtime_identity_mismatch")
                            eff = response.get("yue2_effective_request") if resp_ok else None
                            if not isinstance(eff, dict):
                                errs.append("missing_effective_request")
                            else:
                                if eff.get("cot") != "full" or eff.get("external_abc") is not False:
                                    errs.append("effective_request_protocol_mismatch")
                                if eff.get("cfg_scale") != 1.0:
                                    errs.append(f"effective_cfg_scale={eff.get('cfg_scale')}")
                                if eff.get("seed") != spec["seed"]:
                                    errs.append("effective_seed_mismatch")
                            attempt_rec = {
                                "timestamp_utc": utcnow(), "arm": arm, "spec_id": spec["spec_id"],
                                "group": group, "attempt": attempt + 1,
                                "status": "success" if not errs else "failed",
                                "errors": errs, "http_status": t["http_status"],
                                "client_wall_s": t["client_wall_s"],
                                "started_utc": t["started_utc"],
                                "finished_utc": t["finished_utc"],
                                "peak_vram": t["peak_vram"],
                                "server_log_offset": t["server_log_offset"],
                            }
                            append_jsonl(ledger / "attempts.jsonl", attempt_rec)
                            if not errs:
                                ok = True
                                final = (t, audio, arts)
                                break
                            last_err = errs
                            print(f"  [FAIL attempt {attempt+1}] {arm} {spec['spec_id']}: {errs}", flush=True)
                            time.sleep(3)
                        if not ok:
                            append_jsonl(ledger / "runs.jsonl", {
                                "arm": arm, "spec_id": spec["spec_id"], "group": group,
                                "status": "failed", "error": last_err})
                            continue
                        t, audio, arts = final
                        response = t["response"]
                        timing = response.get("yue2_timing") or {}
                        stage = response.get("yue2_stage_seconds") or {}
                        meta = {
                            "schema": "yue2-qual-mechanism-run/1",
                            "status": "success",
                            "arm": arm,
                            "spec_id": spec["spec_id"],
                            "group": group,
                            "spec": spec,
                            "attempts_used": attempt + 1,
                            "started_utc": t["started_utc"],
                            "finished_utc": t["finished_utc"],
                            "client_wall_s": t["client_wall_s"],
                            "server_inference_s": response.get("inference_time_s"),
                            "peak_memory_mb": response.get("peak_memory_mb"),
                            "yue2_timing": timing,
                            "yue2_stage_seconds": stage,
                            "vae_decode_seconds": response.get("yue2_vae_decode_seconds"),
                            "vae_write_seconds": response.get("yue2_vae_write_seconds"),
                            "wav_subtype": response.get("yue2_wav_subtype"),
                            "runtime_identity": response.get("yue2_runtime_identity"),
                            "identity": identity,
                            "identity_digest": identity_digest,
                            "peak_vram": t["peak_vram"],
                            "audio": audio,
                            "artifacts": arts,
                            "server_log_offset": t["server_log_offset"],
                            "server_log_end_offset": t["server_log_end_offset"],
                        }
                        # raw audio is stored as audio.wav by the server (FLOAT WAV)
                        atomic_json(run_dir / "meta.json", meta)
                        public = {k: v for k, v in meta.items() if k not in {"identity", "spec"}}
                        public["spec"] = {k: v for k, v in spec.items() if k in
                                          {"spec_id", "group", "language", "seed", "ode_steps",
                                           "abc_max_tokens", "semantic_max_tokens", "vae_core_frames",
                                           "vae_halo_frames"}}
                        append_jsonl(ledger / "runs.jsonl", public)
                        print(f"  [ok] {arm} {spec['spec_id']} {t['client_wall_s']:.1f}s "
                              f"audio={audio['duration_s']:.1f}s vae={stage.get('yue2_vae_decode_seconds')}", flush=True)
                finally:
                    stop_process(proc)
    finally:
        lock_path.unlink(missing_ok=True)
        atomic_json(ledger / "execution_order.json",
                    {"recorded_utc": utcnow(), "groups_order": order_plan})
    print("MECHANISM PASS/COMPLETE (see ledger for failures)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
