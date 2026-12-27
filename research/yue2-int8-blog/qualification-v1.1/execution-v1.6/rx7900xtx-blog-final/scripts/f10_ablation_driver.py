#!/usr/bin/env python3
"""F10 R/B performance ablation driver (v1.5, RX 7900 XTX / WSL2 / ROCm 10.1.0).

Reads E/analysis/f10/slot_plan.json (frozen preregistered block-interleaved design)
and runs it with a fresh server process per session (one arm per process).

Run inside the v15 GPU lock after sourcing the ROCm 10.1 runtime + env_v14.sh:
  python3 f10_ablation_driver.py --groups 1024 --max-new-sessions 2
  python3 f10_ablation_driver.py --groups 1024,2048,natural

Durable ledger: state-v15/perf/ledger/*.jsonl  (resumable: valid members skipped).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import soundfile as sf

E = Path(__file__).resolve().parents[1]
Q = E.parents[1]
D = Q / "execution-v1.4/rx7900xtx-wsl2-int8-only"
STATE = Path("/home/rocm/yue2-int8-blog-1.4/state-v15/perf")
PLAN_PATH = E / "analysis/f10/slot_plan.json"
LEDGER = STATE / "ledger"
PORT = 39100
CAMPAIGN_ID = "YUE2-INT8-1.5-PERF-RB"
CAMPAIGN_REL = "execution-v1.5/rx7900xtx-final-qualification"

BASE_SHA = "1d55c42c1a9875c34f5d736e15078449992b044e807ce2a138e6cf289a1e59e9"
DELTA_SHA = "20a95c25c4d0ebdeea164661adcfb8a6677b2a0a208e58634aabedd40fd5086d"
VAE_LEGACY_SHA = "b6d283628913bb41145ba99e2314eef613905ee95f690eb70e8212d5f4965044"
INT8_SRC = Path("/home/rocm/yue2-int8-blog-1.4/src/sglang/python/sglang/srt/models/yue2/int8_h128.py")
KERNEL_SRC = INT8_SRC.parent / "csrc/block_int8_gemv.cu"
EXPECTED_INT8_SRC_SHA = "27b2da842329cc33b8e18e499c9b922e3913e54b04d5730db68938015fb764e5"
EXPECTED_KERNEL_SHA = "07270eb53e9748ca61272629e8f9ffc977b8bd1d35502ac017bdfd872427638a"

ARM_ROLES = {"B": "primary", "R_legacy": "primary", "R_exact": "secondary"}
REF_EXPECT = {"R_legacy": "legacy", "R_exact": "exact"}


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def stable_identity(value):
    """Drop volatile pid/timestamp fields before identity comparison."""
    if isinstance(value, dict):
        return {k: stable_identity(v) for k, v in value.items()
                if k not in {"pid", "captured_utc", "server_started_utc", "heartbeat_utc",
                             "started_utc", "finished_utc", "timestamp_utc"}}
    if isinstance(value, list):
        return [stable_identity(v) for v in value]
    return value


def identity_hash(value) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".%d.tmp" % os.getpid())
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    with tmp.open("rb") as f:
        os.fsync(f.fileno())
    tmp.replace(path)


def append_jsonl(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n")
        f.flush()
        os.fsync(f.fileno())


def http_json(url: str, payload: dict | None = None, timeout: float = 60.0):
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
    except Exception as exc:  # noqa: BLE001
        return 0, {"request_error": "%s: %s" % (type(exc).__name__, str(exc)[:600])}


def parse_prompt(path: Path) -> dict:
    text = path.read_text()
    if path.suffix == ".json":
        d = json.loads(text)
        return {"style": d["style"], "lyrics": d["lyrics"]}
    lines = text.splitlines()
    if not lines or not lines[0].startswith("STYLE:"):
        raise ValueError("bad prompt " + str(path))
    style = lines[0][len("STYLE:"):].strip()
    idx = next(i for i, x in enumerate(lines) if x.strip() == "LYRICS:")
    return {"style": style, "lyrics": "\n".join(lines[idx + 1:]).strip()}


def stop_process(proc: subprocess.Popen):
    if proc.poll() is None:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass


def validate_identity(identity: dict, arm: str) -> list:
    errs = []
    if identity.get("schema") != "yue2-audio-server-identity/1":
        errs.append("identity_schema")
    dev = identity.get("device") or {}
    if dev.get("name") != "AMD Radeon RX 7900 XTX":
        errs.append("device_name:" + str(dev.get("name")))
    if not str(dev.get("gcn_arch") or "").startswith("gfx1100"):
        errs.append("gcn_arch:" + str(dev.get("gcn_arch")))
    if dev.get("total_memory_bytes") != 25728102400:
        errs.append("total_memory")
    if identity.get("torch") != "2.14.0+rocm10.1.0":
        errs.append("torch_version:" + str(identity.get("torch")))
    if not str(identity.get("torch_hip") or "").startswith("7.16"):
        errs.append("hip_version:" + str(identity.get("torch_hip")))
    env = identity.get("execution_environment") or {}
    if env.get("SGLANG_YUE2_INT8") != "1":
        errs.append("env_int8_not_1")
    if env.get("SGLANG_YUE2_INT8_FUSED_QUANT") != ("1" if arm == "B" else "0"):
        errs.append("env_fused_mismatch:" + str(env.get("SGLANG_YUE2_INT8_FUSED_QUANT")))
    if arm != "B" and env.get("SGLANG_YUE2_INT8_QUANT_REF") != REF_EXPECT[arm]:
        errs.append("env_quant_ref_mismatch:" + str(env.get("SGLANG_YUE2_INT8_QUANT_REF")))
    fixed_env = {
        "SGLANG_YUE2_INT8_SCOPE": "all",
        "SGLANG_YUE2_INT8_KEEP_BF16": "*.v,17.down,9.down,16.down",
        "SGLANG_YUE2_JIT_GEMV": "1",
        "SGLANG_YUE2_FAST_SAMPLER": "1",
        "SGLANG_YUE2_STEP_GRAPH": "1",
        "SGLANG_YUE2_EAGER_DECODE": "auto",
        "SGLANG_YUE2_FAST_NAR": "1",
        "SGLANG_YUE2_SESSION": "1",
        "SGLANG_YUE2_NAR_QUERY_CHUNK": "auto",
        "SGLANG_YUE2_VELOCITY_GRAPH": "1",
        "SGLANG_YUE2_CAPACITY_24GB": "1",
        "SGLANG_YUE2_CAPACITY_FREE_NAR_FUSED": "0",
        "SGLANG_YUE2_GRAPH_IDLE_SESSIONS": "1",
        "SGLANG_YUE2_VELOCITY_GRAPH_SHAPES": "1",
        "SGLANG_YUE2_MEMORY_LOG": "1",
        "MIOPEN_FIND_MODE": "FAST",
        "SGLANG_USE_ROCM_CUDNN_BENCHMARK": "0",
    }
    for k, v in fixed_env.items():
        if env.get(k) != v:
            errs.append("env_fixed_mismatch:%s=%r" % (k, env.get(k)))
    worker = (identity.get("worker_runtime") or {}).get("runtime") or {}
    disp = worker.get("quant_dispatch") or {}
    if arm == "B":
        if disp.get("mode") != "fused" or disp.get("fused") is not True:
            errs.append("dispatch_not_fused")
        if disp.get("symbol") != "quantize_act_h128":
            errs.append("dispatch_symbol:" + str(disp.get("symbol")))
        syms = worker.get("extension_symbols") or {}
        if not (syms.get("linear") and syms.get("quantize_act_h128")):
            errs.append("extension_symbols_missing")
    else:
        if disp.get("mode") != "reference" or disp.get("fused") is not False:
            errs.append("dispatch_not_reference")
        if disp.get("quant_ref") != REF_EXPECT[arm]:
            errs.append("dispatch_quant_ref:" + str(disp.get("quant_ref")))
        if disp.get("symbol") is not None:
            errs.append("reference_has_symbol")
    patch = worker.get("patch_info") or {}
    if patch.get("patched_modules") != 165:
        errs.append("patched_modules:" + str(patch.get("patched_modules")))
    if (identity.get("base_model") or {}).get("files", {}).get("model.safetensors", {}).get("sha256") != BASE_SHA:
        errs.append("base_sha")
    if (identity.get("vae") or {}).get("weights", {}).get("model.safetensors", {}).get("sha256") != VAE_LEGACY_SHA:
        errs.append("vae_sha")
    int8 = identity.get("int8_delta") or {}
    if int8.get("quant_config") is None:
        errs.append("missing_quant_config")
    if (int8.get("files") or {}).get("ar_int8.safetensors", {}).get("sha256") != DELTA_SHA:
        errs.append("delta_sha")
    if (identity.get("server_args") or {}).get("model_path_is_symlink") is not True:
        errs.append("model_path_not_symlink")
    return errs


def validate_response(http_status: int, resp: dict, arm: str, identity: dict,
                      pair: dict, run_dir: Path) -> list:
    errs = []
    if http_status != 200:
        return ["http_status_%s" % http_status]
    if not isinstance(resp, dict):
        return ["response_not_dict"]
    eff = resp.get("yue2_effective_request") or {}
    if eff.get("cot") != "full":
        errs.append("effective_cot")
    if eff.get("external_abc") is not False:
        errs.append("effective_external_abc")
    if eff.get("cfg_scale") != 1.0:
        errs.append("effective_cfg_scale")
    if eff.get("seed") != pair["seed"]:
        errs.append("effective_seed")
    rt = resp.get("yue2_runtime_identity") or {}
    wd = ((identity.get("worker_runtime") or {}).get("runtime") or {}).get("quant_dispatch")
    rd = rt.get("quant_dispatch")
    if rd != wd:
        errs.append("response_quant_dispatch_mismatch")
    disp = rd or {}
    if arm == "B":
        if disp.get("mode") != "fused" or disp.get("fused") is not True or disp.get("symbol") != "quantize_act_h128":
            errs.append("response_dispatch_not_fused")
    else:
        if disp.get("mode") != "reference" or disp.get("fused") is not False or disp.get("quant_ref") != REF_EXPECT[arm]:
            errs.append("response_dispatch_not_reference")
    tm = resp.get("yue2_timing") or {}
    for ph in ("abc", "semantic"):
        t = tm.get(ph) or {}
        if t.get("attention") != "flash":
            errs.append("attention_not_flash:" + ph + ":" + str(t.get("attention")))
        if t.get("execution") != "cuda_graph":
            errs.append("execution_not_graph:" + ph + ":" + str(t.get("execution")))
        if t.get("sampler") != "deepselect_step_graph":
            errs.append("sampler_not_step_graph:" + ph + ":" + str(t.get("sampler")))
    if resp.get("yue2_nar_fast") is not True:
        errs.append("nar_fast_not_true")
    if resp.get("yue2_wav_subtype") != "FLOAT":
        errs.append("wav_subtype:" + str(resp.get("yue2_wav_subtype")))
    st = resp.get("yue2_stage_seconds") or {}
    if st.get("yue2_nar_seconds") is None:
        errs.append("missing_nar_seconds")
    its = resp.get("inference_time_s")
    if not (isinstance(its, (int, float)) and its > 0 and np.isfinite(its)):
        errs.append("bad_inference_time_s")
    audio = run_dir / "audio.wav"
    if not audio.is_file():
        errs.append("missing_audio")
    for nm in ("abc_tokens.npy", "semantic.npy"):
        if not (run_dir / "artifacts" / nm).is_file():
            errs.append("missing_artifact:" + nm)
    return errs


def stop_info(phase: dict, budget: int) -> dict:
    truncated = bool((phase or {}).get("truncated"))
    output_tokens = int(phase.get("output_tokens", 0))
    content_tokens = int(phase.get("content_tokens", 0))
    stop = "cap" if truncated or content_tokens >= budget else "eos"
    eos = (not truncated) and (output_tokens >= content_tokens)
    return {"stop_reason": stop, "eos": eos, "truncated": truncated,
            "output_tokens": output_tokens, "content_tokens": content_tokens,
            "budget": budget, "terminal_token_present": output_tokens > content_tokens}


def wav_info(path: Path) -> dict:
    info = sf.info(str(path))
    return {"frames": int(info.frames), "sample_rate": int(info.samplerate),
            "channels": int(info.channels), "subtype": info.subtype,
            "format": info.format, "bytes": path.stat().st_size,
            "audio_seconds": round(info.frames / float(info.samplerate), 6),
            "sha256": sha256_file(path)}


def load_done() -> dict:
    """Load valid success rows from the durable ledger; key=(pair_id, arm)."""
    path = LEDGER / "runs.jsonl"
    done = {}
    if not path.is_file():
        return done
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if r.get("status") != "success":
            continue
        if r.get("excluded"):
            continue
        ap = r.get("audio_path"); lp = r.get("abc_tokens_path"); sp = r.get("semantic_tokens_path")
        if not (ap and lp and sp and Path(ap).is_file() and Path(lp).is_file() and Path(sp).is_file()):
            continue
        done[(r["pair_id"], r["arm"])] = r
    return done


def start_server(arm: str, session_tag: str):
    server_dir = STATE / "server" / session_tag
    server_dir.mkdir(parents=True, exist_ok=True)
    log_path = LEDGER / "server_logs" / (session_tag + ".log")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    identity_file = server_dir / ("worker_identity_%d.json" % PORT)
    env = os.environ.copy()
    env.update({
        "PORT": str(PORT), "OUT_DIR": str(server_dir), "LOG": str(log_path),
        "SGLANG_YUE2_VAE_DIR": str(Path(os.environ["MODEL_ROOT"]) / "YuE2-Vae-legacy"),
        "SGLANG_YUE2_WORKER_IDENTITY_FILE": str(identity_file),
        "MIOPEN_FIND_MODE": "FAST", "SGLANG_USE_ROCM_CUDNN_BENCHMARK": "0",
        "SGLANG_YUE2_INT8_FUSED_QUANT": "1" if arm == "B" else "0",
    })
    if arm == "B":
        env.pop("SGLANG_YUE2_INT8_QUANT_REF", None)
    else:
        env["SGLANG_YUE2_INT8_QUANT_REF"] = REF_EXPECT[arm]
    t0 = time.perf_counter()
    proc = subprocess.Popen(
        ["bash", str(E / "scripts" / "f10_serve_yue2_perf.sh"), arm],
        env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        start_new_session=True)
    deadline = time.time() + 600
    healthy = False
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError("server exited rc=%s during startup; see %s" % (proc.returncode, log_path))
        try:
            code, body = http_json("http://127.0.0.1:%d/health" % PORT, timeout=3)
            if code == 200 and isinstance(body, dict) and body.get("status") == "ok":
                healthy = True
                break
        except Exception:
            pass
        time.sleep(2)
    if not healthy:
        stop_process(proc)
        raise TimeoutError("server health timeout")
    t_health = time.perf_counter() - t0
    for _ in range(180):
        if identity_file.is_file():
            break
        time.sleep(1)
    code, identity = http_json("http://127.0.0.1:%d/v1/audio/identity" % PORT, timeout=180)
    if code != 200:
        stop_process(proc)
        raise RuntimeError("identity fetch failed: %s %s" % (code, str(identity)[:500]))
    t_identity = time.perf_counter() - t0
    atomic_json(server_dir / "server_identity.json", identity)
    return proc, identity, {"health_seconds": round(t_health, 3),
                            "identity_seconds": round(t_identity, 3),
                            "server_dir": str(server_dir), "log_path": str(log_path),
                            "identity_file": str(identity_file)}


def make_payload(prompt: dict, pair: dict, run_dir: Path, arm: str) -> dict:
    return {
        "style": prompt["style"], "lyrics": prompt["lyrics"],
        "cot": "full", "cfg_scale": 1.0, "abc": None,
        "seed": pair["seed"], "ode_steps": pair["ode_steps"],
        "abc_max_tokens": pair["abc_max_tokens"],
        "semantic_max_tokens": pair["semantic_max_tokens"],
        "vae_core_frames": pair["vae_core_frames"],
        "vae_halo_frames": pair["vae_halo_frames"],
        "output_path": str(run_dir), "output_file_name": "audio.wav",
        "artifacts_dir": str(run_dir / "artifacts"),
        "id": pair["pair_id"] + "_" + arm,
    }


def build_row(pair, arm, member, session, session_tag, identity, identity_digest,
              identity_stable_digest, resp, http_status, wall, started, finished,
              run_dir, attempts_used) -> dict:
    timing = resp.get("yue2_timing") or {}
    stage = resp.get("yue2_stage_seconds") or {}
    audio = wav_info(run_dir / "audio.wav")
    abc_arr = np.load(run_dir / "artifacts" / "abc_tokens.npy")
    sem_arr = np.load(run_dir / "artifacts" / "semantic.npy")
    abc_flat = np.asarray(abc_arr).reshape(-1)
    sem_flat = np.asarray(sem_arr).reshape(-1)
    abc_stop = stop_info(timing.get("abc") or {}, pair["abc_max_tokens"])
    sem_stop = stop_info(timing.get("semantic") or {}, pair["semantic_max_tokens"])
    rt = resp.get("yue2_runtime_identity") or {}
    qd = rt.get("quant_dispatch") or {}
    row = {
        "schema": "yue2-v15-f10-perf-raw/1",
        "campaign_id": CAMPAIGN_ID,
        "pair_id": pair["pair_id"], "group": pair["group"], "arm": arm,
        "arm_role": ARM_ROLES[arm],
        "spec_id": pair["spec_id"], "prompt_index": pair["prompt_index"],
        "language": pair["language"], "prompt_key": pair["prompt_key"],
        "prompt_file": pair["prompt_file"], "prompt_sha256": pair["prompt_sha256"],
        "seed": pair["seed"], "ode_steps": pair["ode_steps"],
        "abc_max_tokens": pair["abc_max_tokens"],
        "semantic_max_tokens": pair["semantic_max_tokens"],
        "vae_core_frames": pair["vae_core_frames"], "vae_halo_frames": pair["vae_halo_frames"],
        "pair_order": pair["order"], "block": pair["block"],
        "execution_order": member["order"], "session_index": session["session_index"],
        "session_tag": session_tag, "server_port": PORT, "server_pid": identity.get("pid"),
        "started_utc": started, "finished_utc": finished,
        "client_wall_s": round(wall, 6),
        "server_inference_s": resp.get("inference_time_s"),
        "yue2_timing": timing, "yue2_stage_seconds": stage,
        "abc_tokens": int(len(abc_flat)), "semantic_tokens": int(len(sem_flat)),
        "abc_content_tokens": abc_stop["content_tokens"], "semantic_content_tokens": sem_stop["content_tokens"],
        "abc_output_tokens": abc_stop["output_tokens"], "semantic_output_tokens": sem_stop["output_tokens"],
        "stop": {"abc": abc_stop, "semantic": sem_stop},
        "audio_seconds": audio["audio_seconds"], "audio_frames": audio["frames"],
        "audio_sha256": audio["sha256"], "audio_wav_subtype": audio["subtype"],
        "rtf": round(wall / audio["audio_seconds"], 8) if audio["audio_seconds"] > 0 else None,
        "rtf_server": round(float(resp.get("inference_time_s", 0)) / audio["audio_seconds"], 8)
                       if audio["audio_seconds"] > 0 else None,
        "peak_memory_mb": resp.get("peak_memory_mb"),
        "quant_dispatch": qd,
        "quant_ref": qd.get("quant_ref"),
        "int8_enabled": rt.get("int8_enabled"),
        "runtime_identity": rt,
        "identity_digest": identity_digest,
        "identity_stable_digest": identity_stable_digest,
        "response_sha256": sha256_file(run_dir / "response.json"),
        "abc_tokens_sha256": hashlib.sha256(abc_flat.tobytes()).hexdigest(),
        "semantic_tokens_sha256": hashlib.sha256(sem_flat.tobytes()).hexdigest(),
        "abc_tokens_path": str(run_dir / "artifacts" / "abc_tokens.npy"),
        "semantic_tokens_path": str(run_dir / "artifacts" / "semantic.npy"),
        "audio_path": str(run_dir / "audio.wav"),
        "attempts_used": attempts_used,
        "status": "success", "errors": [],
        "temperature_frequency": {"available": False,
            "reason": "WSL2 exposes no GPU hwmon/rocm-smi; Windows GPU perf counters include no temperature/clock counters"},
    }
    return row


def run_session(session, pairs, prompts, args, done, inv_id):
    arm = session["arm"]
    group = session["group"]
    todo = [pid for pid in session["members"] if (pid, arm) not in done]
    if not todo:
        return 0
    session_tag = "%s_%s_%s" % (session["session_tag"], inv_id, int(time.time()))
    note("SESSION %s arm=%s todo=%s" % (session["session_tag"], arm, todo))
    t_session0 = time.time()
    proc = None
    session_rec = {"schema": "yue2-v15-f10-session/1", "session_index": session["session_index"],
                   "session_tag": session_tag, "group": group, "arm": arm,
                   "members_planned": list(session["members"]), "members_run": todo,
                   "started_utc": utcnow(), "invocation_id": inv_id}
    try:
        proc, identity, sinfo = start_server(arm, session_tag)
        session_rec.update(sinfo)
        session_rec["server_pid"] = identity.get("pid")
        session_rec["server_started_utc"] = identity.get("server_started_utc")
        session_rec["identity_captured_utc"] = identity.get("captured_utc")
        session_rec["identity_digest"] = identity_hash(identity)
        session_rec["identity_stable_digest"] = identity_hash(stable_identity(identity))
        session_rec["quant_dispatch"] = ((identity.get("worker_runtime") or {}).get("runtime") or {}).get("quant_dispatch")
        errs = validate_identity(identity, arm)
        session_rec["identity_errors"] = errs
        append_jsonl(LEDGER / "identities.jsonl", {
            "recorded_utc": utcnow(), "session_tag": session_tag, "group": group, "arm": arm,
            "identity_digest": session_rec["identity_digest"],
            "identity_stable_digest": session_rec["identity_stable_digest"],
            "validation": "PASS" if not errs else "FAIL", "errors": errs, "identity": identity})
        if errs:
            raise RuntimeError("identity validation failed: %s" % errs)
        note("  identity OK mode=%s fused=%s quant_ref=%s startup=%.1fs" % (
            session_rec["quant_dispatch"].get("mode"), session_rec["quant_dispatch"].get("fused"),
            session_rec["quant_dispatch"].get("quant_ref"), sinfo["identity_seconds"]))

        # ---- one short warmup after every server start (v1.4 parity; not counted) ----
        wprompt = prompts["upstream_song"]
        wdir = STATE / "warmups" / session_tag
        wdir.mkdir(parents=True, exist_ok=True)
        wpair = {"seed": 999001, "ode_steps": 32, "abc_max_tokens": 128,
                 "semantic_max_tokens": 1024, "vae_core_frames": 1024, "vae_halo_frames": 16,
                 "pair_id": "warmup"}
        wpayload = make_payload(wprompt, wpair, wdir, "WARMUP")
        wpayload.pop("artifacts_dir", None)
        wt0 = time.perf_counter()
        wstart = utcnow()
        wstatus, wresp = http_json("http://127.0.0.1:%d/v1/audio/generations" % PORT,
                                    wpayload, timeout=args.timeout)
        wwall = time.perf_counter() - wt0
        wfinish = utcnow()
        wok = wstatus == 200 and (wdir / "audio.wav").is_file()
        wdisp = ((wresp.get("yue2_runtime_identity") or {}).get("quant_dispatch") or {}) if isinstance(wresp, dict) else {}
        wdisp_ok = (wdisp == session_rec["quant_dispatch"])
        wrec = {"schema": "yue2-v15-f10-warmup/1", "session_tag": session_tag, "arm": arm,
                "group": group, "started_utc": wstart, "finished_utc": wfinish,
                "client_wall_s": round(wwall, 4), "http_status": wstatus,
                "status": "success" if (wok and wdisp_ok) else "failed",
                "quant_dispatch": wdisp, "quant_dispatch_matches": wdisp_ok,
                "yue2_timing": wresp.get("yue2_timing") if isinstance(wresp, dict) else None,
                "yue2_stage_seconds": wresp.get("yue2_stage_seconds") if isinstance(wresp, dict) else None,
                "peak_memory_mb": wresp.get("peak_memory_mb") if isinstance(wresp, dict) else None}
        append_jsonl(LEDGER / "warmups.jsonl", wrec)
        session_rec["warmup_wall_s"] = round(wwall, 4)
        note("  warmup %s %.1fs dispatch_ok=%s" % (wrec["status"], wwall, wdisp_ok))
        if wrec["status"] != "success":
            raise RuntimeError("warmup failed: status=%s disp_ok=%s err=%s" % (
                wstatus, wdisp_ok, str(wresp)[:500]))
        try:
            (wdir / "audio.wav").unlink()
        except OSError:
            pass

        # ---- formal requests in session order ----
        for pid in todo:
            pair = pairs[pid]
            run_dir = STATE / "members" / (pid + "__" + arm)
            art_dir = run_dir / "artifacts"
            run_dir.mkdir(parents=True, exist_ok=True)
            prompt = prompts[pair["prompt_key"]]
            payload = make_payload(prompt, pair, run_dir, arm)
            ok = False
            last_errs = []
            attempts_used = 0
            for attempt in range(1, args.max_retries + 2):
                attempts_used = attempt
                if art_dir.exists():
                    shutil.rmtree(art_dir)
                art_dir.mkdir(parents=True, exist_ok=True)
                for p in (run_dir / "audio.wav", run_dir / "response.json"):
                    if p.exists():
                        p.unlink()
                t0 = time.perf_counter()
                started = utcnow()
                status, resp = http_json("http://127.0.0.1:%d/v1/audio/generations" % PORT,
                                         payload, timeout=args.timeout)
                wall = time.perf_counter() - t0
                finished = utcnow()
                run_dir.mkdir(parents=True, exist_ok=True)
                (run_dir / "response.json").write_text(
                    json.dumps(resp, indent=2, ensure_ascii=False) + "\n")
                errs = validate_response(status, resp, arm, identity, pair, run_dir)
                arec = {"timestamp_utc": utcnow(), "pair_id": pid, "arm": arm,
                        "attempt": attempt, "session_tag": session_tag,
                        "status": "success" if not errs else "failed", "errors": errs,
                        "http_status": status, "client_wall_s": round(wall, 6),
                        "started_utc": started, "finished_utc": finished}
                append_jsonl(LEDGER / "attempts.jsonl", arec)
                if not errs:
                    ok = True
                    break
                last_errs = errs
                note("  FAIL attempt %d %s %s: %s" % (attempt, pid, arm, errs))
                if proc.poll() is not None:
                    raise RuntimeError("server died during request: rc=%s" % proc.returncode)
                time.sleep(3)
            if not ok:
                append_jsonl(LEDGER / "failed_members.jsonl", {
                    "timestamp_utc": utcnow(), "pair_id": pid, "arm": arm,
                    "attempts": attempts_used, "errors": last_errs})
                note("  MEMBER FAILED PERMANENTLY %s %s" % (pid, arm))
                continue
            row = build_row(pair, arm, {"order": None}, session, session_tag,
                            identity, session_rec["identity_digest"],
                            session_rec["identity_stable_digest"], resp, status, wall,
                            started, finished, run_dir, attempts_used)
            # attach plan execution order for this pair+arm
            row["execution_order"] = next((m["order"] for m in plan_exec if
                                           m["pair_id"] == pid and m["arm"] == arm), None)
            append_jsonl(LEDGER / "runs.jsonl", row)
            done[(pid, arm)] = row
            note("  ok %s %s wall=%.2fs srv=%.2fs audio=%.1fs tokens=%d+%d rtf=%.4f" % (
                pid, arm, row["client_wall_s"], row["server_inference_s"] or 0,
                row["audio_seconds"], row["abc_tokens"], row["semantic_tokens"], row["rtf"]))
            atomic_json(STATE / "progress.json", {
                "updated_utc": utcnow(), "session_tag": session_tag, "arm": arm,
                "last_pair": pid, "n_done_primary": sum(1 for k in done if k[1] != "R_exact"),
                "n_done_total": len(done)})
        session_rec["ended_utc"] = utcnow()
        session_rec["wall_s"] = round(time.time() - t_session0, 3)
        session_rec["status"] = "completed"
        append_jsonl(LEDGER / "sessions.jsonl", session_rec)
        note("SESSION DONE %s wall=%.1fs" % (session["session_tag"], time.time() - t_session0))
        return 1
    except Exception as exc:  # noqa: BLE001
        session_rec["ended_utc"] = utcnow()
        session_rec["wall_s"] = round(time.time() - t_session0, 3)
        session_rec["status"] = "error"
        session_rec["error"] = "%s: %s" % (type(exc).__name__, str(exc)[:1000])
        append_jsonl(LEDGER / "sessions.jsonl", session_rec)
        note("SESSION ERROR %s: %s" % (session["session_tag"], exc))
        raise
    finally:
        if proc is not None:
            stop_process(proc)
            note("  server stopped (rc=%s)" % proc.poll())


def note(msg: str) -> None:
    print(time.strftime("[%H:%M:%S]") + " " + msg, flush=True)


def main() -> int:
    global plan_exec
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", default="1024,2048,natural",
                    help="comma list of groups to execute (subset preserves global plan order)")
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--timeout", type=float, default=3600.0)
    ap.add_argument("--max-retries", type=int, default=2)
    ap.add_argument("--max-new-sessions", type=int, default=0,
                    help="stop after this many executed server sessions (0=all)")
    ap.add_argument("--plan", type=Path, default=PLAN_PATH)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    plan = json.loads(args.plan.read_text())
    pairs = {p["pair_id"]: p for p in plan["pairs"]}
    plan_exec = plan["execution_order"]
    prompts = {}
    for k, meta in plan["prompts"].items():
        prompts[k] = parse_prompt(Path(meta["path"]))
    groups = [g.strip() for g in args.groups.split(",") if g.strip()]
    for g in groups:
        if g not in ("1024", "2048", "natural"):
            raise SystemExit("bad group " + g)
    sessions = [s for s in plan["sessions"] if s["group"] in groups]
    if args.dry_run:
        for s in sessions:
            print(s["session_index"], s["arm"], s["members"])
        print("sessions", len(sessions))
        return 0

    for d in (STATE, LEDGER, LEDGER / "server_logs", STATE / "members", STATE / "warmups", STATE / "server"):
        d.mkdir(parents=True, exist_ok=True)

    # source pin guard (fail closed if the reference-switch source changed after prereg)
    isha = sha256_file(INT8_SRC)
    ksha = sha256_file(KERNEL_SRC)
    if isha != EXPECTED_INT8_SRC_SHA or ksha != EXPECTED_KERNEL_SHA:
        raise SystemExit("source pin mismatch: int8_h128=%s kernel=%s" % (isha, ksha))

    inv_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    inv = {"schema": "yue2-v15-f10-driver-invocation/1", "invocation_id": inv_id,
           "started_utc": utcnow(), "argv": sys.argv, "groups": groups,
           "max_new_sessions": args.max_new_sessions, "pid": os.getpid(),
           "source_pins": {"int8_h128_py_sha256": isha, "block_int8_gemv_cu_sha256": ksha}}
    append_jsonl(LEDGER / "driver_invocations.jsonl", inv)
    note("driver invocation %s groups=%s" % (inv_id, groups))

    done = load_done()
    note("resume: %d valid members already in ledger" % len(done))
    executed = 0
    for session in sessions:
        if args.max_new_sessions and executed >= args.max_new_sessions:
            note("max-new-sessions reached (%d); stopping" % executed)
            break
        todo = [pid for pid in session["members"] if (pid, session["arm"]) not in done]
        if not todo:
            continue
        run_session(session, pairs, prompts, args, done, inv_id)
        executed += 1

    inv["ended_utc"] = utcnow()
    inv["sessions_executed"] = executed
    inv["n_valid_members"] = len(done)
    append_jsonl(LEDGER / "driver_invocations.jsonl", dict(inv, event="end"))
    note("driver done inv=%s sessions=%d valid_members=%d" % (inv_id, executed, len(done)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
