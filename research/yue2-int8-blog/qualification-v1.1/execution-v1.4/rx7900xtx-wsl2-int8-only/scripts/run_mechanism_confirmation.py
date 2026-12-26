#!/usr/bin/env python3
"""R2 independent confirmation batch in frozen mechanism_slots.csv order.

Runs 31 specs x A/R/B in the exact alternating A->R->B / B->R->A plan order,
one fresh server process per slot, with a recorded warmup, GPU temperature
and clock samples. Results are stored separately from the historical 93-slot
batch and never merged into it (separate ledger and public table).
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
import time
from pathlib import Path

Q = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Q / "scripts"))
from run_mechanism import (EXPECTED, VramSampler, artifact_hashes, audio_info,  # noqa: E402
                           http_json, identity_checks, parse_prompt, run_request,
                           sha256_file, start_server, stop_process, utcnow)


def atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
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


def hw_sample() -> dict:
    try:
        out = subprocess.check_output(["amd-smi", "metric", "-t", "-c", "--json"],
                                      stderr=subprocess.DEVNULL, text=True, timeout=15)
        d = json.loads(out)
        return {"utc": utcnow(), "gpu_data": (d.get("gpu_data") or [{}])[0]}
    except Exception as exc:
        return {"utc": utcnow(), "error": f"{type(exc).__name__}: {exc}"}


def public_row(meta: dict) -> dict:
    resp = meta.get("response") or {}
    return {
        "schema": "yue2-qual-mechanism-confirmation-run/1",
        "status": meta.get("status"), "arm": meta["arm"], "spec_id": meta["spec_id"],
        "group": meta["group"], "planned_ordinal": meta["planned_ordinal"],
        "actual_order_index": meta["actual_order_index"],
        "order_tag": meta["order_tag"], "server_pid": meta["server_pid"],
        "server_started_utc": meta["server_started_utc"],
        "warmup_count": meta["warmup_count"], "hw_before": meta.get("hw_before"),
        "hw_after": meta.get("hw_after"), "attempts_used": meta.get("attempts_used"),
        "started_utc": meta.get("started_utc"), "finished_utc": meta.get("finished_utc"),
        "client_wall_s": meta.get("client_wall_s"),
        "server_inference_s": resp.get("inference_time_s"),
        "yue2_timing": resp.get("yue2_timing"),
        "yue2_stage_seconds": resp.get("yue2_stage_seconds"),
        "audio_seconds": (meta.get("audio") or {}).get("duration_s"),
        "runtime_identity": {
            "int8_enabled": (resp.get("yue2_runtime_identity") or {}).get("int8_enabled"),
            "quant_dispatch": {k: ((resp.get("yue2_runtime_identity") or {}).get("quant_dispatch") or {}).get(k)
                               for k in ("mode", "fused", "requested", "symbol", "extension_name", "extension_version")}
            if (resp.get("yue2_runtime_identity") or {}).get("quant_dispatch") else None,
            "patched_modules": ((resp.get("yue2_runtime_identity") or {}).get("patch_info") or {}).get("patched_modules"),
            "extension_symbols": (resp.get("yue2_runtime_identity") or {}).get("extension_symbols"),
        },
        "effective_request": resp.get("yue2_effective_request"),
        "identity_digest": meta.get("identity_digest"),
        "spec": {k: meta["spec"].get(k) for k in
                 ("spec_id", "group", "language", "seed", "ode_steps",
                  "abc_max_tokens", "semantic_max_tokens")},
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state-root", type=Path, required=True)
    ap.add_argument("--port", type=int, default=30076)
    ap.add_argument("--timeout", type=float, default=2400)
    ap.add_argument("--vae-dir", type=Path,
                    default=Path(os.environ.get("MODEL_ROOT", "models")) / "YuE2-Vae")
    ap.add_argument("--upstream-song", type=Path,
                    default=Path(os.environ.get("YUE2_UPSTREAM_SONG", "inputs/upstream_song.json")))
    ap.add_argument("--warmups", type=int, default=1)
    ap.add_argument("--only-spec", default="")
    ap.add_argument("--max-slots", type=int, default=0)
    args = ap.parse_args()
    state = args.state_root
    state.mkdir(parents=True, exist_ok=True)
    ledger = state / "ledger"
    ledger.mkdir(exist_ok=True)
    lock_path = state / "gpu.lock"
    if lock_path.exists():
        try:
            os.kill(int(lock_path.read_text().strip()), 0)
            raise SystemExit("GPU lock held by live process")
        except (ValueError, ProcessLookupError):
            lock_path.unlink(missing_ok=True)
    lock_path.write_text(str(os.getpid()))
    proto = json.loads((Q / "protocol" / "PREREGISTRATION.json").read_text())
    specs = {s["spec_id"]: s for s in proto["mechanism_specs"]}
    slots = list(csv.DictReader((Q / "protocol" / "mechanism_slots.csv").open()))
    vae_sha = EXPECTED["vae_default_sha256"] if args.vae_dir.name == "YuE2-Vae" else EXPECTED["vae_legacy_sha256"]
    done = 0
    added = 0
    try:
        for slot in slots:
            if args.only_spec and slot["spec_id"] != args.only_spec:
                continue
            spec = specs[slot["spec_id"]]
            arm = slot["arm"]
            run_dir = state / "runs" / arm / slot["spec_id"]
            if (run_dir / "meta.json").is_file():
                try:
                    m = json.loads((run_dir / "meta.json").read_text())
                    if m.get("status") == "success" and not identity_checks(m.get("identity", {}), arm, vae_sha):
                        done += 1
                        continue
                except Exception:
                    pass
            run_dir.mkdir(parents=True, exist_ok=True)
            arts_dir = run_dir / "artifacts"
            tag = f"conf_{int(slot['ordinal']):03d}_{slot['spec_id']}_{arm}_{int(time.time())}"
            server_dir = state / "server" / tag
            log_path = ledger / "server_logs" / f"{tag}.log"
            log_path.parent.mkdir(parents=True, exist_ok=True)
            server_dir.mkdir(parents=True, exist_ok=True)
            hw_before = hw_sample()
            proc, identity = start_server(arm, args.vae_dir, server_dir, log_path,
                                          args.port, dict(os.environ))
            server_started_utc = utcnow()
            try:
                errs = identity_checks(identity, arm, vae_sha)
                if errs:
                    raise RuntimeError(f"identity fail {errs}")
                ident_digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
                atomic_json(server_dir / "server_identity.json", identity)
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
                    "artifacts_dir": str(arts_dir), "id": f"conf_{arm}_{spec['spec_id']}",
                }
                base_url = f"http://127.0.0.1:{args.port}"
                warmups = []
                for wi in range(args.warmups):
                    wdir = run_dir / f"warmup_{wi+1}"
                    wdir.mkdir(parents=True, exist_ok=True)
                    wp = dict(payload)
                    wp.update({"ode_steps": 2, "abc_max_tokens": 32,
                               "semantic_max_tokens": 64,
                               "output_path": str(wdir), "output_file_name": "audio.wav",
                               "artifacts_dir": str(wdir / "artifacts"),
                               "id": f"conf_warmup_{arm}_{spec['spec_id']}_{wi+1}"})
                    wt = run_request(base_url, wp, args.timeout, VramSampler(),
                                     log_path, wdir / "response.json")
                    warmups.append({"status": "success" if wt["http_status"] == 200 else "failed",
                                    "client_wall_s": wt["client_wall_s"],
                                    "http_status": wt["http_status"]})
                    (wdir / "audio.wav").unlink(missing_ok=True)
                t = run_request(base_url, payload, args.timeout, VramSampler(),
                                log_path, run_dir / "response.json")
                response = t["response"]
                if t["http_status"] != 200 or not (run_dir / "audio.wav").is_file():
                    raise RuntimeError(f"request failed {t['http_status']}")
                audio = audio_info(run_dir / "audio.wav")
                arts = artifact_hashes(arts_dir)
                meta = {
                    "schema": "yue2-qual-mechanism-confirmation-meta/1",
                    "status": "success", "arm": arm, "spec_id": spec["spec_id"],
                    "group": slot["group"], "planned_ordinal": int(slot["ordinal"]),
                    "actual_order_index": done + added + 1,
                    "order_tag": slot["order_tag"], "server_pid": proc.pid,
                    "server_started_utc": server_started_utc,
                    "warmup_count": len(warmups), "warmups": warmups,
                    "hw_before": hw_before, "hw_after": hw_sample(),
                    "attempts_used": 1, "started_utc": t["started_utc"],
                    "finished_utc": t["finished_utc"],
                    "client_wall_s": t["client_wall_s"],
                    "response": response, "identity": identity,
                    "identity_digest": ident_digest, "audio": audio,
                    "artifacts": arts, "spec": spec,
                }
                atomic_json(run_dir / "meta.json", meta)
                pub = public_row(meta)
                atomic_json(run_dir / "public_record.json", pub)
                append_jsonl(ledger / "runs.jsonl", pub)
                added += 1
                print(f"[confirm +{added}] #{slot['ordinal']} {arm} {spec['spec_id']} "
                      f"{t['client_wall_s']:.1f}s", flush=True)
            finally:
                stop_process(proc)
            if args.max_slots and added >= args.max_slots:
                break
    finally:
        lock_path.unlink(missing_ok=True)
    print(json.dumps({"completed_existing": done, "new_slots": added}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
