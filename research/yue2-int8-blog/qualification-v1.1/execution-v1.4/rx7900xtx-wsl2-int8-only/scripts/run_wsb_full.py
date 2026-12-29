#!/usr/bin/env python3
"""Full WildSongBench 768-slot generator with durable slots, retries and
resumable arm/shard scheduling. Restricted lyrics/audio remain local."""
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
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

Q = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Q / "scripts"))
from run_mechanism import VramSampler, http_json, parse_prompt, sha256_file, start_server  # noqa: E402
import b_only  # noqa: E402
import runtime_fingerprint  # noqa: E402


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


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


def _load_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def reconcile_completed(state: Path, ledger: Path) -> int:
    """Repair crash window after candidate rename / before ledger append.

    A promoted candidate directory is accepted only when both result.json and
    public_record.json exist. Missing ledger rows are re-appended from the
    committed public_record (never synthesized from partial output), and a
    completed .partial directory with public_record is promoted first.
    """
    completed_path = ledger / "completed.jsonl"
    rows = _load_jsonl(completed_path)
    seen = set()
    clean = []
    for r in rows:
        key = (r.get("arm"), r.get("slot_id"))
        if key in seen:
            continue
        seen.add(key)
        clean.append(r)
    if len(clean) != len(rows):
        tmp = completed_path.with_name(completed_path.name + f".{os.getpid()}.tmp")
        tmp.write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n"
                               for r in clean))
        with tmp.open("rb") as f:
            os.fsync(f.fileno())
        tmp.replace(completed_path)
    # Promote an already-complete partial (crash before rename).
    for arm in ("A", "B"):
        croot = state / "candidates" / arm
        if not croot.is_dir():
            continue
        for pdir in sorted(croot.glob("*.partial")):
            final_dir = croot / pdir.name[:-len(".partial")]
            if (pdir / "result.json").is_file() and (pdir / "public_record.json").is_file():
                if final_dir.exists():
                    qdir = state / "quarantine" / f"{final_dir.name}_reconcile_{int(time.time())}"
                    qdir.parent.mkdir(parents=True, exist_ok=True)
                    final_dir.rename(qdir)
                pdir.rename(final_dir)
                print(f"[reconcile] promoted completed partial {arm} {final_dir.name}", flush=True)
    repaired = 0
    for arm in ("A", "B"):
        croot = state / "candidates" / arm
        if not croot.is_dir():
            continue
        for fdir in sorted(croot.iterdir()):
            if not fdir.is_dir() or fdir.name.endswith(".partial"):
                continue
            pub = fdir / "public_record.json"
            res = fdir / "result.json"
            if not (pub.is_file() and res.is_file()):
                continue
            rec = json.loads(pub.read_text())
            if rec.get("arm") != arm or rec.get("slot_id") != fdir.name or rec.get("status") != "success":
                raise RuntimeError(f"invalid public_record during reconciliation: {fdir}")
            key = (arm, rec["slot_id"])
            if key in seen:
                continue
            append_jsonl(completed_path, rec)
            seen.add(key)
            repaired += 1
            print(f"[reconcile] appended missing completed ledger row {arm} {rec['slot_id']}", flush=True)
    if repaired:
        append_jsonl(ledger / "publish_requests.jsonl", {
            "timestamp_utc": utcnow(), "reason": "crash_reconcile",
            "repaired_slots": repaired, "completed_total": len(seen)})
    return len(seen)


def public_run_record(meta: dict) -> dict:
    keep = {
        "schema": "yue2-qual-wsb-generation-record/1",
        "arm": meta["arm"], "block": meta["block"], "slot_ordinal": meta["slot_ordinal"],
        "prompt_index": meta["prompt_index"], "candidate_index": meta["candidate_index"],
        "seed": meta["seed"], "pair_id": meta["pair_id"], "slot_id": meta["slot_id"],
        "status": meta["status"], "attempts_used": meta["attempts_used"],
        "started_utc": meta["started_utc"], "finished_utc": meta["finished_utc"],
        "client_wall_s": meta["client_wall_s"],
        "server_inference_s": meta["server_inference_s"],
        "peak_memory_mb": meta["peak_memory_mb"],
        "yue2_timing": meta["yue2_timing"],
        "yue2_stage_seconds": meta["yue2_stage_seconds"],
        "vae_decode_seconds": meta["vae_decode_seconds"],
        "vae_write_seconds": meta["vae_write_seconds"],
        "peak_vram_bytes": meta["peak_vram"]["peak_vram_bytes"],
        "vram_samples": meta["peak_vram"]["samples"],
        "audio": meta["audio"],
        "stop": meta.get("stop"),
        "artifacts": meta["artifacts"],
        "identity_digest": meta["identity_digest"],
        "runtime_identity": meta["runtime_identity"],
        "effective_request": meta["effective_request"],
        "config_hash": meta["config_hash"],
        "canonical_config_fingerprint": meta.get("canonical_config_fingerprint"),
        "campaign_id": meta.get("campaign_id"),
        "runtime_fingerprint": meta.get("runtime_fingerprint"),
        "flac_pcm24_sha256": meta["audio"]["flac_sha256"],
        "pcm24_samples_sha256": meta["audio"]["pcm24_int32_samples_sha256"],
    }
    return keep


def candidate_valid(final_dir: Path, arm: str, vae_sha: str) -> dict | None:
    try:
        if not (final_dir / "result.json").is_file():
            return None
        import os as _os
        sys.path.insert(0, _os.environ.get("WSB_EVAL_ROOT", "evaluator/wsb_eval_rocm"))
        from artifact_storage import verify_result
        res = verify_result(final_dir)
        cfg = json.loads((final_dir / "config.json").read_text())
        if cfg.get("quantization") != ("none" if arm == "A" else "int8_h128"):
            return None
        if res.get("weights", {}).get("vae", {}).get("files", {}).get("model.safetensors", {}).get("sha256") != vae_sha:
            return None
        return res
    except Exception:
        return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state-root", type=Path, required=True)
    ap.add_argument("--port", type=int, default=30085)
    ap.add_argument("--timeout", type=float, default=3600)
    ap.add_argument("--max-retries", type=int, default=2)
    ap.add_argument("--only-block", type=int, default=0)
    ap.add_argument("--only-prompt", type=int, default=-1)
    ap.add_argument("--max-slots", type=int, default=0)
    ap.add_argument("--slot-list-file", type=Path, default=None,
                    help="optional file with allowed slot ids (JSON list or one/comma per line)")
    ap.add_argument("--vae-dir", type=Path, default=Path(os.environ.get("MODEL_ROOT", "models")) / "YuE2-Vae-legacy")
    ap.add_argument("--manifest", type=Path,
                    default=Path(os.environ.get("WSB_MANIFEST", "inputs/reproduction_manifest.jsonl")))
    ap.add_argument("--upstream-song", type=Path,
                    default=Path(os.environ.get("YUE2_UPSTREAM_SONG", "inputs/upstream_song.json")))
    args = ap.parse_args()
    vae_sha = "b6d283628913bb41145ba99e2314eef613905ee95f690eb70e8212d5f4965044"
    manifest_raw = args.manifest.read_bytes()
    if hashlib.sha256(manifest_raw).hexdigest() != "859e5225d319912efb64d587d1d5eb6cf0abc9fb162cc3d5f02d1688cff2edc0":
        raise ValueError("reproduction_manifest hash mismatch")
    manifest_rows = [json.loads(x) for x in manifest_raw.decode("utf-8").splitlines() if x.strip()]
    if len(manifest_rows) != 192 or [r["prompt_index"] for r in manifest_rows] != list(range(192)):
        raise ValueError("manifest shape invalid")
    for r in manifest_rows:
        if r["candidate_ar_seeds"][:2] != [831001 + r["prompt_index"], 831019 + r["prompt_index"]]:
            raise ValueError(f"manifest seed mismatch at {r['prompt_index']}")
    slots = list(csv.DictReader((Q / "protocol" / "wsb_slots.csv").open()))
    if len(slots) != 768:
        raise ValueError("plan roster invalid")
    broster_path = Q / "protocol" / "wsb_slots_B_384.csv"
    if hashlib.sha256(broster_path.read_bytes()).hexdigest() != "aa3603050e596f64d2b64d7f7442da44386bee9cae2b814812689b7487567eda":
        raise ValueError("B roster sha256 mismatch")
    broster = list(csv.DictReader(broster_path.open()))
    if len(broster) != 384:
        raise ValueError("B roster must contain exactly 384 rows")
    bslots = [s for s in slots if s["arm"] == "B"]
    if len(bslots) != 384:
        raise ValueError("B projection does not have 384 rows")
    for _bs, _rs in zip(bslots, broster):
        for _k in ("ordinal", "block", "arm", "prompt_index", "candidate_index", "seed", "pair_id", "slot_id"):
            if _bs[_k] != _rs[_k]:
                raise ValueError(f"B roster projection mismatch at {_rs['slot_id']} field {_k}")
        _i, _j = int(_rs["prompt_index"]), int(_rs["candidate_index"])
        if int(_rs["seed"]) != (831001, 831019)[_j] + _i or _rs["slot_id"] != f"B_p{_i:03d}_c{_j}":
            raise ValueError(f"B seed/slot rule mismatch: {_rs['slot_id']}")
    # Persistent B-only mode: fail closed before any server/warmup/generation.
    state = args.state_root
    state.mkdir(parents=True, exist_ok=True)
    mode_file, mode = b_only.ensure_mode_file(state, Q)
    b_only.enforce_environment(mode_file, state)
    allowed_arms = tuple(mode["allowed_arms"])
    if allowed_arms != ("B",):
        raise RuntimeError(f"int8-only runner requires allowed_arms=['B'], got {allowed_arms}")
    # Fail closed before starting any GPU server if runtime/config drifted.
    pf = subprocess.run([sys.executable, str(Q / "scripts" / "preflight_rocm101.py")],
                        capture_output=True, text=True, timeout=180)
    if pf.returncode != 0:
        raise RuntimeError(f"preflight_rocm101 failed: {(pf.stdout + pf.stderr)[-1500:]}")
    print("[preflight] ROCm 10.1 runtime verified PASS", flush=True)
    by_slot_id = {s["slot_id"]: s for s in slots}
    allowed_slots = None
    if args.slot_list_file is not None:
        raw = args.slot_list_file.read_text(encoding="utf-8").strip()
        if raw.startswith("["):
            allowed_slots = set(json.loads(raw))
        else:
            allowed_slots = {tok.strip() for tok in raw.replace(",", "\n").splitlines() if tok.strip()}
        unknown = sorted(allowed_slots - set(by_slot_id))
        if unknown:
            raise ValueError(f"unknown slot ids in --slot-list-file: {unknown[:5]}")
        bad_slots = sorted(sid for sid in allowed_slots if by_slot_id[sid]["arm"] != "B")
        if bad_slots:
            raise ValueError(f"B-only runner forbids non-B slot ids: {bad_slots[:8]}")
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
    runtime_env = dict(os.environ)
    base_url = f"http://127.0.0.1:{args.port}"
    warm_prompt = parse_prompt(args.upstream_song)
    # Repair any crash between candidate promotion and durable ledger commit,
    # then count cumulative and this-invocation additions separately.
    published_count = reconcile_completed(state, ledger)
    batch_published_count = 0
    try:
        for block in range(1, 13):
            if args.only_block and block != args.only_block:
                continue
            block_slots = [s for s in slots if int(s["block"]) == block]
            order = []
            for s in block_slots:
                if s["arm"] not in order:
                    order.append(s["arm"])
            # Positive B-only whitelist: never start an A/R server or warmup.
            order = [a for a in order if a in allowed_arms]
            if any(a != "B" for a in allowed_arms):
                raise RuntimeError("invalid B-only allowed arms")
            for arm_idx, arm in enumerate(order):
                b_only.assert_arm(arm, "server/warmup arm")
                arm_slots = [s for s in block_slots if s["arm"] == arm]
                if args.only_prompt >= 0:
                    arm_slots = [s for s in arm_slots if int(s["prompt_index"]) == args.only_prompt]
                if allowed_slots is not None:
                    arm_slots = [s for s in arm_slots if s["slot_id"] in allowed_slots]
                pending = []
                for s in arm_slots:
                    final_dir = state / "candidates" / arm / s["slot_id"]
                    if candidate_valid(final_dir, arm, vae_sha) is not None:
                        continue
                    pending.append(s)
                if not pending:
                    continue
                b_only.assert_slots(pending, "pending generation slots")
                tag = f"wsb_b{block:02d}_{arm}_{int(time.time())}"
                log_path = ledger / "server_logs" / f"{tag}.log"
                server_dir = state / "server" / tag
                log_path.parent.mkdir(parents=True, exist_ok=True)
                server_dir.mkdir(parents=True, exist_ok=True)
                print(f"[start] WSB block={block} arm={arm} pending={len(pending)}", flush=True)
                proc, identity = start_server(arm, args.vae_dir, server_dir, log_path,
                                              args.port, runtime_env)
                identity_path = server_dir / f"server_identity.json"
                atomic_json(identity_path, identity)
                # expected arm checks (same helper semantics as mechanism)
                from run_mechanism import identity_checks
                errs = identity_checks(identity, arm, vae_sha)
                if errs:
                    stop_process(proc)
                    raise RuntimeError(f"WSB identity validation failed: {errs}")
                from finalize_wsb_candidate import identity as _ident, stable_identity as _stable
                identity_digest = _ident(_stable(identity))
                identity_stable = _stable(identity)
                rfp = runtime_fingerprint.build(
                    identity,
                    campaign_rel=os.environ.get("YUE2_CAMPAIGN_REL", mode["campaign"]),
                    campaign_id=mode.get("campaign_id") or os.environ.get("YUE2_CAMPAIGN_ID"))
                atomic_json(state / "runtime_fingerprint.json", rfp)
                print(f"[runtime_fingerprint] {rfp['fingerprint_sha256']} nar={rfp['acceleration']['nar_backend']}", flush=True)
                append_jsonl(ledger / "identities.jsonl", {
                    "recorded_utc": utcnow(), "block": block, "arm": arm,
                    "identity_digest": identity_digest, "identity": identity,
                    "validation": "PASS"})
                try:
                    # one independent short warmup after each arm switch/restart
                    wdir = state / "warmups" / f"b{block:02d}_{arm}"
                    wdir.mkdir(parents=True, exist_ok=True)
                    wpeak = VramSampler()
                    wpeak.start()
                    t0 = time.perf_counter()
                    wstatus, wresp = http_json(base_url + "/v1/audio/generations", {
                        "style": warm_prompt["style"], "lyrics": warm_prompt["lyrics"],
                        "cot": "full", "cfg_scale": 1.0, "abc": None,
                        "seed": 999001, "ode_steps": 32, "abc_max_tokens": 128,
                        "semantic_max_tokens": 1024, "vae_core_frames": 1024,
                        "vae_halo_frames": 16, "output_path": str(wdir),
                        "output_file_name": "audio.wav", "id": f"warmup_b{block:02d}_{arm}"},
                        timeout=1200)
                    wwall = time.perf_counter() - t0
                    wv = wpeak.stop()
                    wok = wstatus == 200 and (wdir / "audio.wav").is_file()
                    append_jsonl(ledger / "warmups.jsonl", {
                        "timestamp_utc": utcnow(), "block": block, "arm": arm,
                        "status": "success" if wok else "failed", "http_status": wstatus,
                        "client_wall_s": round(wwall, 4), "peak_vram": wv,
                        "response": wresp, "warmup_shape": "ODE32 ABC128 SEM1024"})
                    print(f"  [warmup] {'ok' if wok else 'FAIL'} {wwall:.1f}s", flush=True)
                    if not wok:
                        raise RuntimeError("WSB warmup failed")
                    # remove warmup wav to save space (artifact hashes logged only for diagnostics)
                    (wdir / "audio.wav").unlink(missing_ok=True)
                    for s in pending:
                        b_only.assert_slots([s], "formal generation slot")
                        i = int(s["prompt_index"]); j = int(s["candidate_index"])
                        row = manifest_rows[i]
                        seed = (831001, 831019)[j] + i
                        assert int(s["seed"]) == seed
                        final_dir = state / "candidates" / arm / s["slot_id"]
                        partial = state / "candidates" / arm / (s["slot_id"] + ".partial")
                        if final_dir.exists():
                            # invalid final: quarantine, never delete
                            qdir = state / "quarantine" / f"{s['slot_id']}_{int(time.time())}"
                            qdir.parent.mkdir(parents=True, exist_ok=True)
                            final_dir.rename(qdir)
                        if partial.exists():
                            qdir = state / "quarantine" / f"{s['slot_id']}.partial_{int(time.time())}"
                            qdir.parent.mkdir(parents=True, exist_ok=True)
                            partial.rename(qdir)
                        partial.mkdir(parents=True)
                        payload = {
                            "style": row["style"], "lyrics": row["lyrics"],
                            "cot": "full", "cfg_scale": 1.0, "abc": None,
                            "seed": seed, "ode_steps": 32,
                            "abc_max_tokens": 4096, "semantic_max_tokens": 9000,
                            "vae_core_frames": 1024, "vae_halo_frames": 16,
                            "output_path": str(partial), "output_file_name": "audio.wav",
                            "artifacts_dir": str(partial / "artifacts"),
                            "id": s["slot_id"],
                        }
                        attempts = 0
                        last_err = None
                        ok = False
                        while attempts <= args.max_retries:
                            attempts += 1
                            vram = VramSampler()
                            vram.start()
                            started = utcnow()
                            t0 = time.perf_counter()
                            status, resp = http_json(base_url + "/v1/audio/generations",
                                                     payload, timeout=args.timeout)
                            wall = time.perf_counter() - t0
                            finished = utcnow()
                            vpeak = vram.stop()
                            response_path = partial / "response.json"
                            response_path.write_text(json.dumps(resp, indent=2, ensure_ascii=False) + "\n")
                            errs = []
                            if status != 200:
                                errs.append(f"http_{status}")
                            eff = resp.get("yue2_effective_request") if isinstance(resp, dict) else None
                            if not isinstance(eff, dict) or eff.get("cot") != "full" or eff.get("cfg_scale") != 1.0 or eff.get("external_abc") is not False or eff.get("seed") != seed:
                                errs.append("effective_request_mismatch")
                            rt = resp.get("yue2_runtime_identity") if isinstance(resp, dict) else None
                            ident_rt = (identity.get("worker_runtime") or {}).get("runtime") or {}
                            if not rt or rt.get("quant_dispatch") != ident_rt.get("quant_dispatch"):
                                errs.append("response_runtime_identity_mismatch")
                            if status == 200:
                                timing_chk = (resp.get("yue2_timing") or {}) if isinstance(resp, dict) else {}
                                for ph in ("abc", "semantic"):
                                    tph = timing_chk.get(ph) or {}
                                    if tph.get("attention") != "flash":
                                        errs.append(f"attention_not_flash:{ph}:{tph.get('attention')}")
                                    if tph.get("execution") != "cuda_graph":
                                        errs.append(f"execution_not_graph:{ph}:{tph.get('execution')}")
                                    if tph.get("sampler") != "deepselect_step_graph":
                                        errs.append(f"sampler_not_step_graph:{ph}:{tph.get('sampler')}")
                                if resp.get("yue2_nar_fast") is not True:
                                    errs.append("fast_nar_not_enabled")
                            if not (partial / "audio.wav").is_file():
                                errs.append("missing_audio")
                            if status == 200:
                                try:
                                    r = subprocess.run(
                                        [sys.executable, str(Q / "scripts" / "finalize_wsb_candidate.py"),
                                         "--candidate-dir", str(partial), "--arm", arm,
                                         "--prompt-index", str(i), "--candidate-index", str(j),
                                         "--seed", str(seed), "--slot-id", s["slot_id"],
                                         "--response-json", str(response_path),
                                         "--identity-json", str(identity_path),
                                         "--vae-release", "legacy",
                                         "--campaign-id", str(rfp["campaign_id"]),
                                         "--runtime-fingerprint", str(rfp["fingerprint_sha256"])],
                                        capture_output=True, text=True)
                                    if r.returncode != 0:
                                        errs.append(f"finalize:{r.stderr[-400:]}")
                                    else:
                                        fin = json.loads(r.stdout.strip().splitlines()[-1])
                                except Exception as exc:
                                    errs.append(f"finalize_exc:{type(exc).__name__}:{exc}")
                            else:
                                fin = None
                            attempt_rec = {
                                "timestamp_utc": utcnow(), "block": block, "arm": arm,
                                "prompt_index": i, "candidate_index": j, "seed": seed,
                                "slot_id": s["slot_id"], "attempt": attempts,
                                "status": "success" if not errs else "failed",
                                "errors": errs, "http_status": status,
                                "client_wall_s": round(wall, 6),
                                "started_utc": started, "finished_utc": finished,
                                "peak_vram": vpeak,
                            }
                            append_jsonl(ledger / "attempts.jsonl", attempt_rec)
                            if not errs:
                                # Persist the public record inside the candidate
                                # directory before the atomic directory rename.
                                # A crash after rename is then repairable from the
                                # committed public_record on restart.
                                res_partial = json.loads((partial / "result.json").read_text())
                                meta = {
                                    "schema": "yue2-qual-wsb-meta/1", "status": "success",
                                    "arm": arm, "block": block, "slot_ordinal": int(s["ordinal"]),
                                    "prompt_index": i, "candidate_index": j, "seed": seed,
                                    "pair_id": s["pair_id"], "slot_id": s["slot_id"],
                                    "attempts_used": attempts,
                                    "started_utc": started, "finished_utc": finished,
                                    "client_wall_s": round(wall, 6),
                                    "server_inference_s": resp.get("inference_time_s"),
                                    "peak_memory_mb": resp.get("peak_memory_mb"),
                                    "yue2_timing": resp.get("yue2_timing"),
                                    "yue2_stage_seconds": resp.get("yue2_stage_seconds"),
                                    "vae_decode_seconds": resp.get("yue2_vae_decode_seconds"),
                                    "vae_write_seconds": resp.get("yue2_vae_write_seconds"),
                                    "peak_vram": vpeak,
                                    "audio": res_partial["audio"],
                                    "stop": res_partial["stop"],
                                    "artifacts": {k: v["sha256"] for k, v in res_partial["artifacts"].items()},
                                    "identity_digest": identity_digest,
                                    "identity_digest_stable": identity_digest,
                                    "runtime_identity": rt,
                                    "effective_request": eff,
                                    "config_hash": sha256_file(partial / "config.json"),
                                    "canonical_config_fingerprint": res_partial.get("canonical_config_fingerprint"),
                                    "campaign_id": rfp["campaign_id"],
                                    "runtime_fingerprint": rfp["fingerprint_sha256"],
                                }
                                pub = public_run_record(meta)
                                atomic_json(partial / "public_record.json", pub)
                                os.sync()
                                partial.rename(final_dir)
                                ok = True
                                break
                            last_err = errs
                            print(f"  [FAIL {arm} {s['slot_id']} attempt {attempts}] {errs}", flush=True)
                            # prepare clean partial for retry
                            if partial.exists():
                                qdir = state / "quarantine" / f"{s['slot_id']}_try{attempts}_{int(time.time())}"
                                qdir.parent.mkdir(parents=True, exist_ok=True)
                                partial.rename(qdir)
                                partial.mkdir(parents=True)
                            time.sleep(3)
                        if not ok:
                            append_jsonl(ledger / "failures.jsonl", {
                                "timestamp_utc": utcnow(), "block": block, "arm": arm,
                                "prompt_index": i, "candidate_index": j, "seed": seed,
                                "slot_id": s["slot_id"], "attempts": attempts,
                                "errors": last_err})
                            continue
                        res = json.loads((final_dir / "result.json").read_text())
                        append_jsonl(ledger / "completed.jsonl", pub)
                        published_count += 1
                        batch_published_count += 1
                        print(f"  [ok #{published_count} (+{batch_published_count} this run)] {arm} {s['slot_id']} "
                              f"{wall:.1f}s audio={res['audio_seconds']:.1f}s "
                              f"stop={res['stop']['abc']['stop_reason']}/{res['stop']['semantic']['stop_reason']}", flush=True)
                        if batch_published_count == 1 or batch_published_count % 16 == 0:
                            append_jsonl(ledger / "publish_requests.jsonl", {
                                "timestamp_utc": utcnow(),
                                "reason": "first_valid_this_run" if batch_published_count == 1 else "count_16_this_run",
                                "batch_added": batch_published_count,
                                "completed_total": published_count})
                        if args.max_slots and batch_published_count >= args.max_slots:
                            raise SystemExit(0)
                finally:
                    stop_process(proc)
    finally:
        lock_path.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
