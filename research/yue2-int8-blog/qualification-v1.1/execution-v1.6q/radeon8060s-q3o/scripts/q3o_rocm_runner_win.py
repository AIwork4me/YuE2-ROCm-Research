#!/usr/bin/env python3
"""R3 control-plane runner (WSL2, CPU only): drives the FROZEN WildSongBench evaluator with the judge engine
swapped for the Windows-native bridge (`q3o_win_bridge.py`).

Sub-commands (drop-in for the v16q runner; same shape as D/scripts/q3o_rocm_runner.py)
  worker  <wsb_eval.py> _worker --metric q3o --jobs J
          Start the bridge server, wait for the Windows worker, then run the frozen worker path:
          verify_release -> verify_environment -> mot_infer.eval_worker.run(root, 'q3o', jobs).
  single  --manifest audio_manifest.jsonl --slots B_p020_c1[,...] --repeat R --out DIR
          Calibration: the frozen PaperQ3OScorer.score, R repeats per slot, against ONE persistent worker.
  verify  --out DIR     connect, write identity receipts, exit.

Windows compatibility patch (mission §5), explicit and journaled:
  * /proc memory sampling        -> /proc still exists in the WSL2 control plane (kept; the worker uses psutil/PDH)
  * os.killpg                    -> used by the supervisor only (WSL2 side, unchanged); the Windows worker is
                                   managed by PID through PowerShell Start-Process / Stop-Process
  * Bash launcher                -> kept on the WSL2 side; the Windows worker has a Python/PowerShell launcher
  * POSIX mmap / posix_fadvise   -> only the Windows worker touches the shards (Windows mmap ACCESS_READ; fadvise n/a)
  * device label                 -> the real runtime identity comes from the worker's HELLO (gpu, gcn arch, torch,
                                    hip, driver) and is written into every receipt
  * headless control plane       -> the frozen eval_worker.py calls torch.cuda.get_device_name() and
                                    torch.cuda.synchronize(); this process must not create a HIP/GPU-PV context
                                    while the native worker owns the GPU, so HIP_VISIBLE_DEVICES="" is set and those
                                    two functions are shimmed (get_device_name returns the worker's real GPU name).
Nothing else in the frozen evaluator is touched."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
import traceback
from pathlib import Path

REPO_SCRIPTS = Path(__file__).resolve().parent
EVALUATOR_ID = "wsb_metrics-2026.09.09.2-rocm101-patched-v14"
MODEL_IDENTITY = "Qwen/Qwen3-Omni-30B-A3B-Instruct@26291f793822fb6be9555850f06dfe95f2d7e695"


def utcnow() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _setup_paths(wsb_eval_py: Path) -> Path:
    root = wsb_eval_py.resolve().parent
    sys.path[:0] = [str(root), str(root / "src"), str(root / "vendor"), str(REPO_SCRIPTS)]
    os.environ.setdefault("FLASH_ATTENTION_TRITON_AMD_ENABLE", "TRUE")
    os.environ.setdefault("WSB_ROCM_TORCH_OVERRIDE", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("PYTHONNOUSERSITE", "1")
    return root


class _Journal:
    def __init__(self, path: Path):
        self.path = Path(path); self.path.parent.mkdir(parents=True, exist_ok=True); self._fh = self.path.open("a", encoding="utf-8")

    def __call__(self, event: dict):
        event = {"ts": utcnow(), **event}
        self._fh.write(json.dumps(event, ensure_ascii=False, default=str) + "\n"); self._fh.flush(); os.fsync(self._fh.fileno())

    def close(self):
        try:
            self._fh.close()
        except OSError:
            pass


def install_headless_shims(journal) -> dict:
    """No HIP/GPU-PV context in the control plane. Explicit, journaled, minimal."""
    import torch
    os.environ["HIP_VISIBLE_DEVICES"] = ""
    os.environ.setdefault("ROCR_VISIBLE_DEVICES", "")
    state = {"gpu_name": "AMD Radeon(TM) 8060S Graphics [Windows-native ROCm worker via R3 bridge; control plane headless]"}
    rec = {"event": "headless_shims", "HIP_VISIBLE_DEVICES": os.environ["HIP_VISIBLE_DEVICES"], "ROCR_VISIBLE_DEVICES": os.environ["ROCR_VISIBLE_DEVICES"],
           "torch": torch.__version__, "hip": torch.version.hip,
           "shimmed": {"torch.cuda.get_device_name": "returns the worker's real GPU name (set from HELLO)",
                        "torch.cuda.synchronize": "no-op (no CUDA work exists in this process)"}}
    torch.cuda.synchronize = lambda *a, **k: None
    torch.cuda.get_device_name = lambda *a, **k: state["gpu_name"]
    journal(rec)
    return state


def _host_mem():
    out = {}
    try:
        for l in open("/proc/self/status"):
            if l.startswith(("VmHWM", "VmRSS", "VmSwap")):
                k, v = l.split(":", 1); out[k] = int(v.split()[0])
    except OSError:
        pass
    return out


def _attach_engine_metrics(patch_info, journal):
    """Attach engine / full-audio / bridge evidence to every frozen scorer result (extends the v1.4/v16q runner)."""
    import wsb_q3o as _wsb_q3o
    _orig_score = _wsb_q3o.PaperQ3OScorer.score

    def _score_with_engine(self, row):
        res = _orig_score(self, row)
        inst = patch_info["get_instance"]()
        if isinstance(res, dict) and inst is not None:
            q = res.setdefault("q3o", {})
            em = dict(getattr(getattr(inst, "llm", None), "last_metrics", {}) or {})
            ev = dict(getattr(getattr(inst, "llm", None), "last_evidence", {}) or {})
            q["engine_metrics"] = em
            q["engine_variant"] = inst.engine_identity.get("variant")
            q["model_identity"] = MODEL_IDENTITY
            for k in ("input_samples", "sampling_rate", "input_audio_seconds", "feature_frames", "audio_frames", "generated_tokens", "finish_reason",
                      "truncated", "full_audio_no_truncation", "vram_peak_alloc_gib", "prompt_tokens", "seconds"):
                if k in em:
                    q.setdefault(k, em[k])
            q["runtime_fingerprint_sha256"] = ev.get("runtime_fingerprint_sha256")
            q["runtime_fingerprint"] = ev.get("runtime_fingerprint")
            q["driver_version"] = ev.get("driver_version")
            q["generated_token_ids"] = ev.get("token_ids")
            q["input_token_ids_sha256"] = ev.get("input_ids_sha256")
            q["prompt_sha256"] = ev.get("prompt_sha256")
            q["pcm_sha256"] = [p.get("sha256") for p in (ev.get("pcm_sha256") or [])]
            q["platform_canary"] = {"pre": ev.get("canary_pre"), "post": ev.get("canary_post"), "all_ok": ev.get("canary_all_ok")}
            q["platform_canary_all_ok"] = bool(ev.get("canary_all_ok"))
            q["audio_tower_guard_ok"] = bool((ev.get("audio_tower_guard") or {}).get("ok"))
            q["audio_tower_guard"] = ev.get("audio_tower_guard")
            q["sampling_as_executed"] = ev.get("sampling")
            q["evaluation_device"] = "AMD Radeon 8060S (gfx1151), Windows native ROCm, via R3 bridge (control plane WSL2 CPU)"
        return res

    _wsb_q3o.PaperQ3OScorer.score = _score_with_engine


# --------------------------------------------------------------------------- #
def _connect(journal, out: Path):
    import q3o_win_bridge
    port = int(os.environ["Q3O_WIN_PORT"]); token = Path(os.environ["Q3O_WIN_TOKEN_FILE"]).read_text(encoding="utf-8").strip()
    state = install_headless_shims(journal)
    server = q3o_win_bridge.BridgeServer(port, token, journal=journal, ready_file=str(out / "BRIDGE_LISTENING.json"))
    t0 = time.time()
    hello = server.wait_worker(timeout_s=float(os.environ.get("Q3O_WIN_WAIT_S", "3600")))
    state["gpu_name"] = f"{hello['runtime_fingerprint']['gpu']} [Windows-native ROCm {hello['runtime_fingerprint']['hip']} / torch {hello['runtime_fingerprint']['torch']} via R3 bridge]"
    (out / "WINDOWS_BRIDGE_HELLO.json").write_text(json.dumps(hello, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    journal({"event": "control_worker_ready", "wait_s": round(time.time() - t0, 1), "engine_variant": hello["engine_identity"]["variant"],
             "runtime_fingerprint_sha256": hello["runtime_fingerprint_sha256"]})
    return server, hello


def worker_main(argv: list[str]) -> int:
    wsb_eval_py = Path(argv[0]).resolve()
    root = _setup_paths(wsb_eval_py)
    args = argv[1:]
    assert args[0] == "_worker" and args[1] == "--metric" and args[2] == "q3o", f"unexpected worker argv: {args}"
    out = Path(os.environ["Q3O_WIN_OUT"]); out.mkdir(parents=True, exist_ok=True)
    journal = _Journal(out / "q3o_control_journal.jsonl")
    journal({"event": "control_worker_start", "pid": os.getpid(), "argv": args})
    import q3o_win_bridge
    server, hello = _connect(journal, out)
    patch_info = q3o_win_bridge.install_judge_patch_win(server, journal)
    import wsb_eval
    try:
        release = wsb_eval.verify_release()
        import argparse as _ap
        p = _ap.ArgumentParser(); p.add_argument("--metric"); p.add_argument("--jobs")
        a = p.parse_args(args[1:])
        wsb_eval.verify_environment(a.metric, Path(a.jobs).parent / (a.metric + ".environment.json"))
        _attach_engine_metrics(patch_info, journal)
        from mot_infer.eval_worker import run
        rc = run(root, a.metric, a.jobs)
        inst = patch_info["get_instance"]()
        journal({"event": "control_worker_exit", "rc": int(rc), "code_files": len(release["code_files"]), "bridge_requests": server.n_requests,
                 "host_mem": _host_mem(), "engine_variant": inst.engine_identity.get("variant")})
        return int(rc)
    except BaseException as exc:  # noqa: BLE001 - evidence first
        journal({"event": "control_worker_crash", "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()[-4000:], "host_mem": _host_mem()})
        raise
    finally:
        server.shutdown()
        journal.close()


def _load_engine(root: Path, server, hello, out: Path, journal):
    import torch
    import q3o_win_bridge
    patch = q3o_win_bridge.install_judge_patch_win(server, journal)
    from wsb_q3o import PaperQ3OScorer
    config = json.loads((root / "configs/evaluation.json").read_text())
    torch.manual_seed(config["seed"])
    t0 = time.time()
    scorer = PaperQ3OScorer(root, config)
    engine = patch["get_instance"]()
    print(f"[q3o-r3] scorer ready {time.time() - t0:.1f}s", flush=True)
    (out / "engine_identity.json").write_text(json.dumps({"control_plane": engine.engine_identity, "worker_hello": hello}, indent=1, default=str), encoding="utf-8")
    return scorer, engine, patch


def single_main(a) -> int:
    root = Path(a.wsb_root).resolve()
    _setup_paths(root / "wsb_eval.py")
    out = Path(a.out).resolve(); out.mkdir(parents=True, exist_ok=True)
    journal = _Journal(out / "q3o_single_journal.jsonl")
    server, hello = _connect(journal, out)
    scorer, engine, _ = _load_engine(root, server, hello, out, journal)
    _attach_engine_metrics({"get_instance": lambda: engine}, journal)
    rows = [json.loads(l) for l in Path(a.manifest).read_text().splitlines() if l.strip()]
    summary = []
    for slot in a.slots.split(","):
        slot = slot.strip()
        m = re.fullmatch(r"B_p(\d+)_c(\d+)", slot)
        row = next(r for r in rows if int(r["prompt_index"]) == int(m.group(1)) and int(r["candidate_index"]) == int(m.group(2)))
        sha = hashlib.sha256(Path(row["audio_path"]).read_bytes()).hexdigest()
        assert sha == row["audio_sha256"], f"audio hash mismatch for {row['id']}"
        for attempt in range(1, a.repeat + 1):
            t1 = time.perf_counter()
            result = scorer.score(row)
            wall = time.perf_counter() - t1
            lm = dict(engine.llm.last_metrics or {}); ev = dict(engine.llm.last_evidence or {})
            receipt = {"schema": "yue2-r3-q3o-single/1", "slot_id": slot, "id": row["id"], "attempt": attempt, "audio_sha256": sha, "wall_seconds": round(wall, 2),
                       "engine_last_metrics": lm, "bridge_evidence": {k: v for k, v in ev.items() if k not in ("input_ids",)}, "host_mem": _host_mem(), "result": result}
            (out / f"single_{slot}_attempt{attempt}.json").write_text(json.dumps(receipt, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
            q = result.get("q3o") or {}
            journal({"event": "single_score", "id": row["id"], "slot_id": slot, "attempt": attempt, "status": result.get("status"), "score_0_5": (result.get("scores") or {}).get("q3o"),
                     "wall_seconds": round(wall, 2), "engine": lm, "canary_all_ok": ev.get("canary_all_ok")})
            print(f"[q3o-r3] {slot} attempt {attempt}: status={result.get('status')} q3o={(result.get('scores') or {}).get('q3o')} gen={lm.get('generated_tokens')} "
                  f"prompt={lm.get('prompt_tokens')} finish={lm.get('finish_reason')} frames={lm.get('feature_frames')} canary={ev.get('canary_all_ok')} wall={wall:.1f}s", flush=True)
            summary.append({"slot_id": slot, "attempt": attempt, "status": result.get("status"), "score_0_5": (result.get("scores") or {}).get("q3o"),
                            "dimensions": {k: v.get("score") for k, v in (q.get("dimensions") or {}).items()},
                            "prompt_tokens": lm.get("prompt_tokens"), "generated_tokens": lm.get("generated_tokens"), "finish_reason": lm.get("finish_reason"),
                            "input_samples": lm.get("input_samples"), "feature_frames": lm.get("feature_frames"), "audio_seconds": lm.get("input_audio_seconds"),
                            "vram_peak_alloc_gib": lm.get("vram_peak_alloc_gib"), "seconds": lm.get("seconds"), "wall_seconds": round(wall, 2),
                            "prompt_sha256": ev.get("prompt_sha256"), "input_ids_sha256": ev.get("input_ids_sha256"), "token_ids_sha256": hashlib.sha256(json.dumps(ev.get("token_ids")).encode()).hexdigest(),
                            "canary_all_ok": ev.get("canary_all_ok"), "runtime_fingerprint_sha256": ev.get("runtime_fingerprint_sha256")})
    (out / f"summary_{a.tag}.json").write_text(json.dumps({"schema": "yue2-r3-q3o-single-summary/1", "engine_variant": engine.engine_identity["variant"],
                                                           "runtime_fingerprint_sha256": engine.engine_identity.get("runtime_fingerprint_sha256"), "rows": summary,
                                                           "host_mem_final": _host_mem()}, indent=1, default=str), encoding="utf-8")
    server.shutdown(); journal.close()
    print("[q3o-r3] SINGLE_DONE", flush=True)
    return 0


def verify_main(a) -> int:
    root = Path(a.wsb_root).resolve()
    _setup_paths(root / "wsb_eval.py")
    out = Path(a.out).resolve(); out.mkdir(parents=True, exist_ok=True)
    journal = _Journal(out / "q3o_verify_journal.jsonl")
    server, hello = _connect(journal, out)
    scorer, engine, _ = _load_engine(root, server, hello, out, journal)
    pong = server.ping()
    (out / "VERIFY.json").write_text(json.dumps({"schema": "yue2-r3-q3o-verify/1", "pong": pong, "engine": engine.engine_identity}, indent=1, default=str), encoding="utf-8")
    server.shutdown(); journal.close()
    print("[q3o-r3] VERIFY_DONE", json.dumps({"variant": engine.engine_identity.get("variant"), "pong": pong}), flush=True)
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("worker"); w.add_argument("rest", nargs=argparse.REMAINDER)
    s = sub.add_parser("single")
    s.add_argument("--wsb-root", required=True); s.add_argument("--manifest", required=True)
    s.add_argument("--slots", required=True); s.add_argument("--repeat", type=int, default=1)
    s.add_argument("--out", required=True); s.add_argument("--tag", default="single")
    v = sub.add_parser("verify"); v.add_argument("--wsb-root", required=True); v.add_argument("--out", required=True)
    a = p.parse_args()
    if a.cmd == "worker":
        return worker_main(a.rest)
    if a.cmd == "single":
        return single_main(a)
    return verify_main(a)


if __name__ == "__main__":
    raise SystemExit(main())
