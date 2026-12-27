#!/usr/bin/env python3
"""8060S Q3O runner: swaps the frozen WildSongBench Q3O judge engine to the ROCm resident engine.

Sub-commands
  worker  <wsb_eval.py> _worker --metric q3o --jobs J
          Drop-in for the frozen `_worker` invocation (used through the per-python launcher),
          exactly like D/scripts/q3o_rocm_runner.py: verify_release -> verify_environment ->
          mot_infer.eval_worker.run(root, 'q3o', jobs) with the judge engine swapped. Engine
          metrics (prompt/generated tokens, finish reason, VRAM peak, full-audio receipts) are
          attached to every frozen scorer result.
  single  --manifest audio_manifest.jsonl --slots B_p020_c1[,...] --repeat R --out DIR
          Calibration loop: model loaded ONCE, each slot scored R times through the frozen
          PaperQ3OScorer.score; per-attempt receipts, memory timeline and device map.
  verify  --out DIR
          Load the model through the frozen scorer, write device map / placement / memory
          receipts, exit without scoring.

Everything downstream of the engine is frozen official code (wsb_eval.py + vendor/wsb_q3o.py +
mot_infer/eval_worker.py at the hash-gated v14 evaluator identity).
"""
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


def _load_cfg_from_model(root: Path) -> dict:
    """Same thinker-size arithmetic as the frozen runner (q3o_rocm_runner._load_cfg_from_model)."""
    assets = json.loads((root / "configs/evaluation_assets.json").read_text())
    snap = root / assets["models"]["q3o"]["path"]
    full = json.loads((snap / "config.json").read_text())
    cfg = full["thinker_config"]["text_config"]
    audio = full["thinker_config"]["audio_config"]
    tower = (audio["encoder_layers"] * (4 * audio["d_model"] * audio["d_model"] + 2 * audio["d_model"] * audio["encoder_ffn_dim"])
             + audio["d_model"] * audio["downsample_hidden_size"])
    return {k: cfg[k] for k in ("num_hidden_layers", "hidden_size", "moe_intermediate_size", "num_experts",
                                 "num_attention_heads", "num_key_value_heads", "head_dim", "vocab_size")} | {"audio_tower_bytes": int(tower * 2)}


def build_placement(root: Path, mode: str, budget_path: str | None = None):
    """Unified-memory placement from a live GPU-pool probe (never adds host RAM to the GPU pool)."""
    import torch
    free, total = torch.cuda.mem_get_info()
    cfg = _load_cfg_from_model(root)
    import q3o_rocm_engine_v16q as eng
    plan = eng.plan_placement_v16q(cfg, free, total, mode=(mode or "auto"),
                                   reserve_gib=float(os.environ.get("Q3O_RESERVE_GIB", "8.0")))
    plan["cfg"] = cfg
    plan["vram_probe"] = {"free": int(free), "total": int(total), "arch": torch.cuda.get_device_properties(0).gcnArchName,
                          "device": torch.cuda.get_device_name(0)}
    if budget_path:
        Path(budget_path).parent.mkdir(parents=True, exist_ok=True)
        Path(budget_path).write_text(json.dumps({
            "schema": "yue2-v16q-q3o-memory-budget/1", "recorded_utc": utcnow(), "mode": plan["mode"],
            "vram_probe": plan["vram_probe"], "receipt": plan["receipt"],
            "resident_layers": plan["resident_layers"], "streamed_layers": plan["streamed_layers"],
            "cpu_offload": plan["mode"] == "hybrid", "disk_offload": plan["mode"] == "hybrid_disk",
            "cpu_offload_kind": "pinned host expert buffers" if plan["mode"] == "hybrid" else None,
            "disk_offload_kind": "mmap safetensors expert store" if plan["mode"] == "hybrid_disk" else None,
            "reserve_gib": plan["receipt"].get("reserve_gib"),
            "placement_source": "plan_placement_v16q: min(mem_get_info free, Q3O_USABLE_POOL_GIB measured cliff); host RAM not added",
            "reserve_gib_env": os.environ.get("Q3O_RESERVE_GIB"), "usable_pool_gib_env": os.environ.get("Q3O_USABLE_POOL_GIB", "50 (default)"),
            "receipt": plan["receipt"],
        }, indent=1, default=str))
    return plan


class _Journal:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = self.path.open("a", encoding="utf-8")

    def __call__(self, event: dict):
        event = {"ts": utcnow(), **event}
        self._fh.write(json.dumps(event, ensure_ascii=False, default=str) + "\n")
        self._fh.flush()
        os.fsync(self._fh.fileno())

    def close(self):
        try:
            self._fh.close()
        except OSError:
            pass


def _host_mem():
    out = {}
    for l in open("/proc/self/status"):
        if l.startswith(("VmHWM", "VmRSS", "VmSwap")):
            k, v = l.split(":", 1)
            out[k] = int(v.split()[0])
    return out


def _attach_engine_metrics(patch_info):
    """Attach engine/full-audio receipts to every frozen scorer result (same as the v1.4 runner)."""
    import wsb_q3o as _wsb_q3o
    _orig_score = _wsb_q3o.PaperQ3OScorer.score

    def _score_with_engine(self, row):
        res = _orig_score(self, row)
        inst = patch_info["get_instance"]()
        if isinstance(res, dict) and inst is not None:
            q = res.setdefault("q3o", {})
            em = dict(getattr(getattr(inst, "llm", None), "last_metrics", {}) or {})
            q["engine_metrics"] = em
            q["engine_variant"] = inst.engine_identity.get("variant")
            q["model_identity"] = MODEL_IDENTITY
            for k in ("input_samples", "sampling_rate", "input_audio_seconds", "feature_frames", "audio_frames",
                      "generated_tokens", "finish_reason", "truncated", "full_audio_no_truncation", "vram_peak_alloc_gib",
                      "prompt_tokens", "seconds"):
                if k in em:
                    q.setdefault(k, em[k])
        return res

    _wsb_q3o.PaperQ3OScorer.score = _score_with_engine


# --------------------------------------------------------------------------- #
def worker_main(argv: list[str]) -> int:
    wsb_eval_py = Path(argv[0]).resolve()
    root = _setup_paths(wsb_eval_py)
    args = argv[1:]
    assert args[0] == "_worker", f"unexpected worker argv: {args}"
    mode = os.environ.get("Q3O_PLACEMENT_MODE", "auto")
    journal = _Journal(Path(os.environ.get("Q3O_JOURNAL", root / ".cache/q3o_journal.jsonl")))
    timeline = os.environ.get("Q3O_TIMELINE", str(root / ".cache/q3o_memory_timeline.csv"))
    budget = os.environ.get("Q3O_MEMORY_BUDGET", "")
    patch_info = None
    if len(args) >= 3 and args[1] == "--metric" and args[2] == "q3o":
        placement = build_placement(root, mode, budget or None)
        journal({"event": "worker_start", "pid": os.getpid(),
                 "placement": {k: v for k, v in placement.items() if k != "device_map"},
                 "device_map": placement["device_map"],
                 "env": {"FLASH_ATTENTION_TRITON_AMD_ENABLE": os.environ.get("FLASH_ATTENTION_TRITON_AMD_ENABLE"),
                         "PYTORCH_CUDA_ALLOC_CONF": os.environ.get("PYTORCH_CUDA_ALLOC_CONF"),
                         "WSB_ROCM_TORCH_OVERRIDE": os.environ.get("WSB_ROCM_TORCH_OVERRIDE"),
                         "Q3O_PLACEMENT_MODE": mode, "Q3O_RESERVE_GIB": os.environ.get("Q3O_RESERVE_GIB")}})
        engine_mod = __import__("q3o_rocm_engine_v16q")
        patch_info = engine_mod.install_judge_patch_v16q(placement=placement, journal=journal, timeline_path=timeline)
    import wsb_eval
    try:
        release = wsb_eval.verify_release()
        import argparse as _ap
        p = _ap.ArgumentParser(); p.add_argument("--metric"); p.add_argument("--jobs")
        a = p.parse_args(args[1:])
        wsb_eval.verify_environment(a.metric, Path(a.jobs).parent / (a.metric + ".environment.json"))
        if patch_info is not None:
            _attach_engine_metrics(patch_info)
        from mot_infer.eval_worker import run
        rc = run(root, a.metric, a.jobs)
        inst = patch_info["get_instance"]() if patch_info else None
        journal({"event": "worker_exit", "rc": int(rc), "code_files": len(release["code_files"]),
                 "timeline_peak": (inst.stop_timeline() if inst is not None else None),
                 "host_mem": _host_mem()})
        return int(rc)
    except BaseException as exc:  # noqa: BLE001 - evidence first
        journal({"event": "worker_crash", "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()[-4000:],
                 "host_mem": _host_mem()})
        raise
    finally:
        journal.close()


# --------------------------------------------------------------------------- #
def _load_engine(root: Path, placement, out: Path, journal):
    """Construct the frozen PaperQ3OScorer (which builds the patched judge) and write identity receipts."""
    import torch
    import q3o_rocm_engine_v16q as eng
    patch = eng.install_judge_patch_v16q(placement=placement, journal=journal, timeline_path=str(out / "Q3O_MEMORY_TIMELINE.csv"))
    from wsb_q3o import PaperQ3OScorer
    config = json.loads((root / "configs/evaluation.json").read_text())
    torch.manual_seed(config["seed"])
    t0 = time.time()
    scorer = PaperQ3OScorer(root, config)
    engine = patch["get_instance"]()
    print(f"[q3o-v16q] scorer ready {time.time()-t0:.1f}s load_seconds={engine.load_seconds}", flush=True)
    (out / "Q3O_DEVICE_MAP.json").write_text(json.dumps(engine.device_map_receipt, indent=1, default=str))
    (out / "engine_identity.json").write_text(json.dumps({
        "engine": engine.engine_identity, "placement": {k: v for k, v in placement.items() if k != "device_map"},
        "torch": torch.__version__, "hip": torch.version.hip, "gpu": torch.cuda.get_device_name(0),
        "gcn_arch": torch.cuda.get_device_properties(0).gcnArchName, "host_mem_after_load": _host_mem()}, indent=1, default=str))
    return scorer, engine, patch


def _write_placement_verification(out: Path, placement, engine, peak):
    import torch
    d = engine.device_map_receipt
    (out / "Q3O_PLACEMENT_VERIFICATION.json").write_text(json.dumps({
        "schema": "yue2-v16q-q3o-placement-verification/1", "recorded_utc": utcnow(),
        "placement_mode": placement["mode"], "resident_layers": placement["resident_layers"], "streamed_layers": placement["streamed_layers"],
        "cpu_offload": placement["mode"] == "hybrid", "disk_offload": placement["mode"] == "hybrid_disk",
        "reserve_gib": (placement.get("receipt") or {}).get("reserve_gib"),
        "n_moe_layers": d["n_moe_layers"],
        "n_moe_layers_all_experts_and_dense_on_gpu": d["n_moe_layers_all_experts_and_dense_on_gpu"],
        "n_moe_blocks_frozen_deterministic_forward": d["n_moe_blocks_frozen_deterministic_forward"],
        "all_parameters_bfloat16": d["all_parameters_bfloat16"],
        "tensor_device_totals_bytes": d["tensor_device_totals_bytes"],
        "timeline_peak": peak, "host_mem_after_load": _host_mem(),
        "gpu": torch.cuda.get_device_name(0), "gcn_arch": torch.cuda.get_device_properties(0).gcnArchName,
    }, indent=1, default=str))


def single_main(a) -> int:
    root = Path(a.wsb_root).resolve()
    _setup_paths(root / "wsb_eval.py")
    out = Path(a.out).resolve(); out.mkdir(parents=True, exist_ok=True)
    import torch
    journal = _Journal(out / "q3o_single_journal.jsonl")
    placement = build_placement(root, a.placement, str(out / "Q3O_MEMORY_BUDGET.json"))
    print(f"[q3o-v16q] placement={placement['mode']} resident={placement['resident_layers']} "
          f"streamed={len(placement['streamed_layers'])} receipt={json.dumps(placement['receipt'])}", flush=True)
    scorer, engine, _ = _load_engine(root, placement, out, journal)
    _attach_engine_metrics({"get_instance": lambda: engine})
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
            lm = dict(engine.llm.last_metrics or {})
            free, _ = torch.cuda.mem_get_info()
            receipt = {"schema": "yue2-v16q-q3o-single/1", "slot_id": slot, "id": row["id"], "attempt": attempt,
                       "audio_sha256": sha, "wall_seconds": round(wall, 2), "engine_last_metrics": lm,
                       "vram_free_after_bytes": int(free), "vram_max_allocated": int(torch.cuda.max_memory_allocated()),
                       "host_mem": _host_mem(), "result": result}
            (out / f"single_{slot}_attempt{attempt}.json").write_text(json.dumps(receipt, indent=1, ensure_ascii=False, default=str))
            journal({"event": "single_score", "id": row["id"], "slot_id": slot, "attempt": attempt, "status": result.get("status"),
                     "score_0_5": (result.get("scores") or {}).get("q3o"), "wall_seconds": round(wall, 2), "engine": lm})
            print(f"[q3o-v16q] {slot} attempt {attempt}: status={result.get('status')} q3o={(result.get('scores') or {}).get('q3o')} "
                  f"gen={lm.get('generated_tokens')} prompt={lm.get('prompt_tokens')} finish={lm.get('finish_reason')} wall={wall:.1f}s", flush=True)
            summary.append({"slot_id": slot, "attempt": attempt, "status": result.get("status"), "score_0_5": (result.get("scores") or {}).get("q3o"),
                            "prompt_tokens": lm.get("prompt_tokens"), "generated_tokens": lm.get("generated_tokens"),
                            "finish_reason": lm.get("finish_reason"), "input_samples": lm.get("input_samples"),
                            "feature_frames": lm.get("feature_frames"), "audio_seconds": lm.get("input_audio_seconds"),
                            "vram_peak_alloc_gib": lm.get("vram_peak_alloc_gib"), "seconds": lm.get("seconds"), "wall_seconds": round(wall, 2)})
    peak = engine.stop_timeline()
    _write_placement_verification(out, placement, engine, peak)
    (out / f"summary_{a.tag}.json").write_text(json.dumps({"schema": "yue2-v16q-q3o-single-summary/1", "placement": placement["mode"],
                                                          "engine_variant": engine.engine_identity["variant"], "rows": summary,
                                                          "timeline_peak": peak, "host_mem_final": _host_mem()}, indent=1, default=str))
    journal.close()
    print("[q3o-v16q] SINGLE_DONE", flush=True)
    return 0


def verify_main(a) -> int:
    root = Path(a.wsb_root).resolve()
    _setup_paths(root / "wsb_eval.py")
    out = Path(a.out).resolve(); out.mkdir(parents=True, exist_ok=True)
    journal = _Journal(out / "q3o_verify_journal.jsonl")
    placement = build_placement(root, a.placement, str(out / "Q3O_MEMORY_BUDGET.json"))
    print(f"[q3o-v16q] placement={placement['mode']} resident={placement['resident_layers']} receipt={json.dumps(placement['receipt'])}", flush=True)
    scorer, engine, _ = _load_engine(root, placement, out, journal)
    peak = engine.stop_timeline()
    _write_placement_verification(out, placement, engine, peak)
    d = engine.device_map_receipt
    journal.close()
    print("[q3o-v16q] VERIFY_DONE", json.dumps({k: d[k] for k in ("n_moe_layers", "n_moe_layers_all_experts_and_dense_on_gpu",
                                                                 "n_moe_blocks_frozen_deterministic_forward", "all_parameters_bfloat16",
                                                                 "tensor_device_totals_bytes")}), flush=True)
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("worker"); w.add_argument("rest", nargs=argparse.REMAINDER)
    s = sub.add_parser("single")
    s.add_argument("--wsb-root", required=True); s.add_argument("--manifest", required=True)
    s.add_argument("--slots", required=True); s.add_argument("--repeat", type=int, default=1)
    s.add_argument("--out", required=True); s.add_argument("--tag", default="single")
    # placement default follows Q3O_PLACEMENT_MODE (the same env the worker and the supervisor use)
    s.add_argument("--placement", default=os.environ.get("Q3O_PLACEMENT_MODE", "auto"))
    v = sub.add_parser("verify"); v.add_argument("--wsb-root", required=True); v.add_argument("--out", required=True)
    v.add_argument("--placement", default=os.environ.get("Q3O_PLACEMENT_MODE", "auto"))
    a = p.parse_args()
    if a.cmd == "worker":
        return worker_main(a.rest)
    if a.cmd == "single":
        return single_main(a)
    return verify_main(a)


if __name__ == "__main__":
    raise SystemExit(main())
