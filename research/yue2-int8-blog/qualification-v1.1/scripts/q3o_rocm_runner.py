#!/usr/bin/env python3
"""Worker entrypoint that swaps the frozen Q3O judge engine to the ROCm port.

Invoked (by the generated per-python launcher) exactly the way
`wsb_eval.py score ... --per-python <launcher>` invokes a python:

    q3o_rocm_runner.py worker <wsb_eval.py> _worker --metric q3o --jobs J

Everything downstream of the engine is frozen official code:
verify_release / verify_environment / mot_infer.eval_worker.run / the
PaperQ3OScorer itself (frozen weights, official parsing, madmom key worker).

Also provides:
    q3o_rocm_runner.py single --arm-dir RUN --output-dir OUT [--candidate ID]
        [--repeat N] [--placement hybrid|layered]
    a real-audio single-song closed loop used by the M3 smoke gate.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

REPO_SCRIPTS = Path(__file__).resolve().parent


def _setup_paths(wsb_eval_py: Path) -> Path:
    root = wsb_eval_py.resolve().parent
    sys.path[:0] = [str(root), str(root / "src"), str(root / "vendor"), str(REPO_SCRIPTS)]
    os.environ.setdefault("FLASH_ATTENTION_TRITON_AMD_ENABLE", "TRUE")
    return root


def _load_cfg_from_model(root: Path) -> dict:
    assets = json.loads((root / "configs/evaluation_assets.json").read_text())
    snap = root / assets["models"]["q3o"]["path"]
    cfg = json.loads((snap / "config.json").read_text())["thinker_config"]["text_config"]
    audio = json.loads((snap / "config.json").read_text())["thinker_config"]["audio_config"]
    tower = (
        audio["encoder_layers"]
        * (4 * audio["d_model"] * audio["d_model"] + 2 * audio["d_model"] * audio["encoder_ffn_dim"])
        + audio["d_model"] * audio["downsample_hidden_size"]
    )
    return {
        "num_hidden_layers": cfg["num_hidden_layers"],
        "hidden_size": cfg["hidden_size"],
        "moe_intermediate_size": cfg["moe_intermediate_size"],
        "num_experts": cfg["num_experts"],
        "num_attention_heads": cfg["num_attention_heads"],
        "num_key_value_heads": cfg["num_key_value_heads"],
        "head_dim": cfg["head_dim"],
        "vocab_size": cfg["vocab_size"],
        "audio_tower_bytes": int(tower * 2),
    }


def build_placement(root: Path, mode: str, reserve_gib: float | None = None):
    """Placement from a live free-VRAM probe.

    Defaults (tuned on the W7900 against the longest 360 s WSB song, whose
    audio-tower conv workspace is the peak transient): 4.0 GiB reserve for
    `layered`, 4.5 GiB for `hybrid` (its dense parts of ALL layers live on
    GPU, so it needs one fewer resident expert layer for the same margin).
    """
    import torch

    if reserve_gib is None:
        reserve_gib = float(os.environ.get("Q3O_RESERVE_GIB", "4.5" if mode == "hybrid" else "4.0"))
    free, total = torch.cuda.mem_get_info()
    cfg = _load_cfg_from_model(root)
    plan = __import__("q3o_rocm_engine").plan_placement(
        cfg, free, mode, reserve_bytes=int(reserve_gib * 1024**3)
    )
    plan["cfg"] = cfg
    plan["vram_probe"] = {"free": int(free), "total": int(total)}
    return plan


class _Journal:
    """Append-only, fsync-per-line journal shared by runner + engine."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = self.path.open("a", encoding="utf-8")

    def __call__(self, event: dict):
        event = {"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **event}
        self._fh.write(json.dumps(event, ensure_ascii=False, default=str) + "\n")
        self._fh.flush()
        os.fsync(self._fh.fileno())

    def close(self):
        try:
            self._fh.close()
        except OSError:
            pass


def worker_main(argv: list[str]) -> int:
    wsb_eval_py = Path(argv[0]).resolve()
    root = _setup_paths(wsb_eval_py)
    args = argv[1:]
    assert args[0] == "_worker", f"unexpected worker argv: {args}"
    mode = os.environ.get("Q3O_PLACEMENT_MODE", "layered")
    journal = _Journal(Path(os.environ.get("Q3O_JOURNAL", root / ".cache/q3o_journal.jsonl")))
    patch_info = None
    if len(args) >= 3 and args[1] == "--metric" and args[2] == "q3o":
        placement = build_placement(root, mode)
        engine_mod = __import__("q3o_rocm_engine")
        patch_info = engine_mod.install_judge_patch(placement=placement, journal=journal)
        journal({
            "event": "worker_start",
            "pid": os.getpid(),
            "placement": {k: v for k, v in placement.items() if k != "device_map"},
            "device_map": placement["device_map"],
            "env": {
                "FLASH_ATTENTION_TRITON_AMD_ENABLE": os.environ.get("FLASH_ATTENTION_TRITON_AMD_ENABLE"),
                "PYTORCH_CUDA_ALLOC_CONF": os.environ.get("PYTORCH_CUDA_ALLOC_CONF"),
                "WSB_ROCM_TORCH_OVERRIDE": os.environ.get("WSB_ROCM_TORCH_OVERRIDE"),
                "Q3O_PLACEMENT_MODE": mode,
            },
        })
    import wsb_eval

    try:
        release = wsb_eval.verify_release()
        import argparse as _ap

        p = _ap.ArgumentParser()
        p.add_argument("--metric")
        p.add_argument("--jobs")
        a = p.parse_args(args[1:])
        wsb_eval.verify_environment(a.metric, Path(a.jobs).parent / (a.metric + ".environment.json"))
        if patch_info is not None:
            # Attach engine/full-audio receipts to every frozen scorer result
            # so the public Q3O record carries audio duration, input samples,
            # valid feature frames, truncation, finish reason and identity.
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
                    q["model_identity"] = (
                        "Qwen/Qwen3-Omni-30B-A3B-Instruct@"
                        "26291f793822fb6be9555850f06dfe95f2d7e695")
                    for k in ("input_samples", "sampling_rate", "input_audio_seconds",
                              "feature_frames", "audio_frames", "generated_tokens",
                              "finish_reason", "truncated", "full_audio_no_truncation",
                              "vram_peak_alloc_gib"):
                        if k in em:
                            q.setdefault(k, em[k])
                return res

            _wsb_q3o.PaperQ3OScorer.score = _score_with_engine
        from mot_infer.eval_worker import run

        rc = run(root, a.metric, a.jobs)
        journal({"event": "worker_exit", "rc": int(rc), "code_files": len(release["code_files"])})
        return int(rc)
    except BaseException as exc:  # noqa: BLE001 - evidence first
        journal({"event": "worker_crash", "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()[-4000:]})
        raise
    finally:
        journal.close()


def single_main(args) -> int:
    root = Path(args.wsb_root).resolve()
    sys.path[:0] = [str(root), str(root / "src"), str(root / "vendor"), str(REPO_SCRIPTS)]
    os.environ["FLASH_ATTENTION_TRITON_AMD_ENABLE"] = "TRUE"
    os.environ.setdefault("WSB_ROCM_TORCH_OVERRIDE", "1")
    out = Path(args.output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    journal = _Journal(out / "q3o_single_journal.jsonl")

    manifest = [json.loads(l) for l in (Path(args.arm_dir) / "additional/audio_manifest.jsonl").read_text().splitlines() if l.strip()]
    rows = {r["id"]: r for r in manifest}
    if args.candidate:
        row = rows[args.candidate]
    else:
        row = sorted(rows.values(), key=lambda r: r["id"])[0]
    import hashlib

    sha = hashlib.sha256(Path(row["audio_path"]).read_bytes()).hexdigest()
    assert sha == row["audio_sha256"], f"audio hash mismatch for {row['id']}"

    placement = build_placement(root, args.placement)
    engine_mod = __import__("q3o_rocm_engine")
    patch = engine_mod.install_judge_patch(placement=placement, journal=journal)
    from wsb_q3o import PaperQ3OScorer

    config = json.loads((root / "configs/evaluation.json").read_text())
    import torch

    sys.path[:0] = [str(REPO_SCRIPTS)]
    from gpu_lock import gpu_ownership

    with gpu_ownership(f"q3o48g-single-{Path(args.arm_dir).name}", wait_s=3600):
        torch.manual_seed(config["seed"])
        print(f"[q3o-single] scoring {row['id']} placement={args.placement} repeat={args.repeat}", flush=True)
        scorer = PaperQ3OScorer(root, config)
        engine = patch["get_instance"]()
        engine_receipt = {
            "engine": engine.engine_identity,
            "patch": {k: v for k, v in patch.items() if k != "get_instance"},
            "placement": {k: v for k, v in placement.items() if k != "device_map"},
            "row": {k: row[k] for k in ("id", "prompt_index", "candidate_index", "seed", "clip_id", "lang", "control_lang")},
            "audio_sha256": sha,
            "torch": torch.__version__,
            "hip": torch.version.hip,
            "gpu": torch.cuda.get_device_name(0),
        }
        (out / "engine_identity.json").write_text(json.dumps(engine_receipt, indent=1, ensure_ascii=False, default=str))
        for attempt in range(1, args.repeat + 1):
            t0 = time.perf_counter()
            result = scorer.score(row)
            wall = time.perf_counter() - t0
            free, _total = torch.cuda.mem_get_info()
            receipt = {
                "attempt": attempt,
                "wall_seconds": round(wall, 2),
                "engine_last_metrics": engine.llm.last_metrics,
                "stream_stats": {str(k): v.stats for k, v in engine.streamed.items()},
                "vram_free_after_bytes": int(free),
                "result": result,
            }
            (out / f"single_{row['id']}_attempt{attempt}.json").write_text(
                json.dumps(receipt, indent=1, ensure_ascii=False, default=str)
            )
            journal({
                "event": "single_score",
                "id": row["id"],
                "attempt": attempt,
                "status": result.get("status"),
                "score_0_5": (result.get("scores") or {}).get("q3o"),
                "wall_seconds": round(wall, 2),
                "engine": engine.llm.last_metrics,
            })
            print(
                f"[q3o-single] attempt {attempt}: status={result.get('status')} "
                f"q3o={(result.get('scores') or {}).get('q3o')} wall={wall:.1f}s",
                flush=True,
            )
    journal.close()
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("worker")
    w.add_argument("rest", nargs=argparse.REMAINDER)
    s = sub.add_parser("single")
    s.add_argument("--wsb-root", required=True)
    s.add_argument("--arm-dir", required=True)
    s.add_argument("--output-dir", required=True)
    s.add_argument("--candidate")
    s.add_argument("--repeat", type=int, default=1)
    s.add_argument("--placement", choices=["layered", "hybrid"], default="layered")
    args = p.parse_args()
    if args.cmd == "worker":
        return worker_main(args.rest)
    return single_main(args)


if __name__ == "__main__":
    raise SystemExit(main())
