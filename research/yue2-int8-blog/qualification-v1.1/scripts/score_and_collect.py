#!/usr/bin/env python3
"""Run builds adapters, invokes frozen wsb_eval.py, projects scores."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

Q = Path(__file__).resolve().parents[1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state-root", type=Path, required=True)
    ap.add_argument("--scores-root", type=Path, default=None)
    ap.add_argument("--eval-root", type=Path,
                    default=Path(os.environ.get("WSB_EVAL_ROOT", "evaluator/wsb_eval_rocm")))
    ap.add_argument("--metrics", default="per,songbench,mulan,allmusiccaps")
    ap.add_argument("--arms", default="A,B")
    ap.add_argument("--mode", default="shard")
    ap.add_argument("--per-python", type=Path, default=None)
    ap.add_argument("--eval-python", type=Path, default=None)
    ap.add_argument("--no-collect", action="store_true")
    args = ap.parse_args()
    state = args.state_root
    scores_root = args.scores_root or (state / "scores")
    scores_root.mkdir(parents=True, exist_ok=True)
    eval_root = args.eval_root
    metrics_py = args.per_python or (eval_root / ".venvs/metrics/bin/python")
    eval_py = args.eval_python or (eval_root / ".venvs/eval/bin/python")
    arm_inputs = {}
    for arm in args.arms.split(","):
        arm = arm.strip()
        if not arm:
            continue
        inp = state / f"evaluation_inputs_{arm}.jsonl"
        adapter_root = state / "eval_views" / arm if arm == "B" else None
        adapter_manifest = state / "eval_views" / f"adapter_manifests_{arm}.jsonl" if arm == "B" else None
        cmd = [sys.executable, str(Q / "scripts" / "build_eval_inputs.py"),
               "--state-root", str(state), "--arm", arm, "--out", str(inp)]
        if adapter_root:
            cmd += ["--adapter-root", str(adapter_root),
                    "--adapter-manifests", str(adapter_manifest)]
        out = subprocess.run(cmd, capture_output=True, text=True)
        print(out.stdout.strip() or out.stderr[-1000:], flush=True)
        if out.returncode != 0:
            return out.returncode
        n = sum(1 for x in inp.read_text().splitlines() if x.strip())
        if n == 0:
            print(f"arm {arm}: no completed candidates; skipping scoring")
            continue
        arm_inputs[arm] = inp
        env = os.environ.copy()
        env.update({
            "WSB_ROCM_TORCH_OVERRIDE": "1",
            "FLASH_ATTENTION_TRITON_AMD_ENABLE": "TRUE",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "TOKENIZERS_PARALLELISM": "false",
        })
        if arm == "B":
            env["HF_HOME"] = str(state / "scores_cache_hf")
        out_dir = scores_root / arm
        cmd = [str(metrics_py), str(eval_root / "wsb_eval.py"), "score",
               "--input", str(inp), "--output", str(out_dir),
               "--mode", args.mode, "--metrics", args.metrics,
               "--eval-python", str(eval_py), "--per-python", str(metrics_py)]
        log = scores_root / f"score_{arm}.log"
        with log.open("a") as f:
            p = subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT)
        print(f"arm {arm}: wsb_eval exit {p.returncode} (log {log})", flush=True)
        if p.returncode != 0:
            print(log.read_text()[-2000:], flush=True)
    if not args.no_collect:
        cmd = [sys.executable, str(Q / "scripts" / "collect_scores.py"),
               "--state-root", str(state), "--scores-root", str(scores_root),
               "--out-root", str(Q / "evidence/scoring")]
        p = subprocess.run(cmd)
        if p.returncode != 0:
            return p.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
