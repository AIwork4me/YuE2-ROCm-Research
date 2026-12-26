#!/usr/bin/env python3
"""Orchestrate forced replay on A/R/B and compare logits/top-k/steps."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

Q = Path(__file__).resolve().parents[1]


def compare_pair(ref_dir: Path, cand_dir: Path, out_path: Path) -> dict:
    rm = json.loads((ref_dir / "worker_result.json").read_text())
    cm = json.loads((cand_dir / "worker_result.json").read_text())
    ref_mm = np.load(ref_dir / "logits.npy", mmap_mode="r")
    cand_mm = np.load(cand_dir / "logits.npy", mmap_mode="r")
    if ref_mm.shape != cand_mm.shape:
        return {"shape_match": False}
    n = ref_mm.shape[0]
    per_step = []
    top1_matches = 0
    top5_hits = []
    first_div = None
    for i in range(n):
        # chunk over vocab to limit RAM
        max_abs = 0.0
        sumsq = 0.0
        ref_sq = 0.0
        for s in range(0, ref_mm.shape[1], 32768):
            a = ref_mm[i, s:s + 32768].astype(np.float32)
            b = cand_mm[i, s:s + 32768].astype(np.float32)
            d = b - a
            max_abs = max(max_abs, float(np.max(np.abs(d))))
            sumsq += float(np.sum(d * d))
            ref_sq += float(np.sum(a * a))
        rel_l2 = float(np.sqrt(sumsq) / max(np.sqrt(ref_sq), 1e-30))
        rrow = rm["top_rows"][i]
        crow = cm["top_rows"][i]
        match1 = rrow["top1"] == crow["top1"]
        top1_matches += int(match1)
        if not match1 and first_div is None:
            first_div = {"index": i, "phase": rrow["phase"],
                         "ref_top1": rrow["top1"], "cand_top1": crow["top1"]}
        top5_hits.append(len(set(rrow["top5_ids"]) & set(crow["top5_ids"])) / 5.0)
        per_step.append({
            "index": i, "phase": rrow["phase"], "max_abs_diff": max_abs,
            "relative_l2": rel_l2, "top1_match": match1,
            "top5_overlap": top5_hits[-1],
            "ref_time_s": rm["step_times_s"][i] if i < len(rm["step_times_s"]) else None,
            "cand_time_s": cm["step_times_s"][i] if i < len(cm["step_times_s"]) else None,
        })
    phases = {}
    for ph in ("abc", "transition", "semantic"):
        rows = [r for r in per_step if r["phase"] == ph]
        if rows:
            phases[ph] = {
                "n": len(rows),
                "max_abs_diff_max": max(r["max_abs_diff"] for r in rows),
                "relative_l2_median": float(np.median([r["relative_l2"] for r in rows])),
                "relative_l2_max": max(r["relative_l2"] for r in rows),
                "top1_match_rate": sum(r["top1_match"] for r in rows) / len(rows),
                "top5_overlap_mean": float(np.mean([r["top5_overlap"] for r in rows])),
                "ref_time_median_s": float(np.median([r["ref_time_s"] for r in rows if r["ref_time_s"] is not None])),
                "cand_time_median_s": float(np.median([r["cand_time_s"] for r in rows if r["cand_time_s"] is not None])),
            }
    result = {
        "ref_arm": rm["arm"], "cand_arm": cm["arm"],
        "sequence_sha256_equal": rm["sequence_sha256"] == cm["sequence_sha256"],
        "prefix_sha256_equal": rm["prefix_sha256"] == cm["prefix_sha256"],
        "steps": n,
        "first_top1_divergence": first_div,
        "top1_match_rate": top1_matches / n,
        "top5_overlap_mean": float(np.mean(top5_hits)),
        "max_abs_diff": max(r["max_abs_diff"] for r in per_step),
        "relative_l2_max": max(r["relative_l2"] for r in per_step),
        "relative_l2_median": float(np.median([r["relative_l2"] for r in per_step])),
        "phases": phases,
        "ref_step_time_median_s": rm["step_time_median_s"],
        "cand_step_time_median_s": cm["step_time_median_s"],
        "step_time_ratio_ref_over_cand": (rm["step_time_median_s"] / cm["step_time_median_s"]
                                          if cm["step_time_median_s"] else None),
        "greedy_sequence_equal": rm["greedy_sequence_sha256"] == cm["greedy_sequence_sha256"],
    }
    out_path.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--trajectory-dir", type=Path, required=True)
    ap.add_argument("--base-model", type=Path, default=Path(os.environ.get("MODEL_ROOT", "models")) / "YuE2-3B")
    ap.add_argument("--int8-model", type=Path, default=Path(os.environ.get("INT8_LINK_ROOT", "models_int8")) / "yue2-3b")
    ap.add_argument("--vae-dir", type=Path, default=Path(os.environ.get("MODEL_ROOT", "models")) / "YuE2-Vae")
    ap.add_argument("--max-semantic", type=int, default=0)
    ap.add_argument("--arms", default="R,B",
                    help="comma-separated subset of R,B (default B-only audit; A is forbidden unless explicitly requested)")
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--skip-workers", action="store_true")
    args = ap.parse_args()
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    if any(a not in ("A", "R", "B") for a in arms) or len(set(arms)) != len(arms):
        raise SystemExit(f"invalid --arms {args.arms!r}")
    if "A" in arms and os.environ.get("YUE2_ALLOW_LEGACY_Q") != "1":
        raise SystemExit("arm A replay is disabled in B-only mode (set YUE2_ALLOW_LEGACY_Q=1 only for historical audit)")
    args.root.mkdir(parents=True, exist_ok=True)
    for arm in (() if args.skip_workers else tuple(arms)):
        out_dir = args.root / arm
        out_dir.mkdir(parents=True, exist_ok=True)
        cmd = [args.python, str(Q / "scripts" / "forced_replay_worker.py"),
               "--arm", arm, "--trajectory-dir", str(args.trajectory_dir),
               "--out-dir", str(out_dir), "--base-model", str(args.base_model),
               "--int8-model", str(args.int8_model), "--vae-dir", str(args.vae_dir),
               "--max-semantic", str(args.max_semantic)]
        print("RUN forced replay", arm, flush=True)
        subprocess.run(cmd, check=True,
                       stdout=(out_dir / "worker.log").open("w"))
        # keep only compact top rows separate; delete giant logits after both comparisons later?
    summary = {"schema": "yue2-qual-forced-replay-comparison/1",
               "arms_run": arms, "pairs": {}}
    for a, b in (("A", "R"), ("A", "B"), ("R", "B")):
        if not (args.root / a / "worker_result.json").is_file() or not (args.root / b / "worker_result.json").is_file():
            continue
        res = compare_pair(args.root / a, args.root / b,
                           args.root / f"compare_{a}_{b}.json")
        summary["pairs"][f"{a}_vs_{b}"] = {k: v for k, v in res.items() if k != "phases"}
        print(a, b, {k: res.get(k) for k in ("max_abs_diff", "relative_l2_max",
                                             "top1_match_rate", "first_top1_divergence",
                                             "step_time_ratio_ref_over_cand")}, flush=True)
    (args.root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    # remove large logits after analyses to save disk; top rows retained in worker_result
    for arm in arms:
        lp = args.root / arm / "logits.npy"
        if lp.is_file():
            lp.unlink()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
