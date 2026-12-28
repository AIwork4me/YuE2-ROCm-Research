#!/usr/bin/env python3
"""Run the platform baseline in N fresh processes per (environment x variant) and aggregate.

Verdict rule (mission R3 §3): an environment/variant PASSES only when EVERY fresh process passes
EVERY check in EVERY repetition. No "good" process is picked for formal scoring. Writes
  <out>/<env>/<variant>/proc_<i>.json        (per-process baseline output, with .reps.jsonl)
  <out>/WINDOWS_PLATFORM_MATRIX.csv          (one row per process)
  <out>/WINDOWS_PLATFORM_BASELINE.json       (aggregated verdicts + per-test statistics)

Usage
  python q3o_platform_matrix.py --out-dir D --model-config C \
      --env "win-2.12.0-rocm7.14.1=C:/.../python.exe" [--env ...] \
      --variant "plain=" [--variant "nosdma=HSA_ENABLE_SDMA=0" ...] --procs 8 --reps 30
Each --variant is "name=KEY=VAL,KEY=VAL" (env vars set for the child). `--quick` runs 2x10 for screening."""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def run_one(py: str, label: str, variant: str, env_extra: dict, procs: int, reps: int, out_dir: Path, model_config: str | None, extra_args: list[str]) -> dict:
    vdir = out_dir / label / variant
    vdir.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(procs):
        out = vdir / f"proc_{i}.json"
        cmd = [py, str(HERE / "q3o_platform_baseline.py"), "--out", str(out), "--reps", str(reps), "--proc-index", str(i), "--label", f"{label}/{variant}"]
        if model_config:
            cmd += ["--model-config", model_config]
        cmd += extra_args
        env = dict(os.environ); env.update(env_extra); env["PYTHONNOUSERSITE"] = "1"  # same isolation as the formal worker
        for k in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "HSA_OVERRIDE_GFX_VERSION", "HSA_ENABLE_SDMA", "AMD_SERIALIZE_KERNEL",
                  "HIP_LAUNCH_BLOCKING", "PYTORCH_NO_CUDA_MEMORY_CACHING", "PYTORCH_CUDA_ALLOC_CONF", "AMD_LOG_LEVEL"):
            if k not in env_extra:
                env.pop(k, None)  # start every process from the same clean slate
        t0 = time.time()
        p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=3600)
        (vdir / f"proc_{i}.stdout.txt").write_text(p.stdout[-20000:], encoding="utf-8")
        (vdir / f"proc_{i}.stderr.txt").write_text(p.stderr[-20000:], encoding="utf-8")
        row = {"env": label, "variant": variant, "proc_index": i, "exit_code": p.returncode, "wall_seconds": round(time.time() - t0, 1)}
        try:
            R = json.loads(out.read_text(encoding="utf-8"))
            fp = R.get("runtime_fingerprint", {})
            row.update(all_passed=R.get("all_passed"), total_checks=R.get("total_checks"), total_failed_checks=R.get("total_failed_checks"),
                       torch=fp.get("torch"), hip=fp.get("hip"), gpu=fp.get("gpu"), gcn_arch=fp.get("gcn_arch"), python=fp.get("python"),
                       unreliable=";".join(R.get("unreliable", [])), skipped=";".join(R.get("skipped", [])), exception=R.get("exception"),
                       pid=R.get("pid"), elapsed_seconds=R.get("elapsed_seconds"), argv=" ".join(R.get("argv", [])))
        except Exception as exc:  # noqa: BLE001
            row.update(all_passed=False, total_checks=0, total_failed_checks=-1, exception=f"unreadable output: {exc!r}; stderr tail={p.stderr[-300:]!r}")
        rows.append(row)
        print(f"[{label}/{variant}] proc {i}: all_passed={row.get('all_passed')} failed={row.get('total_failed_checks')} rc={p.returncode} "
              f"unreliable={len((row.get('unreliable') or '').split(';')) if row.get('unreliable') else 0} {row.get('wall_seconds')}s", flush=True)
    # SDPA backend probe (separate processes; informational — the engine path is the in-process MATH check above)
    env = dict(os.environ); env.update(env_extra); env["PYTHONNOUSERSITE"] = "1"
    probe = vdir / "fused_sdpa_probe.json"
    subprocess.run([py, str(HERE / "q3o_platform_baseline.py"), "--probe-fused-sdpa", "--out", str(probe)], env=env, capture_output=True, text=True, timeout=1800)
    return {"rows": rows, "dir": vdir, "probe": str(probe)}


def aggregate(blocks: list[dict], procs: int, reps: int) -> dict:
    envs = {}
    per_test_rows = []
    for b in blocks:
        rows = b["rows"]
        label, variant = rows[0]["env"], rows[0]["variant"]
        good = sum(1 for r in rows if r.get("all_passed"))
        tests: dict[str, dict] = {}
        for i, r in enumerate(rows):
            try:
                R = json.loads((b["dir"] / f"proc_{i}.json").read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                continue
            for name, t in R.get("tests", {}).items():
                a = tests.setdefault(name, {"pass": 0, "fail": 0, "skipped": 0, "procs_failing": 0})
                a["pass"] += t["pass"]; a["fail"] += t["fail"]; a["skipped"] += t["skipped"]
                a["procs_failing"] += int(t["fail"] > 0)
        unreliable = sorted(k for k, v in tests.items() if v["fail"] > 0)
        skipped = sorted(k for k, v in tests.items() if v["pass"] + v["fail"] == 0)
        verdict = "PASS" if good == procs and not unreliable else "FAIL"
        probe = {}
        try:
            pj = json.loads(Path(b["probe"]).read_text(encoding="utf-8"))
            probe = {k: {"all_ok": v.get("all_ok"), "shapes": v.get("shapes"), "error": v.get("error")} for k, v in pj.get("backends", {}).items()}
        except Exception:  # noqa: BLE001
            probe = {"error": "probe output unreadable"}
        envs[f"{label}/{variant}"] = {
            "env": label, "variant": variant, "processes": procs, "reps": reps, "processes_all_passed": good,
            "verdict": verdict, "reliable_tests": sorted(k for k, v in tests.items() if v["fail"] == 0 and v["pass"] > 0),
            "unreliable_tests": {k: f"{tests[k]['fail']}/{tests[k]['pass'] + tests[k]['fail']} (procs failing: {tests[k]['procs_failing']}/{procs})" for k in unreliable},
            "skipped_tests": skipped, "n_tests": len(tests),
            "total_checks": sum(v["pass"] + v["fail"] for v in tests.values()), "total_failed_checks": sum(v["fail"] for v in tests.values()),
            "sdpa_backend_probe": probe,
            "torch": rows[0].get("torch"), "hip": rows[0].get("hip"), "python": rows[0].get("python"), "gpu": rows[0].get("gpu"), "gcn_arch": rows[0].get("gcn_arch"),
            "per_test": tests}
        for name, t in sorted(tests.items()):
            per_test_rows.append({"env": label, "variant": variant, "test": name, "pass": t["pass"], "fail": t["fail"], "skipped": t["skipped"],
                                  "procs_failing": t["procs_failing"], "status": "FAIL" if t["fail"] else ("PASS" if t["pass"] else "SKIPPED")})
    return {"schema": "yue2-r3-windows-platform-baseline/1", "recorded_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "rule": "PASS only if every fresh process passes every check in every repetition (no process selection)",
            "processes_per_cell": procs, "reps_per_process": reps, "cells": envs, "per_test": per_test_rows}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--model-config", default=None)
    ap.add_argument("--env", action="append", required=True, help="label=python.exe")
    ap.add_argument("--variant", action="append", default=[], help="name=KEY=VAL,KEY=VAL")
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--baseline-arg", action="append", default=[], help="extra args forwarded to q3o_platform_baseline.py (e.g. --barrier)")
    ap.add_argument("--merge", action="store_true", help="merge into an existing WINDOWS_PLATFORM_BASELINE.json / MATRIX.csv")
    a = ap.parse_args()
    out_dir = Path(a.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    variants = [("plain", {})] + [((v.split("=", 1)[0]), dict(kv.split("=", 1) for kv in v.split("=", 1)[1].split(",") if kv)) for v in a.variant]
    blocks = []
    for e in a.env:
        label, py = e.split("=", 1)
        for vname, venv in variants:
            print(f"=== {label} / {vname} ({a.procs} procs x {a.reps} reps) ===", flush=True)
            blocks.append(run_one(py, label, vname, venv, a.procs, a.reps, out_dir, a.model_config, list(a.baseline_arg)))
    agg = aggregate(blocks, a.procs, a.reps)
    base_p = out_dir / "WINDOWS_PLATFORM_BASELINE.json"
    if a.merge and base_p.is_file():
        prev = json.loads(base_p.read_text(encoding="utf-8"))
        prev["cells"].update(agg["cells"])
        prev["per_test"] = [r for r in prev.get("per_test", []) if f"{r['env']}/{r['variant']}" not in agg["cells"]] + agg["per_test"]
        prev["recorded_utc"] = agg["recorded_utc"]
        agg = prev
    base_p.write_bytes(json.dumps(agg, indent=1, ensure_ascii=False).encode("utf-8"))
    with open(out_dir / "WINDOWS_PLATFORM_MATRIX.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["env", "variant", "test", "pass", "fail", "skipped", "procs_failing", "status"]); w.writeheader(); w.writerows(agg["per_test"])
    with open(out_dir / "WINDOWS_PLATFORM_PROCESSES.csv", "w", newline="", encoding="utf-8") as f:
        rows = [r for b in blocks for r in b["rows"]]
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["env"]); w.writeheader(); w.writerows(rows)
    print(json.dumps({k: {"verdict": v["verdict"], "good": v["processes_all_passed"], "unreliable": len(v["unreliable_tests"])} for k, v in agg["cells"].items()}, indent=1))
    return 0 if all(v["verdict"] == "PASS" for v in agg["cells"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
