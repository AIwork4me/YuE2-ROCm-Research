#!/usr/bin/env python3
"""RC7.1 M8.2/3/4 — SongBench / MuLan / AllMusicCaps on the selected-192.

Run UNDER the metrics venv python (imports the frozen evaluator natively):
  python rc71_run_metrics.py --campaign <dir> --out <report> [--metrics ...]

Follows the RC6.1-proven pattern (rc6_corrected_scoreboard_driver):
verify_release + verify_assets, prepare_inputs (cached MP3s), filter to the
frozen selected-192 manifest, per-metric identity + jobs + OFFICIAL worker
subprocess (.venvs/eval for songbench; .venvs/metrics for the rest),
identity-cached receipts, extended_eval.summarize aggregation.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def _n_rows(campaign) -> int:
    m = campaign / "evaluation_inputs.jsonl"
    return sum(1 for l in m.read_text().splitlines() if l.strip()) if m.is_file() else 0



def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--evaluator-root", type=Path,
                    default=Path("/data/yue2/benchmark/WildSongBench/"
                                 "evaluation/wsb_metrics"))
    ap.add_argument("--metrics", default="songbench,mulan,allmusiccaps")
    ap.add_argument("--selected-manifest", type=Path, default=None)
    a = ap.parse_args()

    root = a.evaluator_root
    report = a.out
    sv = a.selected_manifest or (report / "rc7_1_selected_192_manifest.json")
    if not sv.is_file():
        print("FATAL: run rc71_select_192.py first")
        return 1
    metrics = [m for m in a.metrics.split(",") if m]

    sys.path[:0] = [str(root / "src"), str(root / "vendor"), str(root)]
    import wsb_eval as W
    from mot_infer import extended_eval
    from mot_infer.io import write_json

    release = W.verify_release()
    hashes = W.verify_assets(metrics)
    config = json.loads((root / "configs/evaluation.json").read_text())

    n_rows = _n_rows(a.campaign)
    rows = W.prepare_inputs(a.campaign / "evaluation_inputs.jsonl", report,
                            'standard' if n_rows == 384 else 'shard')
    failed = [r["id"] for r in rows if r["status"] != "pending"]
    if failed:
        print(f"FATAL: {len(failed)} rows failed official preparation: {failed[:5]}")
        return 2
    sv_ids = [c["id"] for c in json.loads(sv.read_text())["candidates"]]
    by_id = {r["id"]: r for r in rows}
    missing = [i for i in sv_ids if i not in by_id]
    if missing:
        print(f"FATAL: selected ids missing from prepared rows: {missing[:5]}")
        return 2
    sel = [by_id[i] for i in sv_ids]
    print(f"[metrics] selected rows: {len(sel)}; metrics: {metrics}", flush=True)

    for metric in metrics:
        jobs = []
        for row in sel:
            key = extended_eval.identity(row, metric, config, hashes,
                                         release["code_files"])
            path = report / "receipts" / row["id"] / (metric + ".json")
            if extended_eval.read_cached(path, key) is None:
                jobs.append({**row, "identity": key, "result_path": str(path)})
        jobfile = report / (metric + ".jobs.json")
        write_json(jobfile, {"jobs": jobs, "config": config})
        if jobs:
            python = (root / ".venvs/eval/bin/python" if metric == "songbench"
                      else root / ".venvs/metrics/bin/python")
            if not python.is_file():
                print(f"FATAL: worker venv missing for {metric}: {python}")
                return 2
            print(f"[{metric}] {len(jobs)} jobs -> {python.name}", flush=True)
            t0 = time.time()
            with (report / (metric + ".log")).open("a") as stream:
                proc = subprocess.run(
                    [str(python), str(root / "wsb_eval.py"), "_worker",
                     "--metric", metric, "--jobs", str(jobfile)],
                    env=W.environment(report), stdout=stream,
                    stderr=subprocess.STDOUT)
            print(f"[{metric}] worker exit {proc.returncode} "
                  f"({time.time()-t0:.0f}s)", flush=True)
            if proc.returncode != 0:
                return proc.returncode
        else:
            print(f"[{metric}] all receipts cached", flush=True)

    for row in sel:
        row.setdefault("metrics", {})
        for metric in metrics:
            path = report / "receipts" / row["id"] / (metric + ".json")
            key = extended_eval.identity(row, metric, config, hashes,
                                         release["code_files"])
            value = extended_eval.read_cached(path, key)
            if value is None:
                value = {"status": "failed",
                         "error": "no complete receipt matching this identity"}
            row["metrics"][metric] = (W.canonical_songbench(value)
                                      if metric == "songbench" else value)
    summary = extended_eval.summarize(sel, metrics)
    summary["selection"] = {
        "arm": "RC7.1 fresh campaign selected-192",
        "manifest": str(sv),
        "rule": "official best-of-2 PER selection (this campaign's fresh PER)",
    }
    write_json(report / "summary_selected.json", summary)
    head = {}
    for metric in metrics:
        b = summary["groups"]["all"].get(metric) or {}
        head[metric] = b.get("means") or {"per_micro": b.get("per_micro")}
    print(json.dumps({"headline": head, "samples": summary["samples"],
                      "complete": summary["complete"]}, indent=1))
    return 0 if summary["complete"] else 1


if __name__ == "__main__":
    sys.exit(main())
