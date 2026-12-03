#!/usr/bin/env python3
"""RC7.1 M8.5 — Q3O full re-evaluation on the selected-192 (ROCm judge).

Uses the RC6.1-proven ROCm judge (scripts/rc5_q3o_judge.py: thinker-only BF16,
accelerate hybrid placement, deterministic MoE stable top-k, official
prompts/parser/aggregation) inside the frozen metrics venv with the ROCm
torch override. NO historical receipt reuse: the judge's run identity binds
model shard hashes + this round's audio rows; every song is re-scored.

GPU + GPU lock required. Historical config reference: gpu_layers=34,
VRAM peak ~42.41 GiB — re-verified at smoke time (M5) on THIS host.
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
    ap.add_argument("--metrics-venv-python", type=Path,
                    default=Path("/data/yue2/benchmark/WildSongBench/evaluation/"
                                 "wsb_metrics/.venvs/metrics/bin/python"))
    ap.add_argument("--selected-manifest", type=Path, default=None)
    ap.add_argument("--gpu-layers", type=int, default=34)
    a = ap.parse_args()

    report = a.out
    sv = a.selected_manifest or (report / "rc7_1_selected_192_manifest.json")
    if not sv.is_file():
        print("FATAL: run rc71_select_192.py first")
        return 1

    # rows.jsonl: the official prepared rows for the selected-192
    rows_path = report / "q3o_rows.jsonl"
    mode = 'standard' if _n_rows(a.campaign) == 384 else 'shard'
    inputs_path = (a.campaign / "evaluation_inputs.jsonl").resolve()
    code = (
        "import sys, json\n"
        "from pathlib import Path\n"
        f"root = {str(a.evaluator_root)!r}\n"
        "sys.path[:0] = [root + '/src', root + '/vendor', root]\n"
        "import wsb_eval as W\n"
        f"rows = W.prepare_inputs(Path({str(inputs_path)!r}),"
        f" Path({str(report)!r}), {mode!r})\n"
        f"sv = json.load(open({str(sv)!r}))\n"
        "ids = {c['id'] for c in sv['candidates']}\n"
        "sel = [r for r in rows if r['id'] in ids and r['status'] == 'pending']\n"
        "assert len(sel) == len(ids), (len(sel), len(ids))\n"
        f"open({str(rows_path)!r}, 'w').write(''.join(json.dumps(r) + chr(10) for r in sel))\n"
        "print(len(sel))\n"
    )
    r = subprocess.run([str(a.metrics_venv_python), "-c", code],
                       capture_output=True, text=True)
    if r.returncode != 0:
        print("[q3o] row preparation FAILED:", (r.stderr or "")[-400:])
        return r.returncode
    print(f"[q3o] rows: {(r.stdout or '').strip()}")

    qdir = report / "q3o"
    qdir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    r = subprocess.run([str(a.metrics_venv_python),
                        str(REPO / "scripts/rc5_q3o_judge.py"),
                        "--evaluator-root", str(a.evaluator_root),
                        "--rows", str(rows_path),
                        "--out", str(qdir),
                        "--gpu-layers", str(a.gpu_layers),
                        "--attn", "sdpa"])
    print(f"[q3o] judge rc={r.returncode} ({time.time()-t0:.0f}s)", flush=True)
    return r.returncode


if __name__ == "__main__":
    sys.exit(main())
