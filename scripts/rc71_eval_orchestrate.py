#!/usr/bin/env python3
"""RC7.1 M8 — Official five-metric evaluation orchestration (fresh campaign).

Input: the M7 campaign run dir (384 fresh candidates with receipts).
Steps (each fail-closed, resumable, identity-bound):

  1. build evaluation_inputs.jsonl (384 rows) from campaign receipts
     (audio_path -> official MP3 192k libmp3lame encode of audio.flac);
  2. PER: vLLM-native Qwen3-ASR (per-asr-vllm venv) x official 4 repeats
     -> transcripts.jsonl; official scorer (metrics venv) -> per_song.jsonl
     (384/384; micro PER = sum edits / sum reference phonemes);
  3. best-of-2 selection with the OFFICIAL ordering key
     (min PER, min edits, min |hyp-ref phoneme count diff|, min candidate_index)
     -> rc7_1_selected_192_manifest.json (bound to run id + generation
     identity + PER evaluator identity + full-384 receipt hash);
  4. SongBench / MuLan / AllMusicCaps on the selected-192 via the frozen
     wsb_eval worker path (identity-cached receipts);
  5. Q3O on the selected-192 via the RC6.1-proven ROCm judge
     (rc5_q3o_judge.py, metrics venv + ROCm torch).

No historical score reuse: every receipt is keyed by the current campaign's
audio sha256 + code identity (the evaluator's own identity caching refuses
foreign rows).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign", type=Path, required=True,
                    help="M7 campaign run dir (songs/ + receipts/)")
    ap.add_argument("--out", type=Path, required=True,
                    help="evaluation output root")
    ap.add_argument("--evaluator-root", type=Path,
                    default=Path("/data/yue2/benchmark/WildSongBench/"
                                 "evaluation/wsb_metrics"))
    ap.add_argument("--per-venv", type=Path,
                    default=Path("/data/yue2/environments/per-asr-vllm/bin/python"))
    ap.add_argument("--workspace", type=Path, default=Path("/data/yue2"))
    ap.add_argument("--stage", default="all",
                    choices=["inputs", "per", "select", "metrics", "q3o", "all"])
    a = ap.parse_args()
    # implementation stages are driven by the dedicated sub-scripts
    raise SystemExit(sub_orchestrate(a))


def sub_orchestrate(a) -> int:
    steps = []
    if a.stage in ("inputs", "all"):
        steps.append(("inputs",
                      [sys.executable, str(REPO / "scripts/rc71_build_eval_inputs.py"),
                       "--campaign", str(a.campaign), "--out", str(a.out)]))
    if a.stage in ("per", "all"):
        steps.append(("per",
                      [str(a.per_venv), str(REPO / "scripts/rc71_run_per.py"),
                       "--campaign", str(a.campaign), "--out", str(a.out)]))
    if a.stage in ("select", "all"):
        steps.append(("select",
                      [sys.executable, str(REPO / "scripts/rc71_select_192.py"),
                       "--campaign", str(a.campaign), "--out", str(a.out)]))
    if a.stage in ("metrics", "all"):
        steps.append(("metrics",
                      [sys.executable, str(REPO / "scripts/rc71_run_metrics.py"),
                       "--campaign", str(a.campaign), "--out", str(a.out),
                       "--evaluator-root", str(a.evaluator_root)]))
    if a.stage in ("q3o", "all"):
        steps.append(("q3o",
                      [sys.executable, str(REPO / "scripts/rc71_run_q3o.py"),
                       "--campaign", str(a.campaign), "--out", str(a.out),
                       "--evaluator-root", str(a.evaluator_root),
                       "--workspace", str(a.workspace)]))
    for name, cmd in steps:
        print(f"[eval:{name}] {' '.join(map(str, cmd))}", flush=True)
        r = subprocess.run([str(c) for c in cmd])
        if r.returncode != 0:
            print(f"[eval:{name}] FAILED rc={r.returncode}")
            return r.returncode
    print("[eval] all requested stages complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
