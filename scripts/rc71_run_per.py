#!/usr/bin/env python3
"""RC7.1 M8.1 — PER full re-evaluation (384 candidates x 4 official repeats).

Pipeline (identity-bound, resumable):
  1. official prepare_inputs via the metrics venv (bundle/protocol/VAE
     validation + official MP3 192k encoding); prepared rows extracted to
     per_manifest.jsonl;
  2. vLLM-native Qwen3-ASR (per-asr-vllm venv) — the corrected engine family
     (the ROCm transformers path is a PROVEN PER inflator: repetition loops
     and empty transcripts, reports/w7900_rc5/rc5_1/07_ASR_SOURCE_LEVEL_RCA.md);
  3. official phoneme scorer (rc5_score_transcripts.py, metrics venv) over
     all 384 candidates with the official 4 repeats.
"""
from __future__ import annotations

import argparse
import json
import os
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
    ap.add_argument("--repeats", type=int, default=4)
    ap.add_argument("--expected", type=int, default=384)
    ap.add_argument("--evaluator-root", type=Path,
                    default=Path("/data/yue2/benchmark/WildSongBench/"
                                 "evaluation/wsb_metrics"))
    ap.add_argument("--metrics-venv-python", type=Path,
                    default=Path("/data/yue2/benchmark/WildSongBench/evaluation/"
                                 "wsb_metrics/.venvs/metrics/bin/python"))
    ap.add_argument("--asr-root", type=Path,
                    default=Path("/data/yue2/benchmark/WildSongBench/evaluation/"
                                 "wsb_metrics/evaluation_models/hub/models--Qwen--"
                                 "Qwen3-ASR-1.7B/snapshots/"
                                 "7278e1e70fe206f11671096ffdd38061171dd6e5"))
    a = ap.parse_args()
    report = a.out
    report.mkdir(parents=True, exist_ok=True)
    manifest = report / "per_manifest.jsonl"

    # --- 1+2: official prepare_inputs + prepared-row extraction ------------
    if not manifest.is_file():
        mode = 'standard' if a.expected == 384 else 'shard'
        code = (
            "import sys, json\n"
            "from pathlib import Path\n"
            f"root = {str(a.evaluator_root)!r}\n"
            "sys.path[:0] = [root + '/src', root + '/vendor', root]\n"
            "import wsb_eval as W\n"
            "from mot_infer import extended_eval\n"
            f"rows = W.prepare_inputs(Path({str(a.campaign / 'evaluation_inputs.jsonl')!r}),"
            f" Path({str(report)!r}), {mode!r})\n"
            "out = [{k: r[k] for k in ('id','prompt_index','candidate_index','lang')}"
            " | {'audio_path': str(r['audio_path']), 'audio_sha256': r['audio_sha256']}"
            " for r in rows if r['status'] == 'pending']\n"
            "bad = [r['id'] for r in rows if r['status'] != 'pending']\n"
            f"open({str(manifest)!r}, 'w').write(''.join(json.dumps(x)+'\\n' for x in out))\n"
            "print(json.dumps({'prepared': len(out), 'failed': bad[:5]}))\n"
        )
        t0 = time.time()
        r = subprocess.run([str(a.metrics_venv_python), "-c", code],
                           capture_output=True, text=True)
        print(f"[per] prepare_inputs rc={r.returncode} ({time.time()-t0:.0f}s)")
        print((r.stdout or "")[-300:], (r.stderr or "")[-500:])
        if r.returncode != 0:
            return r.returncode
    else:
        print("[per] prepared manifest cached")
    rows = [json.loads(l) for l in manifest.read_text().splitlines() if l.strip()]
    if len(rows) != a.expected:
        print(f"FATAL: prepared rows {len(rows)} != {a.expected}")
        return 1

    # --- 3: vLLM-native ASR (needs amdsmi importable for the engine's
    # subprocess platform probe; propagated via PYTHONPATH) ------------------
    amdsmi = Path(sys.prefix) / "lib/python3.12/site-packages/_rocm_sdk_core/share/amd_smi"
    if amdsmi.is_dir():
        os.environ["PYTHONPATH"] = str(amdsmi) + (
            ":" + os.environ["PYTHONPATH"] if os.environ.get("PYTHONPATH") else "")
    transcripts = report / "per_full" / "transcripts.jsonl"
    transcripts.parent.mkdir(parents=True, exist_ok=True)
    t1 = time.time()
    r = subprocess.run([sys.executable, str(REPO / "scripts/rc5_asr_vllm_native.py"),
                        "--asr-root", str(a.asr_root),
                        "--manifest", str(manifest),
                        "--out", str(transcripts),
                        "--repeats", str(a.repeats)])
    print(f"[per] ASR engine rc={r.returncode} ({time.time()-t1:.0f}s)", flush=True)
    if r.returncode != 0:
        return r.returncode

    # --- 4: official scorer -------------------------------------------------
    rows_out = report / "per_full" / "rows.jsonl"
    t2 = time.time()
    r2 = subprocess.run([str(a.metrics_venv_python),
                         str(REPO / "scripts/rc5_score_transcripts.py"),
                         "--evaluator-root", str(a.evaluator_root),
                         "--manifest", str(manifest),
                         "--transcripts", str(transcripts),
                         "--out", str(rows_out),
                         "--engine-label",
                         "RC7.1 vLLM 0.19.1 native Qwen3-ASR (ROCm gfx1100)"])
    print(f"[per] official scorer rc={r2.returncode} ({time.time()-t2:.0f}s)",
          flush=True)
    return r2.returncode


if __name__ == "__main__":
    sys.exit(main())
