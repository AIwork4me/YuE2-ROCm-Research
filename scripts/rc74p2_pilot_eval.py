#!/usr/bin/env python3
"""RC7.4-PERF.2 IQ-04 — five-metric evaluation of the B4 pilot songs.

Stages (each fail-closed, receipts per stage):
  1. wsb_eval shard-mode: songbench + mulan + allmusiccaps on 8 songs
     (frozen metrics venv, WSB_ROCM_TORCH_OVERRIDE=1).
  2. PER: official PERScorer, 4 ASR repeats per song, reference lyrics = the
     preregistered pilot lyrics (per-asr-vllm engine).
  3. Q3O: q3o_rocm single runner over the 8 candidates (frozen ROCm judge
     engine, layered placement).
Aggregates the five-metric pilot scoreboard.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

PILOT = Path("/data/yue2/overnight/rc74-perf2-cause2-rc807r1/perf/pilot_b4")
WSB = Path("/data/yue2/benchmark/WildSongBench/evaluation/wsb_metrics")
MVENV = WSB / ".venvs/metrics/bin/python"
PERV = "/data/yue2/environments/per-asr-vllm/bin/python"
Q3O = Path("/data/yue2/wt/rc74x-eval/scripts/q3o_rocm/q3o_rocm_runner.py")


def stage1_shard():
    out = PILOT / "scores_shard"
    out.mkdir(exist_ok=True)
    env = {"WSB_ROCM_TORCH_OVERRIDE": "1", "YUE2_WORKSPACE": "/data/yue2",
           "HF_HOME": "/data/yue2/.cache/huggingface",
           "PATH": "/usr/bin:/bin"}
    cmd = [str(MVENV), "wsb_eval.py", "score",
           "--input", str(PILOT / "evaluation_inputs.jsonl"),
           "--output", str(out), "--mode", "shard",
           "--metrics", "songbench,mulan,allmusiccaps"]
    r = subprocess.run(cmd, cwd=str(WSB), env=env, capture_output=True,
                       text=True, timeout=7200)
    (out / "stage1.log").write_text(r.stdout + "\n===STDERR===\n" + r.stderr)
    print(f"[eval] stage1 rc={r.returncode}", flush=True)
    return r.returncode == 0


def stage2_per():
    rows = [json.loads(l) for l in
            (PILOT / "evaluation_inputs.jsonl").read_text().splitlines() if l.strip()]
    gen = {r["id"]: r for r in
           json.loads((PILOT / "generation_receipts.json").read_text())}
    code = r'''
import json, sys, subprocess, hashlib
from pathlib import Path
ROOT = Path("/data/yue2/benchmark/WildSongBench/evaluation/wsb_metrics")
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "vendor"), str(ROOT), "/tmp/opencode/per_extra"]
import os
os.environ.setdefault("WSB_ROCM_TORCH_OVERRIDE", "1")
sys.path.insert(0, "/data/yue2/environments/per-asr-vllm/lib/python3.12/site-packages/_rocm_sdk_core/share/amd_smi")
import vllm.platforms as _vp
from vllm.platforms import rocm as _rocm
_vp._current_platform = _rocm.RocmPlatform()
from mot_infer.eval_worker import PERScorer
config = json.loads((ROOT / "configs/evaluation.json").read_text())
rows = json.loads(sys.argv[1])
scorer = PERScorer(ROOT, config)
out = []
for r in rows:
    song = Path(r["path"])
    flac = song / "audio.flac"
    mp3 = song / "audio_eval.mp3"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(flac),
                    "-b:a", "192k", str(mp3)], check=True)
    lyrics = json.loads((song / "request.json").read_text())["lyrics"]
    target = {"reference_lyrics": lyrics, "control_prompt": lyrics,
              "tags_full": "pop", "genre_raw": "pop", "title": "",
              "source": "rc74p2 B4 pilot (synthetic)"}
    row = dict(r, audio_path=str(mp3),
               audio_sha256=hashlib.sha256(mp3.read_bytes()).hexdigest(),
               target=target)
    res = scorer.score(row)
    out.append({"id": r["id"], "per": res.get("per"),
                "edits": res.get("edits"),
                "reference_phonemes": res.get("reference_phonemes"),
                "asr_repeats": res.get("asr_repeats")})
    print(f"[per] {r['id']}: per={res.get('per')}", flush=True)
Path(sys.argv[2]).write_text(json.dumps(out, indent=1))
'''
    payload = json.dumps([{k: r[k] for k in
                           ("id", "prompt_index", "candidate_index", "seed",
                            "lang", "path")} for r in rows])
    script = PILOT / "_per_driver.py"
    script.write_text(code)
    r = subprocess.run([PERV, str(script), payload,
                        str(PILOT / "per_results.json")],
                       capture_output=True, text=True, timeout=14400)
    (PILOT / "stage2_per.log").write_text(r.stdout + "\n===STDERR===\n" + r.stderr[-5000:])
    print(f"[eval] stage2 rc={r.returncode}", flush=True)
    return r.returncode == 0


def stage3_q3o():
    # build arm dir with additional/audio_manifest.jsonl from shard output
    arm = PILOT / "q3o_arm"
    (arm / "additional").mkdir(parents=True, exist_ok=True)
    manifest_src = PILOT / "scores_shard" / "audio_manifest.jsonl"
    if not manifest_src.exists():
        print("[eval] stage3 missing audio_manifest (stage1 incomplete)", flush=True)
        return False
    (arm / "additional" / "audio_manifest.jsonl").write_text(
        manifest_src.read_text())
    out = PILOT / "q3o_results"
    out.mkdir(exist_ok=True)
    ids = [json.loads(l)["id"] for l in
           manifest_src.read_text().splitlines() if l.strip()]
    ok = True
    env = dict({"WSB_ROCM_TORCH_OVERRIDE": "1",
                "FLASH_ATTENTION_TRITON_AMD_ENABLE": "TRUE",
                "PATH": "/usr/bin:/bin:/opt/rocm/bin"},
               **{k: v for k, v in __import__("os").environ.items()
                  if k.startswith(("HIP_", "ROCR_", "HSA_"))})
    for cid in ids:
        receipt = out / f"single_{cid}_attempt1.json"
        if receipt.exists():
            continue
        r = subprocess.run(["/opt/venv/bin/python", str(Q3O), "single",
                            "--wsb-root", str(WSB), "--arm-dir", str(arm),
                            "--output-dir", str(out), "--candidate", cid,
                            "--placement", "layered", "--repeat", "1"],
                           capture_output=True, text=True, timeout=3600, env=env)
        (out / f"single_{cid}.log").write_text(
            r.stdout[-3000:] + "\n===STDERR===\n" + r.stderr[-2000:])
        print(f"[eval] stage3 {cid} rc={r.returncode}", flush=True)
        ok &= r.returncode == 0
    return ok


def aggregate():
    sb = PILOT / "scores_shard" / "summary.json"
    payload = {"schema": "rc74p2-b4-pilot-five-metric/1"}
    if sb.exists():
        d = json.loads(sb.read_text())
        payload["shard_summary"] = d
    per = PILOT / "per_results.json"
    if per.exists():
        rows = json.loads(per.read_text())
        percs = [r["per"] for r in rows if r.get("per") is not None]
        payload["per"] = {
            "n": len(percs),
            "micro_pct": round(sum(r["edits"] for r in rows) /
                               sum(r["reference_phonemes"] for r in rows) * 100, 4)
            if rows else None,
            "macro_pct": round(sum(percs) / len(percs) * 100, 4) if percs else None,
            "per_song": rows,
        }
    qdir = PILOT / "q3o_results"
    if qdir.exists():
        qrows = []
        for f in sorted(qdir.glob("single_*_attempt1.json")):
            d = json.loads(f.read_text())
            qrows.append({"id": f.stem.replace("single_", "").replace("_attempt1", ""),
                          "q3o": ((d.get("result") or {}).get("scores") or {}).get("q3o")})
        payload["q3o"] = {"n": len(qrows),
                          "mean": round(sum(r["q3o"] for r in qrows) / len(qrows), 4)
                          if qrows else None,
                          "per_song": qrows}
    (PILOT / "B4_FIVE_METRIC_PILOT.json").write_text(
        json.dumps(payload, indent=1) + "\n")
    print(json.dumps({k: v for k, v in payload.items()
                      if k in ("per", "q3o")}, default=str)[:600], flush=True)


def main():
    ok1 = stage1_shard()
    ok2 = stage2_per()
    ok3 = stage3_q3o()
    aggregate()
    print(f"[eval] stages: shard={ok1} per={ok2} q3o={ok3}", flush=True)
    return 0 if (ok1 and ok2 and ok3) else 1


if __name__ == "__main__":
    sys.exit(main())
