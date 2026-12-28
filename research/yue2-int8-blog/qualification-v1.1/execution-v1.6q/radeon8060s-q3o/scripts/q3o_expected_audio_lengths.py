#!/usr/bin/env python3
"""Independent full-audio length table (mission R3 §8): decode EVERY preregistered MP3 with the frozen decoder
(qwen_omni_utils.process_mm_info -> librosa 0.11.0 / soundfile 0.13.1 / libsndfile 1.2.2, 16 kHz mono float32)
and record sample count, PCM sha256 and seconds per slot. The receipt validator binds each formal score to
these values, so a self-consistent receipt for a truncated excerpt can never be accepted.

Run in the WSL2 metrics venv (CPU only):
  <metrics python> q3o_expected_audio_lengths.py --manifest audio_manifest.jsonl --out Q3O_EXPECTED_AUDIO_LENGTHS.json"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--vendor", default=None, help="evaluator vendor dir (for eval_control imports); optional")
    a = ap.parse_args()
    import numpy as np
    import librosa
    import soundfile
    from qwen_omni_utils import process_mm_info
    rows = [json.loads(l) for l in Path(a.manifest).read_text(encoding="utf-8").splitlines() if l.strip()]
    out = {"schema": "yue2-r3-expected-audio-lengths/1", "recorded_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "decoder": {"qwen_omni_utils": __import__("importlib.metadata").metadata.version("qwen-omni-utils"), "librosa": librosa.__version__,
                       "soundfile": soundfile.__version__, "libsndfile": soundfile.__libsndfile_version__, "sampling_rate": 16000, "mono": True, "dtype": "float32"},
           "manifest_sha256": hashlib.sha256(Path(a.manifest).read_bytes()).hexdigest(), "n": len(rows), "slots": {}}
    t0 = time.time()
    for r in rows:
        sid = f"B_p{int(r['prompt_index']):03d}_c{int(r['candidate_index'])}"
        conv = [{"role": "user", "content": [{"type": "audio", "audio": r["audio_path"]}]}]
        audios, _, _ = process_mm_info(conv, use_audio_in_video=False)
        arr = np.asarray(audios[0] if not isinstance(audios[0], (tuple, list)) else audios[0][1], dtype=np.float32)
        mp3 = hashlib.sha256(Path(r["audio_path"]).read_bytes()).hexdigest()
        if mp3 != r["audio_sha256"]:
            raise SystemExit(f"MP3 sha mismatch for {sid}")
        out["slots"][sid] = {"id": r["id"], "mp3_sha256": mp3, "samples": int(arr.size), "seconds": round(arr.size / 16000, 6),
                             "pcm_sha256": hashlib.sha256(arr.tobytes()).hexdigest(), "nonfinite": int((~np.isfinite(arr)).sum())}
    durs = [s["seconds"] for s in out["slots"].values()]
    out["summary"] = {"elapsed_s": round(time.time() - t0, 1), "min_seconds": min(durs), "max_seconds": max(durs), "mean_seconds": round(sum(durs) / len(durs), 3),
                      "all_nonfinite_zero": all(s["nonfinite"] == 0 for s in out["slots"].values())}
    Path(a.out).write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"n": out["n"], **out["summary"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
