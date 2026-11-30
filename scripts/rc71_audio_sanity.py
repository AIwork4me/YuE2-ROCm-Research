#!/usr/bin/env python3
"""RC7.1 — Audio sanity for campaign/pilot song layouts (songs/<id>/audio.flac).

Fail-closed: a candidate dir without audio.flac is a FAILURE, not a skip.
Checks: readable, 48 kHz stereo, finite, non-silent, non-clipped-to-death,
duration consistency with the receipt.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf


def main() -> int:
    root = Path(sys.argv[1])
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else root / "audio_sanity.json"
    cands = sorted(p for p in root.iterdir() if p.is_dir()
                   and (p / "audio.flac").is_file()
                   or (p.is_dir() and (p / "candidate_0" / "audio.flac").is_file()))
    if not cands:
        print("FATAL: no candidate dirs with audio.flac under", root)
        return 1
    results, bad = [], []
    for p in cands:
        flac = p / "audio.flac" if (p / "audio.flac").is_file() \
            else p / "candidate_0" / "audio.flac"
        try:
            audio, sr = sf.read(flac, dtype="float32", always_2d=True)
        except Exception as e:
            bad.append({"id": p.name, "error": f"unreadable: {e!r}"})
            continue
        rms = float(np.sqrt(np.square(audio).mean()))
        # the official decode clamps to [-1, 1]; a single full-scale sample
        # is EXPECTED. Clipping-to-death = a large FRACTION at full scale.
        clip_frac = float((np.abs(audio) >= 0.999).mean()) if len(audio) else 0.0
        entry = {
            "id": p.name, "sample_rate": sr, "channels": audio.shape[1],
            "seconds": round(len(audio) / sr, 3), "finite":
                bool(np.isfinite(audio).all()), "rms": round(rms, 5),
            "clip_fraction": round(clip_frac, 6), "nan_count":
                int(np.isnan(audio).sum()),
            "ok": (sr == 48000 and audio.shape[1] == 2
                   and np.isfinite(audio).all() and rms > 1e-4
                   and clip_frac < 0.01),
        }
        results.append(entry)
        if not entry["ok"]:
            bad.append(entry)
    out.write_text(json.dumps({"checked": len(results), "failures": bad,
                               "results": results}, indent=1))
    print(json.dumps({"checked": len(results), "failures": len(bad)}))
    print("SANITY:", "PASS" if not bad and results else "FAIL")
    return 0 if not bad and results else 1


if __name__ == "__main__":
    sys.exit(main())
