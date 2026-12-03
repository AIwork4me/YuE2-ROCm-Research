#!/usr/bin/env python3
"""RC7 M7 Level-1 quality signal: paired audio sanity between arms.

For each shared seed: duration, channels, sample rate, non-finite count,
clipping fraction, RMS/peak levels, and simple spectral stats. This is NOT
the five-metric quality gate (see 08_QUALITY_REGRESSION.csv for the plan and
status of the official SongBench/PER/MuLan/AMC/Q3O evaluation); it is the
fast Level-1/Level-2 numerical evidence layer.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf


def stats(path: Path) -> dict:
    x, sr = sf.read(path, dtype="float32")
    if x.ndim == 1:
        x = x[None]
    nonfinite = int((~np.isfinite(x)).sum())
    peak = float(np.abs(x).max()) if x.size else 0.0
    clip = float((np.abs(x) >= 0.999).mean()) if x.size else 0.0
    rms = float(np.sqrt((x ** 2).mean())) if x.size else 0.0
    spec = np.abs(np.fft.rfft(x[0] / (peak + 1e-9)))
    spec_db = 20 * np.log10(spec + 1e-12)
    centroid = float((np.arange(len(spec)) * spec).sum() / (spec.sum() + 1e-12))
    return dict(seconds=round(len(x.T) / sr, 2), sr=sr, channels=x.shape[0],
                nonfinite=nonfinite, peak=round(peak, 4),
                clip_fraction=round(clip, 6), rms=round(rms, 4),
                silent=bool(rms < 1e-4),
                spectral_centroid_bins=round(centroid, 1))


def main() -> int:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "/data/yue2/rc7/e2e_matrix")
    out = {}
    for arm_dir in sorted(root.glob("*_s*")):
        wav = arm_dir / "song.wav"
        if wav.is_file():
            out[arm_dir.name] = {"arm": arm_dir.name.split("_")[0], **stats(wav)}
    for name, s in out.items():
        print(name, json.dumps(s))
    (root / "audio_sanity.json").write_text(json.dumps(out, indent=1))
    print(f"[saved] {root}/audio_sanity.json")
    bad = [n for n, s in out.items() if s["nonfinite"] or s["silent"] or s["clip_fraction"] > 0.01]
    print("SANITY:", "PASS" if not bad else f"FAIL {bad}")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
