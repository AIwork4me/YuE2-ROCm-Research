#!/usr/bin/env python3
"""Reference-free objective audio diagnostics for formal YuE2 generations."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def analyze(path: Path, sr_target: int = 48000) -> dict:
    x, sr = sf.read(str(path), always_2d=True, dtype="float64")
    mono = x.mean(axis=1)
    if sr != sr_target:
        mono = librosa.resample(mono, orig_sr=sr, target_sr=sr_target)
        sr = sr_target
    duration = len(mono) / float(sr)
    rms = float(np.sqrt(np.mean(mono * mono)))
    peak = float(np.max(np.abs(x)))
    crest_db = float(20 * np.log10((peak + 1e-12) / (rms + 1e-12)))
    rms_db = float(20 * np.log10(rms + 1e-12))
    clip = float(np.mean(np.abs(x) >= 0.999))
    silence = float(np.mean(np.abs(mono) < 1e-4))
    stereo_corr = None
    if x.shape[1] >= 2:
        a, b = x[:, 0], x[:, 1]
        stereo_corr = float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else None
    n_fft, hop = 2048, 512
    stft = np.abs(librosa.stft(mono.astype(np.float32), n_fft=n_fft, hop_length=hop))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    power = stft ** 2
    centroid_frames = (freqs[:, None] * stft).sum(0) / (stft.sum(0) + 1e-12)
    centroid = float(np.mean(centroid_frames))
    bandwidth = float(np.mean(librosa.feature.spectral_bandwidth(S=stft, sr=sr)))
    flatness = float(np.mean(librosa.feature.spectral_flatness(S=stft)))
    rolloff = float(np.mean(librosa.feature.spectral_rolloff(S=stft, sr=sr, roll_percent=0.85)))
    zcr = float(np.mean(librosa.feature.zero_crossing_rate(mono, hop_length=hop)))
    onset_env = librosa.onset.onset_strength(y=mono.astype(np.float32), sr=sr, hop_length=hop)
    onsets = librosa.onset.onset_detect(onset_envelope=onset_env, sr=sr, hop_length=hop)
    onset_density = float(len(onsets) / max(duration, 1e-9))
    chroma = librosa.feature.chroma_stft(S=stft, sr=sr)
    cmean = chroma.mean(axis=1)
    p = cmean / (cmean.sum() + 1e-12)
    chroma_entropy = float(-(p * np.log(p + 1e-12)).sum() / np.log(len(p)))
    # frame RMS dynamic range (95th - 10th percentile of nonzero frames)
    frame_rms = librosa.feature.rms(y=mono.astype(np.float32), frame_length=n_fft, hop_length=hop)[0]
    nz = frame_rms[frame_rms > 1e-5]
    dyn_db = float(20 * np.log10((np.percentile(nz, 95) + 1e-12) / (np.percentile(nz, 10) + 1e-12))) if len(nz) else None
    # spectral energy ratios
    total_power = float(power.sum() + 1e-12)
    low_ratio = float(power[freqs < 250].sum() / total_power)
    mid_ratio = float(power[(freqs >= 250) & (freqs < 4000)].sum() / total_power)
    high_ratio = float(power[freqs >= 4000].sum() / total_power)
    return {
        "sha256": sha256_file(path),
        "bytes": path.stat().st_size,
        "duration_s": round(duration, 6),
        "sample_rate": int(sr),
        "channels": int(x.shape[1]),
        "rms": round(rms, 8),
        "peak": round(peak, 8),
        "rms_db": round(rms_db, 4),
        "crest_db": round(crest_db, 4),
        "clip_fraction": round(clip, 10),
        "silence_fraction": round(silence, 8),
        "stereo_correlation": round(stereo_corr, 6) if stereo_corr is not None else None,
        "spectral_centroid_hz": round(centroid, 3),
        "spectral_bandwidth_hz": round(bandwidth, 3),
        "spectral_rolloff85_hz": round(rolloff, 3),
        "spectral_flatness": round(flatness, 8),
        "zero_crossing_rate": round(zcr, 6),
        "onset_density_per_s": round(onset_density, 4),
        "chroma_entropy": round(chroma_entropy, 6),
        "dynamic_range_db": round(dyn_db, 4) if dyn_db is not None else None,
        "low_energy_ratio": round(low_ratio, 6),
        "mid_energy_ratio": round(mid_ratio, 6),
        "high_energy_ratio": round(high_ratio, 6),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    raw = Path(args.raw_dir)
    rows = []
    for variant in ("bf16", "int8"):
        path = raw / f"formal_records_{variant}.jsonl"
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("status") != "success" or not rec.get("formal_record"):
                continue
            wav = raw / "wavs" / variant / f"{rec['request_id']}.wav"
            if not wav.is_file():
                continue
            m = analyze(wav)
            m.update({
                "formal_request_id": rec["request_id"],
                "variant": variant,
                "spec_id": rec["spec"]["spec_id"],
                "group": rec["spec"]["group"],
                "language": rec["spec"]["language"],
                "ode_steps": rec["spec"]["ode_steps"],
            })
            rows.append(m)
            print(f"{rec['request_id']} dur={m['duration_s']}s centroid={m['spectral_centroid_hz']}Hz "
                  f"clip={m['clip_fraction']} silence={m['silence_fraction']}", flush=True)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
    print(f"wrote {len(rows)} rows to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
