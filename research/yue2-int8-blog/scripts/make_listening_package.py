#!/usr/bin/env python3
"""Create paired MP3 listening excerpts from selected formal BF16/INT8 pairs."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import imageio_ffmpeg
import soundfile as sf


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", required=True)
    ap.add_argument("--package", required=True)
    ap.add_argument("--pairs", default="S01_01,S07_01,S13_01,S19_01,S28_01,S30_01")
    args = ap.parse_args()
    raw = Path(args.raw_dir)
    pkg = Path(args.package)
    out_root = pkg / "blog" / "listening"
    out_root.mkdir(parents=True, exist_ok=True)
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    records = {}
    for variant in ("bf16", "int8"):
        rec_path = raw / f"formal_records_{variant}.jsonl"
        if not rec_path.exists():
            continue
        for line in rec_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("status") == "success" and rec.get("formal_record"):
                records[(variant, rec["spec"]["spec_id"], rec["spec"]["seed"])] = rec
    manifest = {"schema": 1, "codec": "mp3 128kbps 44.1kHz stereo", "clips": []}
    for spec_id in [x.strip() for x in args.pairs.split(",") if x.strip()]:
        # pick the first seed available for both variants (formal specs use S##_01/02 ids)
        candidate_pairs = []
        for key in records:
            variant, sid, seed = key
            if sid == spec_id:
                candidate_pairs.append(key)
        seeds = sorted({seed for v, s, seed in candidate_pairs if s == spec_id})
        if not seeds:
            print("skip missing spec", spec_id)
            continue
        seed = seeds[0]
        both = all((v, spec_id, seed) in records for v in ("bf16", "int8"))
        if not both:
            print("skip unpaired spec", spec_id, seed)
            continue
        for variant in ("bf16", "int8"):
            rec = records[(variant, spec_id, seed)]
            src = raw / "wavs" / variant / f"{rec['request_id']}.wav"
            info = sf.info(str(src))
            dur = info.duration
            start = 0.0
            length = dur
            if spec_id.startswith(("S28", "S30")):
                # Long-song formal rows early-EOS at different lengths by variant;
                # compare the same 30 s opening window for both.
                start = 0.0
                length = min(30.0, dur)
            elif dur > 90.0:
                start = 15.0
                length = 60.0
            sub = out_root / variant
            sub.mkdir(parents=True, exist_ok=True)
            dst = sub / f"{variant}_{spec_id}.mp3"
            cmd = [ffmpeg, "-y", "-loglevel", "error", "-ss", f"{start:.3f}", "-t", f"{length:.3f}",
                   "-i", str(src), "-codec:a", "libmp3lame", "-b:a", "128k", "-ar", "44100",
                   "-ac", "2", str(dst)]
            subprocess.run(cmd, check=True)
            mp3_info = sf.info(str(dst))
            manifest["clips"].append({
                "variant": variant,
                "spec_id": spec_id,
                "seed": seed,
                "formal_request_id": rec["request_id"],
                "source_audio_sha256": rec["audio"]["sha256"],
                "source_audio_duration_s": round(dur, 6),
                "excerpt_start_s": start,
                "excerpt_length_s": round(length, 6),
                "mp3_relative_path": str(dst.relative_to(pkg)),
                "mp3_sha256": sha256_file(dst),
                "mp3_bytes": dst.stat().st_size,
                "mp3_duration_s": round(mp3_info.duration, 6),
            })
            print(f"made {dst} ({mp3_info.duration:.2f}s, {dst.stat().st_size/1024:.0f} KiB)")
    (pkg / "evidence" / "quality").mkdir(parents=True, exist_ok=True)
    (pkg / "evidence" / "quality" / "listening_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_root / "README.md").write_text(
        "# Paired listening excerpts\n\n"
        "These MP3 excerpts are generated from the paired formal requests listed in\n"
        "`../../evidence/quality/listening_manifest.json`. Each pair uses the same\n"
        "prompt, seed and sampling parameters; BF16 and INT8 outputs are independent\n"
        "GPU realizations (not bit-identical). Long songs are 60 s excerpts starting\n"
        "at 15 s; 40.96 s requests are complete. Human preference/MOS scoring is\n"
        "pending; do not treat these clips as a formal listening test.\n",
        encoding="utf-8")
    print(f"wrote {len(manifest['clips'])} clips")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
