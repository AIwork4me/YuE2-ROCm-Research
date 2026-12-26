#!/usr/bin/env python3
"""ASR-based lyric coverage diagnostics for formal YuE2 generations.

Raw ASR transcripts are written ONLY to the private persistent NFS location and
never committed.  Public output contains numeric error/coverage metrics, lengths,
hashes and archive identifiers.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch
from transformers import pipeline


def sha256_path(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_prompt(path: Path) -> str:
    lines = path.read_text(encoding="utf-8").splitlines()
    idx = next(i for i, line in enumerate(lines) if line.strip() == "LYRICS:")
    return "\n".join(lines[idx + 1:]).strip()


def strip_section_tags(s: str) -> str:
    return re.sub(r"\[[^\]]*\]", " ", s)


def normalize_en(s: str) -> list[str]:
    s = unicodedata.normalize("NFKC", s).casefold()
    s = re.sub(r"[^a-z0-9']+", " ", s)
    return s.split()


def normalize_zh(s: str) -> list[str]:
    s = unicodedata.normalize("NFKC", s)
    s = re.sub(r"\[[^\]]*\]", "", s)
    out = []
    for ch in s:
        if "\u4e00" <= ch <= "\u9fff" or ch.isalnum():
            out.append(ch)
    return out


def edit_distance(a: list[str], b: list[str]) -> int:
    # standard Levenshtein with O(min) memory
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (0 if x == y else 1)))
        prev = cur
    return prev[-1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", required=True)
    ap.add_argument("--protocol", required=True)
    ap.add_argument("--model-dir", default=os.environ.get("YUE2_WHISPER_DIR", "models/whisper-small"))
    ap.add_argument("--private-transcript-dir", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--only-ids", default="")
    args = ap.parse_args()
    protocol = json.loads(Path(args.protocol).read_text(encoding="utf-8"))
    root = Path(args.protocol).resolve().parent.parent
    raw = Path(args.raw_dir)
    private_dir = Path(args.private_transcript_dir)
    private_dir.mkdir(parents=True, exist_ok=True)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    asr = pipeline(
        "automatic-speech-recognition",
        model=args.model_dir,
        device=args.device,
        chunk_length_s=30,
        stride_length_s=5,
    )
    only = set(x for x in args.only_ids.split(",") if x)
    existing = {}
    if output.exists():
        for line in output.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                existing[r["formal_request_id"]] = r
    rows = []
    count = 0
    for variant in ("bf16", "int8"):
        rec_path = raw / f"formal_records_{variant}.jsonl"
        if not rec_path.exists():
            continue
        for line in rec_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("status") != "success" or not rec.get("formal_record"):
                continue
            rid = rec["request_id"]
            if only and rid not in only:
                continue
            if rid in existing:
                rows.append(existing[rid])
                continue
            if args.limit and count >= args.limit:
                continue
            count += 1
            spec = rec["spec"]
            prompt_text = parse_prompt(root / protocol["prompt_files"][spec["prompt_id"]]["file"])
            wav_path = raw / "wavs" / variant / f"{rid}.wav"
            audio, sr = sf.read(str(wav_path), always_2d=True, dtype="float32")
            mono = audio.mean(axis=1)
            if sr != 16000:
                mono = librosa.resample(mono, orig_sr=sr, target_sr=16000)
            lang = "zh" if spec["language"] == "zh" else "en"
            result = asr(mono, generate_kwargs={"language": lang, "task": "transcribe"},
                         return_timestamps=False)
            transcript = (result.get("text") or "").strip()
            private_path = private_dir / f"{rid}.txt"
            private_path.write_text(transcript, encoding="utf-8")
            ref_clean = strip_section_tags(prompt_text)
            if lang == "en":
                ref_units = normalize_en(ref_clean)
                hyp_units = normalize_en(transcript)
                unit = "word"
            else:
                ref_units = normalize_zh(ref_clean)
                hyp_units = normalize_zh(transcript)
                unit = "char"
            dist = edit_distance(ref_units, hyp_units)
            ref_len = max(len(ref_units), 1)
            coverage = max(0.0, 1.0 - dist / ref_len)
            ref_counts = Counter(ref_units)
            hyp_counts = Counter(hyp_units)
            overlap = sum((ref_counts & hyp_counts).values())
            recall = overlap / max(len(ref_units), 1)
            precision = overlap / max(len(hyp_units), 1)
            row = {
                "formal_request_id": rid,
                "variant": variant,
                "spec_id": spec["spec_id"],
                "group": spec["group"],
                "language": lang,
                "asr_model": "openai/whisper-small",
                "unit": unit,
                "ref_units": len(ref_units),
                "asr_units": len(hyp_units),
                "edit_distance": int(dist),
                "error_rate": round(dist / ref_len, 6),
                "coverage": round(coverage, 6),
                "token_recall": round(recall, 6),
                "token_precision": round(precision, 6),
                "asr_char_count": len(transcript),
                "private_transcript_archive_id": f"nfs-asr-{rid}",
                "private_transcript_sha256": sha256_path(private_path),
                "private_transcript_bytes": private_path.stat().st_size,
                "private_transcript_reason": "raw ASR transcript kept off public Git; publish numeric/hash only",
            }
            rows.append(row)
            (Path(args.output)).write_text("", encoding="utf-8")  # noop to ensure dir
            with output.open("w", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
            print(f"{rid} {unit} err={row['error_rate']:.3f} cov={row['coverage']:.3f} "
                  f"asr_units={len(hyp_units)}", flush=True)
            del audio, mono
    with output.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
    print(f"wrote {len(rows)} rows to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
