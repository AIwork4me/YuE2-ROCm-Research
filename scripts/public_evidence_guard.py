#!/usr/bin/env python3
"""Current-tree structured evidence guard; never prints receipt values.

Scan tracked JSON/JSONL, gzip JSONL, CSV headers and NPZ member names regardless of directory. Historical objects, prose,
CSV bodies, binaries and unknown field names require separate rights review.
"""
from __future__ import annotations

import csv
import gzip
import json
import zipfile
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN = {
    "target", "reference_lyrics", "reference_tokens", "control_prompt",
    "style_target", "tags_full", "genre_raw", "audio_path",
    "texts", "raw_texts", "transcripts", "top_rows", "top5_ids", "top1_sequence",
    "raw_chunks", "phonemes", "text", "lyrics", "transcript",
    "asr_text", "generation_prompt", "prompt_text", "title",
    "text_raw", "raw_text", "raw_lyrics", "asr_transcript",
    "token_ids", "llm_token_ids", "fallback_raw0", "fallback_text", "fallback_texts",
    "text_head", "text_tail", "first_ids", "last_ids", "first_text", "loop_block_text", "loop_block_tokens", "abc_ids", "tokens_fed",
    "reference_text", "transcription", "raw_transcript",
}
NOT_PUBLIC = {"evidence/per_song.jsonl"}
# These three keys also occur as non-lyric hardware/run metadata outside
# legacy evidence/. Only scalars are allowed; nested objects are still scanned.
METADATA = {"target", "title", "audio_path"}


def sensitive_paths(obj, location="", *, legacy=True):
    if isinstance(obj, dict):
        for key, value in obj.items():
            here = f"{location}.{key}" if location else key
            normalized = key.casefold()
            allowed = (
                (normalized == "target" and isinstance(value, str)
                 and value.startswith("gfx"))
                or (normalized == "phonemes" and isinstance(value, (int, float))
                    and not isinstance(value, bool))
                or (not legacy and normalized in METADATA
                    and (value is None or isinstance(value, (str, int, float, bool))))
            )
            if (normalized in FORBIDDEN and not allowed) or (normalized == "prefix" and isinstance(value, list)):
                yield here
            else:
                yield from sensitive_paths(value, here, legacy=legacy)
    elif isinstance(obj, list):
        for i, value in enumerate(obj):
            yield from sensitive_paths(value, f"{location}[{i}]", legacy=legacy)


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def inspect_file(path: Path, *, legacy=True):
    """Yield field locations only. Never print raw text or a full JSON row."""
    if path.suffix.casefold() == ".csv":
        columns = {"text", "texts", "raw_text", "lyrics", "prompt", "prompt_text", "transcript",
                   "ref_top1", "cand_top1", "toprows_ref_top1", "toprows_cand_top1",
                   "top1_a_at_div", "top1_b_at_div", "top1", "top5_ids",
                   "token_ids", "llm_token_ids", "abc_ids", "tokens_fed"}
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for column in next(csv.reader(stream, strict=True), []):
                key = column.strip().casefold()
                if key in columns or (key == "title" and path.name == "selected_prompts_24.csv"):
                    yield f"private CSV column {key}"
    elif path.suffix.casefold() == ".npz":
        # Read the ZIP directory only. Never deserialize NumPy pickles in CI.
        with zipfile.ZipFile(path) as arrays:
            if any(name.casefold().startswith(("tokens::", "top1::", "first_repeat__input_ids"))
                   or name.casefold() in {"sr.npy", "sb.npy"}
                   for name in arrays.namelist()):
                yield "private ASR token array"
    elif path.suffix.casefold() == ".jsonl" or path.name.casefold().endswith(".jsonl.gz"):
        opener = gzip.open if path.suffix.casefold() == ".gz" else open
        with opener(path, "rt", encoding="utf-8") as stream:
            for n, line in enumerate(stream, 1):
                if line.strip():
                    obj = json.loads(line, object_pairs_hook=unique_object)
                    yield from (f"line {n}: {key}" for key in sensitive_paths(obj, legacy=legacy))
    elif path.suffix.casefold() == ".json":
        obj = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_object)
        yield from sensitive_paths(obj, legacy=legacy)


def scan(root: Path):
    names = subprocess.check_output(
        ["git", "ls-files", "-z"], cwd=root
    ).decode("utf-8").split("\0")
    for name in sorted(set(filter(None, names))):
        if name in NOT_PUBLIC:
            yield name, "prohibited raw evaluator artifact"
            continue
        path = root / name
        if path.suffix.casefold() not in {".json", ".jsonl", ".npz", ".csv"} and not path.name.casefold().endswith(".jsonl.gz"):
            continue
        if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(root.resolve()):
            yield name, "unreadable or non-regular tracked structured evidence"
            continue
        try:
            for issue in inspect_file(path, legacy=name.startswith("evidence/")):
                yield name, issue
        except (OSError, UnicodeError, ValueError, EOFError, csv.Error, zipfile.BadZipFile) as exc:
            yield name, f"invalid structured evidence: {type(exc).__name__}"


def main(root=ROOT) -> int:
    failures = 0
    for path, problem in scan(root):
        if failures < 50:
            print(f"::error file={path}::{problem}", file=sys.stderr)
        failures += 1
    if failures:
        print(f"FAIL: {failures} blocked structured evidence findings", file=sys.stderr)
        return 1
    print("PASS: all tracked JSON/JSONL scanned for blocked structured fields. CSV headers and NPZ names checked.")
    print("NOTE: not historical Git objects, prose, CSV bodies, binaries or rights clearance")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
