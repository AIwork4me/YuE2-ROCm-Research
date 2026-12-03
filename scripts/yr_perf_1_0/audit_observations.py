"""Independently check audio, EOS, solver callbacks and reported backends in one CLI trace."""

import argparse
import hashlib
import json
import re
from pathlib import Path
import wave


def validate_observations(log, audio):
    log = log.replace("\r\n", "\n")
    errors = []
    result = {"violations": errors}
    gpu_lines = re.findall(r"^\s*Device (\d+):[^\n]*\b(gfx\d+)\b", log, re.MULTILINE)
    if ("0", "gfx1151") not in gpu_lines:
        errors.append("WRONG_ARCH")
    assignments = re.findall(r"^\[Load\] (LM|NAR|VAE) backend: (\w+)", log, re.MULTILINE)
    if {stage for stage, _ in assignments} != {"LM", "NAR", "VAE"} or any(
        device != "ROCm0" for _, device in assignments
    ):
        errors.append("NON_HIP_STAGE")
    if re.search(r"## SPLIT #\d+: (?:CPU|Vulkan\d+)", log):
        errors.append("NON_HIP_GRAPH_SPLIT")

    for label, code in [("Score", "ABC"), ("Semantic", "SEMANTIC")]:
        summaries = list(re.finditer(rf"^\[AR\] {label} song 0: (\d+) tokens( \(truncated\))?$", log, re.MULTILINE))
        if not summaries or int(summaries[-1][1]) == 0:
            errors.append(f"{code}_MISSING")
            continue
        tokens, truncated = summaries[-1].groups()
        result[f"{code.lower()}_tokens"] = int(tokens)
        if truncated:
            errors.append(f"{code}_TRUNCATED")
        else:
            start = summaries[-2].end() if len(summaries) > 1 else 0
            events = re.findall(rf"\[AR\] {label} song 0: end token at step (\d+)", log[start:summaries[-1].start()])
            if events != [tokens]:
                errors.append(f"{code}_EOS_MISSING")

    blocks, current = [], []
    for match in re.finditer(r"\[NAR\] (?:(?:Step (\d+)/(\d+), \d+ ms)|(?:Solved: .*?, (\d+) steps \((\w+), (\d+) evaluations\)))", log):
        step, requested, completed, solver, evaluations = match.groups()
        if step:
            current.append((int(step), int(requested)))
        else:
            blocks.append(current)
            current = []
            if (completed, solver, evaluations) != ("32", "midpoint", "64"):
                errors.append("ODE_SOLVER_EVALUATIONS")
    expected = [(step, 32) for step in range(1, 33)]
    if current or not blocks or any(block != expected for block in blocks):
        errors.append("ODE_STEP_SEQUENCE")
    result["actual_steps_per_chunk"] = [len(block) for block in blocks]

    try:
        with wave.open(str(audio), "rb") as wav:
            frames = wav.getnframes()
            if "semantic_tokens" in result and frames != 1920 * result["semantic_tokens"] - 64:
                errors.append("PCM_FRAME_COUNT_MISMATCH")
            if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (48_000, 2, 2):
                errors.append("PCM_FORMAT")
            samples = wav.readframes(frames)
            if not frames or len(samples) != frames * wav.getnchannels() * wav.getsampwidth():
                errors.append("PCM_LENGTH")
            elif not any(samples):
                errors.append("PCM_SILENT")
        result.update(frames=frames, audio_seconds=frames / 48_000)
        with audio.open("rb") as stream:
            result["audio_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    except (wave.Error, OSError, EOFError):
        errors.append("PCM_UNREADABLE")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("audio", type=Path)
    args = parser.parse_args()
    result = validate_observations(args.log.read_text(encoding="utf-8", errors="replace"), args.audio)
    print(json.dumps(result, indent=2))
    return int(bool(result["violations"]))


if __name__ == "__main__":
    raise SystemExit(main())
