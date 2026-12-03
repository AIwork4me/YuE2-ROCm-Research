"""Independently audit frozen, single-chunk gfx1151 song baselines."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import wave


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_pcm(wav):
    with wave.open(str(wav), "rb") as stream:
        require((stream.getframerate(), stream.getnchannels(), stream.getsampwidth(), stream.getcomptype())
                == (48000, 2, 2, "NONE"), "WAV format")
        frames = stream.getnframes()
        remaining = frames
        nonzero = False
        while remaining:
            count = min(remaining, 65536)
            block = stream.readframes(count)
            require(len(block) == count * 4, "PCM payload truncated")
            nonzero = nonzero or any(block)
            remaining -= count
    require(nonzero, "PCM payload empty or silent")
    return frames


def exact_integer(pattern, log, name):
    matches = re.findall(pattern, log, re.MULTILINE)
    require(len(matches) == 1, name)
    return int(matches[0])


def audit(path, receipt, expected):
    require(receipt["run_id"] == receipt["attempt_id"] == path.name, "attempt identity")
    require(receipt["roster_slot_id"] == expected["slot"], "roster slot")
    require(receipt["experiment_id"] == "AD_HOC", "frozen ad hoc baseline arm")
    for key in ("source_commit", "binary_hash", "model_hash", "vae_hash", "input_hash"):
        require(receipt[key] == expected[key], key)
    require(expected["timing"] == "T-COLD" and receipt["thermals"] == "fresh_process",
            "timing boundary")
    require(receipt["status"] == "OUTPUT_OBSERVED" and receipt["return_code"] == 0,
            "successful attempt required")
    require("velocity_evaluations_observed" not in receipt,
            "baseline runner did not directly observe velocity evaluations")

    log_file = path / "engine.log"
    log = log_file.read_text(encoding="utf-8")
    devices = re.findall(r"^  Device (\d+): ([^,]+), (gfx[0-9a-z]+) \([^\n]+$", log, re.MULTILINE)
    require(devices == [("0", "AMD Radeon(TM) 8060S Graphics", "gfx1151")],
            "physical device identity")
    backends = re.findall(r"^\[Load\] (LM|KV|NAR|VAE) backend: ([^ \n]+)(?: \(CPU threads: \d+\))?$",
                          log, re.MULTILINE)
    require(sorted(backends) == [(name, "ROCm0") for name in ("KV", "LM", "NAR", "VAE")],
            "backend placement")
    require(receipt["pipeline"]["backends_logged"] == [list(pair) for pair in sorted(backends)]
            and receipt["pipeline"]["device_enumeration_gfx1151"] is True, "backend receipt")

    counts = {}
    for label, key in (("Score", "abc_tokens"), ("Semantic", "semantic_tokens")):
        count = exact_integer(rf"^\[AR\] {label} song 0: (\d+) tokens$", log, key)
        eos = exact_integer(rf"^\[AR\] {label} song 0: end token at step (\d+)$", log, label + " EOS")
        require(count == eos == expected[key], key + " expected workload")
        stage = receipt["pipeline"][label]
        require(stage["tokens"] == count and stage["natural_eos"] is True and stage["truncated"] is False
                and stage["attempts"] == 1 and stage["per_attempt_tokens"] == [count], key + " receipt")
        counts[key] = count

    stream = [int(token) for token in (path / "tokens.csv").read_text(encoding="ascii").strip().split(",")]
    require(len(stream) == counts["semantic_tokens"] and all(0 <= t < 32768 for t in stream),
            "semantic token artifact")
    lat_frames = exact_integer(r"^\[NAR\] Song 0: (\d+) frames .*?, 1 chunk of \d+, 1 variation$", log, "NAR frames")
    require(lat_frames == counts["semantic_tokens"], "NAR frames differ from semantic tokens")
    steps = [(int(step), int(total), int(ms)) for step, total, ms in
             re.findall(r"^\[NAR\] Step (\d+)/(\d+), (\d+) ms$", log, re.MULTILINE)]
    require([(i, total) for i, total, _ in steps] == [(i, 32) for i in range(1, 33)], "NAR step sequence")

    require(receipt["pipeline"]["nar_step_callbacks"] == [[list(row) for row in steps]],
            "NAR callback evidence differs from receipt")
    require(receipt["pipeline"]["executed_32_steps_each_chunk"] is True, "NAR step count claim")
    accepted = exact_integer(
        rf"^\[NAR\] Solved: T_lat={lat_frames}, 1 variations, 32 steps \(midpoint, (\d+) evaluations\),",
        log, "midpoint velocity summary")
    require(accepted == 64, "midpoint velocity evaluation count")
    retries = len(re.findall(r"^\[NAR\] Check FAILED.*velocity at step", log, re.MULTILINE))

    wav = path / "song.wav"
    frames = read_pcm(wav)
    vae_frames = exact_integer(r"^\[VAE\] Tiled decode done: \d+ tiles -> T_audio=(\d+) .*", log, "VAE frames")
    require(vae_frames == frames == 1920 * lat_frames - 64, "VAE/WAV frame count versus latent length")
    require(frames == receipt["audio_frames"], "WAV frame count")
    audio_hash = file_sha256(wav)
    require(audio_hash == receipt["audio_sha256"], "WAV hash")
    duration = frames / 48000
    require(math.isclose(duration, receipt["audio_seconds"], rel_tol=1e-10), "WAV duration claim")
    elapsed = receipt["client_generation_seconds"]
    require(isinstance(elapsed, (int, float)) and 0 < elapsed < math.inf, "wall time")
    vae_ms = exact_integer(r"^\[VAE\] Tiled decode done: .*?, (\d+) ms$", log, "VAE wall summary")
    require(elapsed * 1000 + 20 >= sum(ms for _, _, ms in steps) + vae_ms,
            "Process time is shorter than the disjoint NAR and VAE phase times")
    pipeline_times = re.findall(r"^\[Pipeline\] Done: 1 tracks, \d+\.\d s of audio in (\d+\.\d) s ",
                                log, re.MULTILINE)
    require(len(pipeline_times) == 1 and elapsed + 0.051 >= float(pipeline_times[0]),
            "Process time is shorter than the full pipeline phase")
    rtf = elapsed / duration
    require(math.isclose(rtf, receipt["rtf"], rel_tol=1e-10), "RTF claim")
    return dict(counts, status="BASELINE_OBSERVED", slot=expected["slot"],
                attempt_id=path.name, timing="T-COLD", audio_frames=frames, audio_seconds=duration,
                rtf=rtf, realtime_factor=duration / elapsed, wall_seconds=elapsed,
                nar_steps_observed=len(steps), nar_step_wall_seconds=sum(ms for _, _, ms in steps) / 1000,
                velocity_evaluations_accepted=accepted, velocity_retry_log_count=retries,
                output_sha256=audio_hash,
                log_sha256=file_sha256(log_file), token_stream_sha256=file_sha256(path / "tokens.csv"),
                backend_observation="ROCm0 module load; per-operation placement requires a separate trace")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("attempt", type=Path)
    parser.add_argument("identity_lock", type=Path)
    options = parser.parse_args()
    receipt = json.loads((options.attempt / "receipt.json").read_text(encoding="utf-8"))
    identity = json.loads(options.identity_lock.read_text(encoding="utf-8-sig"))
    print(json.dumps(audit(options.attempt, receipt, identity), indent=2))
