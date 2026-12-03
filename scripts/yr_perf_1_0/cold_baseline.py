"""Run one fresh-process yue-synth attempt and retain its local evidence."""

import argparse
import hashlib
import json
import os
import re
import subprocess
import time
import uuid
import wave
from pathlib import Path


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def baseline_request(path, slot, ad_hoc):
    data = path.read_bytes()
    body = json.loads(data)
    expected = {"cot": "full", "steps": 32, "solver": "midpoint", "output_format": "wav16",
                "duration": 360, "lm_batch_size": 1, "synth_batch_size": 1}
    if any(body.get(key) != value for key, value in expected.items()):
        raise ValueError("Request changes the baseline generation contract")
    if any(type(body.get(seed)) is not int or body[seed] < 0 for seed in ("lm_seed", "seed")):
        raise ValueError("Both seeds must be fixed nonnegative integers")
    if any(body.get(key) for key in ("abc", "semantic_tokens", "source_tokens", "adapter", "adapters")):
        raise ValueError("Baseline requires fresh ABC and Semantic generation with unadapted weights")
    if not ad_hoc:
        protocol_file = Path(__file__).resolve().parents[2] / "research/windows_gfx1151/yr_perf_1_0/EXPERIMENT_PROTOCOL.json"
        roster = json.loads(protocol_file.read_text(encoding="utf-8"))["roster"]
        expected_hashes = {name: row["request_sha256"] for row in roster for name in row["slots"]}
        if expected_hashes.get(slot) != hashlib.sha256(data).hexdigest():
            raise ValueError("Request SHA-256 differs from the frozen baseline slot")
    return data


def stage_receipt(log):
    log = log.replace("\r\n", "\n")
    fields = {}
    for stage in ("Score", "Semantic"):
        finals = re.findall(rf"^\[AR\] {stage} song 0: (\d+) tokens( \(truncated\))?$", log, re.MULTILINE)
        eos = re.findall(rf"\[AR\] {stage} song 0: end token at step (\d+)", log)
        fields[stage] = {
            "attempts": len(finals),
            "tokens": int(finals[-1][0]) if finals else None,
            "natural_eos": bool(finals and not finals[-1][1] and eos),
            "truncated": bool(finals[-1][1]) if finals else None,
            "per_attempt_tokens": [int(count) for count, _ in finals],
        }
    metrics = re.findall(r"\[NAR\] Step (\d+)/(\d+), (\d+) ms", log)
    chunks, current = [], []
    for step, total, elapsed in metrics:
        if int(step) == 1 and current:
            chunks.append(current)
            current = []
        current.append([int(step), int(total), int(elapsed)])
    if current:
        chunks.append(current)
    fields["nar_step_callbacks"] = chunks
    fields["executed_32_steps_each_chunk"] = bool(chunks) and all(
        [(row[0], row[1]) for row in chunk] == [(step, 32) for step in range(1, 33)]
        for chunk in chunks
    )
    fields["backends_logged"] = sorted(set(re.findall(r"\[Load\] (\w+) backend: (\w+)", log)))
    fields["device_enumeration_gfx1151"] = bool(re.search(r"(gfx1151|arch 1151)", log))
    return fields


def inspect_wave(path):
    with wave.open(str(path), "rb") as wav:
        if (wav.getnchannels(), wav.getframerate(), wav.getsampwidth()) != (2, 48_000, 2):
            raise ValueError("Expected 48 kHz stereo PCM16")
        expected_frames = wav.getnframes()
        pcm = wav.readframes(expected_frames)
        if not expected_frames or len(pcm) != expected_frames * 4 or not any(pcm):
            raise ValueError("PCM is empty, truncated or silent")
    return {"audio_frames": expected_frames, "audio_seconds": expected_frames / 48_000,
            "audio_sha256": digest(path)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--engine", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--vae", type=Path, required=True)
    p.add_argument("--request", type=Path, required=True)
    p.add_argument("--output-root", type=Path, required=True)
    p.add_argument("--slot", required=True)
    p.add_argument("--previous-attempt")
    p.add_argument("--trace", action="store_true", help="Request GGML backend splits from the diagnostics build")
    p.add_argument("--graph-off", action="store_true", help="Run the explicit GGML graph-disabled ablation")
    p.add_argument("--ad-hoc", action="store_true", help="Run an unpublished request outside the baseline roster")
    p.add_argument("--timeout", type=float, default=1800)
    a = p.parse_args()
    if "HSA_OVERRIDE_GFX_VERSION" in os.environ:
        p.error("Architecture override is present")
    if "GGML_CUDA_DISABLE_GRAPHS" in os.environ:
        p.error("Use --graph-off to record the graph override in the experiment identity")
    source_commit = "81f3200e8b138b9a20077422d40bcfaaf204b353"
    attempt = uuid.uuid4().hex
    out = a.output_root.resolve() / attempt
    out.mkdir(parents=True)
    engine, model, vae, request = [item.resolve() for item in (a.engine, a.model, a.vae, a.request)]
    command = [str(engine), "--device", "ROCm0", "--model", str(model), "--vae", str(vae),
               "--request", str(request), "--out", str(out / "song.wav"),
               "--score", str(out / "score.abc"), "--tokens", str(out / "tokens.csv")]
    start = time.perf_counter()
    experiment = "WP05-graph-off" if a.graph_off else "WP01-cold-cli"
    receipt = {
        "mission_id": "YR-PERF-1.0", "experiment_id": "AD_HOC" if a.ad_hoc else experiment,
        "run_id": attempt, "attempt_id": attempt, "roster_slot_id": a.slot,
        "source_commit": source_commit, "previous_attempt": a.previous_attempt,
        "status": "STARTED", "thermals": "fresh_process_traced" if a.trace else "fresh_process", "command": command,
    }
    with (out / "started.json").open("x", encoding="utf-8") as file:
        json.dump(receipt, file, indent=2)
    try:
        baseline_request(request, a.slot, a.ad_hoc)
        receipt.update(binary_hash=digest(engine), model_hash=digest(model), vae_hash=digest(vae),
                       input_hash=digest(request))
        start = time.perf_counter()
        environment = os.environ.copy()
        if a.trace:
            environment.update(YUE2_GGML_DEBUG="1", GGML_SCHED_DEBUG="1", GGML_CUDA_GRAPH_DEBUG="1")
        if a.graph_off:
            environment["GGML_CUDA_DISABLE_GRAPHS"] = "1"
        with (out / "engine.log").open("xb") as log:
            completed = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=a.timeout,
                                       cwd=engine.parent, env=environment, check=False)
        receipt["client_generation_seconds"] = time.perf_counter() - start
        receipt["return_code"] = completed.returncode
        if completed.returncode:
            raise ValueError(f"engine return code {completed.returncode}")
        receipt.update(inspect_wave(out / "song.wav"))
        receipt["rtf"] = receipt["client_generation_seconds"] / receipt["audio_seconds"]
        receipt["pipeline"] = stage_receipt((out / "engine.log").read_text(encoding="utf-8", errors="replace"))
        receipt["status"] = "OUTPUT_OBSERVED"
    except (ValueError, OSError, subprocess.TimeoutExpired, wave.Error) as exc:
        receipt.update(status="FAILED", error=str(exc), observed_seconds=time.perf_counter() - start)
    finally:
        with (out / "receipt.json").open("x", encoding="utf-8") as file:
            json.dump(receipt, file, indent=2)
    print(out / "receipt.json")
    return int(receipt["status"] != "OUTPUT_OBSERVED")


if __name__ == "__main__":
    raise SystemExit(main())
