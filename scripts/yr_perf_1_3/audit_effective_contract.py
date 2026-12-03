"""Audit one GGML complete-song attempt at engine revision 81f3200e."""

import argparse
import hashlib
import json
import math
import re
import struct
from pathlib import Path

from scripts.yr_perf_1_0.cold_baseline import inspect_wave

SCHEMA = "yr-perf-1.3/ggml-effective-contract/1"
ENGINE_REVISION = "81f3200e8b138b9a20077422d40bcfaaf204b353"
ABC = dict(temperature=0.7, top_p=0.9, top_k=30, repetition_penalty=1.005,
           penalty_window=100, min_tokens=32, max_tokens=4096)
SEMANTIC = dict(temperature=1.0, top_p=0.95, top_k=100, repetition_penalty=1.2,
                penalty_window=50, min_tokens=200, max_tokens=9000)
FULL_REQUEST = dict(cot="full", steps=32, solver="midpoint", output_format="wav16",
                    lm_batch_size=1, synth_batch_size=1)


def sampling_projection(request, key, defaults, violations):
    overrides = request.get(key, {})
    parsed = defaults.copy()
    if not isinstance(overrides, dict):
        violations.add("E_IGNORED_SAMPLING")
        return parsed
    for field, value in overrides.items():
        default = defaults.get(field)
        allowed_types = (int,) if type(default) is int else (int, float)
        if default is None or type(value) not in allowed_types or not math.isfinite(value):
            violations.add("E_IGNORED_SAMPLING")
            continue
        parsed[field] = value
    if not (0 <= parsed["temperature"] <= 5 and 0 < parsed["top_p"] <= 1
            and parsed["top_k"] >= 1 and parsed["repetition_penalty"] > 0
            and 1 <= parsed["penalty_window"] <= 100
            and 0 <= parsed["min_tokens"] <= parsed["max_tokens"]
            and parsed["max_tokens"] >= 1):
        violations.add("E_INVALID_SAMPLING")
    if parsed != defaults:
        violations.add("E_PROFILE_SAMPLING")
    return parsed


def read_stage(log, label, parsed, cfg, violations):
    prefill = re.compile(
        rf"^\[AR\] {label} prefill: \d+ ms, CFG=([\d.]+), top_k=(\d+), "
        r"budget=(\d+), songs=(\d+), batch=(\d+)$", re.MULTILINE)
    chunks = list(prefill.finditer(log))
    effective, attempts = [], []
    for index, match in enumerate(chunks):
        observed_cfg, top_k, budget, songs, branches = match.groups()
        observed = dict(cfg=float(observed_cfg), top_k=int(top_k), max_tokens=int(budget),
                        songs=int(songs), branches=int(branches))
        effective.append(observed)
        expected_branches = 2 if cfg != 1 else 1
        if observed["branches"] != expected_branches or observed["songs"] != 1:
            violations.add("E_CFG_BRANCHES")
        if abs(observed["cfg"] - cfg) > 0.0051:
            violations.add("E_EFFECTIVE_CFG")
        if observed["top_k"] != parsed["top_k"] or observed["max_tokens"] > parsed["max_tokens"]:
            violations.add("E_EFFECTIVE_SAMPLING")
        end = chunks[index + 1].start() if index + 1 < len(chunks) else len(log)
        attempt = log[match.end():end]
        result = re.search(rf"^\[AR\] {label} song 0: (\d+) tokens( \(truncated\))?$",
                           attempt, re.MULTILINE)
        if result is None:
            attempts.append(dict(tokens=None, natural_eos=False))
            continue
        count = int(result[1])
        eos = re.findall(rf"^\[AR\] {label} song 0: end token at step (\d+)$",
                         attempt[:result.start()], re.MULTILINE)
        natural = result[2] is None and eos == [str(count)]
        if count > observed["max_tokens"] or (natural and count < parsed["min_tokens"]):
            violations.add("E_ACTUAL_TOKEN_COUNT")
        attempts.append(dict(tokens=count, natural_eos=natural))
    final = attempts[-1] if attempts else dict(tokens=None, natural_eos=False)
    return effective, {**final, "attempts": attempts}


def read_nar(log):
    roster = re.findall(r"^\[NAR\] Song 0: (\d+) frames .*?, (\d+) chunks? of \d+, 1 variations?$",
                        log, re.MULTILINE)
    chunks = []
    for index, total in re.findall(r"^\[NAR\] Step (\d+)/(\d+), \d+ ms$", log, re.MULTILINE):
        if index == "1" or not chunks:
            chunks.append([])
        chunks[-1].append([int(index), int(total)])
    expected = [[step, 32] for step in range(1, 33)]
    count = int(roster[0][1]) if len(roster) == 1 else None
    return {
        "semantic_frames": int(roster[0][0]) if len(roster) == 1 else None,
        "declared_chunks": count, "step_callbacks": chunks,
        "complete_32_step_chunks": bool(count) and count == len(chunks)
        and all(chunk == expected for chunk in chunks),
        "velocity_evaluations_observed": None,
    }


def float32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def audit(request, log):
    log = log.replace("\r\n", "\n")
    violations = set()
    requested = {name: request.get(name) for name in (
        *FULL_REQUEST, "duration", "lm_seed", "seed", "cfg_scale",
        "abc_sampling", "semantic_sampling")}
    if any(type(requested[k]) is not type(v) or requested[k] != v for k, v in FULL_REQUEST.items()):
        violations.add("E_REQUEST")
    if any(type(requested[k]) is not int or not 0 <= requested[k] <= 0xFFFFFFFF
           for k in ("lm_seed", "seed")):
        violations.add("E_SEED")
    if type(requested["duration"]) not in (float, int) or not 0 < requested["duration"] <= 360:
        violations.add("E_DURATION")
    if request.get("abc") or request.get("abc_continue"):
        violations.add("E_PRECOMPUTED_ABC")
    if any(request.get(k) for k in ("semantic_tokens", "source_tokens", "continue_semantic_tokens")):
        violations.add("E_PRECOMPUTED_SEMANTIC")
    if request.get("adapters") or request.get("adapter"):
        violations.add("E_ADAPTER")
    if any(k in request for k in ("abc_max_tokens", "semantic_max_tokens", "temperature",
                                  "top_p", "top_k", "repetition_penalty", "penalty_window", "min_tokens")):
        violations.add("E_IGNORED_SAMPLING")

    cfg = request.get("cfg_scale", -1)
    if type(cfg) not in (int, float) or not math.isfinite(cfg):
        violations.add("E_REQUEST_CFG")
        cfg = -1
    cfg = 1.0 if cfg < 0 else cfg
    abc = sampling_projection(request, "abc_sampling", ABC, violations)
    semantic = sampling_projection(request, "semantic_sampling", SEMANTIC, violations)
    abc_effective, abc_actual = read_stage(log, "Score", abc, 1.0, violations)
    duration = requested["duration"]
    limit = int(float32(float32(duration) * 25)) if "E_DURATION" not in violations else 0
    semantic_after_duration = semantic.copy()
    if 0 < limit < semantic["max_tokens"]:
        semantic_after_duration["max_tokens"] = limit
        semantic_after_duration["min_tokens"] = min(limit, semantic["min_tokens"])
    semantic_effective, semantic_actual = read_stage(log, "Semantic", semantic_after_duration, cfg, violations)
    if limit > 0 and any(row["max_tokens"] > limit for row in semantic_effective):
        violations.add("E_DURATION_BUDGET")
    if not abc_actual["natural_eos"]:
        violations.add("E_ABC_EOS")
    if not semantic_actual["natural_eos"]:
        violations.add("E_SEMANTIC_EOS")
    if not re.search(r"^\[Prompt\] cot=full, songs=1, variations=1, 1 tracks$", log, re.MULTILINE):
        violations.add("E_ACTUAL_COT")
    nar = read_nar(log)
    if not nar["complete_32_step_chunks"]:
        violations.add("E_NAR_STEPS")
    if nar["semantic_frames"] != semantic_actual["tokens"]:
        violations.add("E_NAR_FRAMES")
    vae_frames = re.findall(r"^\[VAE\].* -> T_audio=(\d+) ", log, re.MULTILINE)
    return {
        "schema": SCHEMA, "engine_revision_required": ENGINE_REVISION,
        "requested": requested,
        "parsed_source_projection": {"abc_sampling": abc, "semantic_sampling": semantic, "cfg_scale": cfg},
        "effective_observed": {"abc": abc_effective, "semantic": semantic_effective,
                               "budget_clamps": re.findall(r"^\[AR\] (.*budget clamped.*)$", log, re.MULTILINE)},
        "actual": {"abc": abc_actual, "semantic": semantic_actual, "nar": nar,
                   "vae_audio_frames_observed": int(vae_frames[0]) if len(vae_frames) == 1 else None},
        "qualification": "PARTIAL" if not violations else "FAIL",
        "unobserved": ["parsed configuration telemetry", "per-chunk velocity evaluations", "all effective sampling fields"],
        "violations": sorted(violations),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    parser.add_argument("log", type=Path)
    parser.add_argument("audio", type=Path)
    args = parser.parse_args()
    request_bytes, log_bytes = args.request.read_bytes(), args.log.read_bytes()
    result = audit(json.loads(request_bytes), log_bytes.decode("utf-8", errors="replace"))
    result["request_sha256"] = hashlib.sha256(request_bytes).hexdigest()
    result["log_sha256"] = hashlib.sha256(log_bytes).hexdigest()
    audio = inspect_wave(args.audio)
    result["actual"]["audio"] = audio
    if result["actual"]["vae_audio_frames_observed"] != audio["audio_frames"]:
        result["violations"] = sorted(set(result["violations"]) | {"E_VAE_AUDIO_FRAMES"})
        result["qualification"] = "FAIL"
    print(json.dumps(result, indent=2, allow_nan=False))
    return int(bool(result["violations"]))


if __name__ == "__main__":
    raise SystemExit(main())
