"""Run a frozen YR-PERF-1.0 request with a YR-PERF-1.1 measurement binary."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "yr_perf_1_0"))
from audit_observations import validate_observations
from cold_baseline import baseline_request, digest


def save(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("engine", "model", "vae", "request", "sdk", "output-root"):
        parser.add_argument("--" + field, type=Path, required=True)
    parser.add_argument("--slot", choices=("A0-en", "A0-zh", "A1-en", "A1-zh"), required=True)
    parser.add_argument("--profile", choices=("off", "host", "host-device", "host-operators"), required=True)
    parser.add_argument("--patch-manifest", type=Path, required=True)
    parser.add_argument("--previous-attempt")
    args = parser.parse_args()

    attempt_id = uuid.uuid4().hex
    directory = args.output_root.resolve() / attempt_id
    directory.mkdir(parents=True)
    engine, model, vae, request, sdk = (
        path.resolve() for path in (args.engine, args.model, args.vae, args.request, args.sdk)
    )
    command = [str(engine), "--device", "ROCm0", "--model", str(model), "--vae", str(vae),
               "--request", str(request), "--out", str(directory / "song.wav"),
               "--score", str(directory / "score.abc"), "--tokens", str(directory / "tokens.csv")]
    data = {
        "mission_id": "YR-PERF-1.1", "experiment_id": "W11-01", "run_id": attempt_id,
        "attempt_id": attempt_id, "roster_slot_id": args.slot, "profile": args.profile,
        "source_sha": "81f3200e8b138b9a20077422d40bcfaaf204b353",
        "ggml_sha": "39927eae359a6a57118c179e63287d699627fb20",
        "previous_attempt": args.previous_attempt, "status": "STARTED",
    }
    save(directory / "started.json", data)
    env = os.environ.copy()
    env["PATH"] = str(sdk / "bin") + os.pathsep + env["PATH"]
    controlled = ("HSA_OVERRIDE_GFX_VERSION", "GGML_CUDA_DISABLE_GRAPHS", "GGML_CUDA_DISABLE_FUSION",
                  "GGML_CUDA_CUBLAS_COMPUTE_TYPE", "YUE2_HIP_PROFILE_GRAPH", "YUE2_PROFILE_HOST", "YUE2_HIP_SAMPLE_OPERATORS",
                  "YUE2_HIP_EXPERIMENT_BF16_HEAD", "YUE2_VAE_TRANSPOSE_F32", "YUE2_VAE_FIRST_CONV_TRACE")
    try:
        if any(env.get(name) for name in controlled):
            raise ValueError("Inherited override affects the frozen workload or measurement mode")
        if args.profile != "off":
            env["YUE2_PROFILE_HOST"] = "1"
        if args.profile in ("host-device", "host-operators"):
            env["YUE2_HIP_PROFILE_GRAPH"] = "1"
        if args.profile == "host-operators":
            env["YUE2_HIP_SAMPLE_OPERATORS"] = "1"
        data["effective_overrides"] = {name: env[name] for name in controlled if env.get(name)}
        baseline_request(request, args.slot, False)
        runtime_paths = [
            engine.parent / name for name in ("ggml.dll", "ggml-base.dll", "ggml-cpu.dll", "ggml-hip.dll")
        ] + [
            sdk / "bin" / name for name in ("hipblas.dll", "rocblas.dll", "libhipblaslt.dll")
        ] + [Path(os.environ["SystemRoot"]) / "System32/amdhip64_7.dll"]
        runtime = {path.name: digest(path) for path in runtime_paths}
        save(directory / "runtime-files.json", runtime)
        data.update(
            binary_sha256=digest(engine), model_hash=digest(model), vae_hash=digest(vae), input_hash=digest(request),
            patch_manifest_hash=digest(args.patch_manifest),
            runtime_manifest_hash=digest(directory / "runtime-files.json"),
        )
        model_manifest_path = Path(__file__).resolve().parents[2] / (
            "reports/windows_gfx1151_yr_perf_1_0/WP01_MODEL_MANIFEST.json"
        )
        with model_manifest_path.open(encoding="utf-8") as stream:
            expected = {item["name"]: item["sha256"] for item in json.load(stream)["files"]}
        expected_model = "YuE2-3B-BF16.gguf" if args.slot.startswith("A0") else "YuE2-3B-Q8_0.gguf"
        if data["model_hash"] != expected[expected_model] or data["vae_hash"] != expected["YuE2-Vae-F32.gguf"]:
            raise ValueError("Model bytes differ from the frozen slot")
        with (directory / "engine.log").open("xb") as log:
            start = time.perf_counter()
            completed = subprocess.run(command, cwd=engine.parent, env=env, stdout=log,
                                       stderr=subprocess.STDOUT, timeout=1200, check=False)
            seconds = time.perf_counter() - start
        data.update(return_code=completed.returncode, client_generation_seconds=seconds)
        if completed.returncode:
            raise ValueError(f"Engine exit {completed.returncode}")
        log = (directory / "engine.log").read_text(encoding="utf-8", errors="replace")
        audit = validate_observations(log, directory / "song.wav")
        data["audit"] = audit
        if "[NAR] Check FAILED" in log:
            audit["violations"].append("NAR_NONFINITE_RETRY")
        if audit["violations"]:
            raise ValueError("Full-workload audit failed")
        data.update(
            status="PASS", device_identity="AMD Radeon 8060S (gfx1151)",
            output_hash=audit["audio_sha256"], token_hash=digest(directory / "tokens.csv"),
            actual_workload={
                "abc_tokens": audit["abc_tokens"], "semantic_tokens": audit["semantic_tokens"],
                "steps": audit["actual_steps_per_chunk"],
                "velocity_evaluations_per_chunk": [2 * step for step in audit["actual_steps_per_chunk"]],
            },
            actual_metrics={"audio_seconds": audit["audio_seconds"], "rtf": seconds / audit["audio_seconds"]},
            evidence_refs={path.name: digest(path) for path in directory.iterdir() if path.is_file()},
        )
    except (OSError, ValueError, subprocess.TimeoutExpired) as error:
        data.update(status="FAIL", error=str(error))
    finally:
        save(directory / "receipt.json", data)
    print(directory / "receipt.json")
    return int(data["status"] != "PASS")


if __name__ == "__main__":
    raise SystemExit(main())
