"""Run one fresh AR diagnostic arm with the frozen end-to-end request."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time


def run(engine, models, request, output):
    if "HSA_OVERRIDE_GFX_VERSION" in os.environ:
        raise ValueError("Architecture override is present")
    args = [str(engine.resolve()), "--device", "ROCm0", "--model", str(models / "YuE2-3B-Q8_0.gguf"),
            "--vae", str(models / "YuE2-Vae-F32.gguf"), "--request", str(request),
            "--out", str(output / "song.wav"), "--score", str(output / "score.abc"),
            "--tokens", str(output / "tokens.csv")]
    with (output / "engine.log").open("xb") as log:
        start = time.perf_counter()
        result = subprocess.run(args, stdout=log, stderr=subprocess.STDOUT, cwd=engine.parent,
                                timeout=600, check=False)
        elapsed = time.perf_counter() - start
    output_hashes = {name: hashlib.sha256((output / name).read_bytes()).hexdigest()
                     for name in ("song.wav", "score.abc", "tokens.csv", "ar.csv", "engine.log")
                     if (output / name).is_file()}
    return {"return_code": result.returncode, "process_seconds": elapsed, "hashes": output_hashes,
            "trace": "YR14_AR_TRACE" in os.environ, "teacher_forced": "YR14_AR_TEACHER" in os.environ}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for path in ("engine", "models", "request", "output"):
        parser.add_argument(path, type=Path)
    opts = parser.parse_args()
    data = run(opts.engine, opts.models.resolve(), opts.request.resolve(), opts.output.resolve())
    print(json.dumps(data))
    raise SystemExit(data["return_code"] != 0)
