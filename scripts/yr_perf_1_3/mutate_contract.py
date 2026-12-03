"""Inject contract mutations into isolated copies and call the evidence CLI."""

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path


def digest(data):
    return hashlib.sha256(data).hexdigest()


def encoded(data):
    return json.dumps(data, sort_keys=True, allow_nan=False).encode()


def run(request_path, log_path, audio_path, claims_path):
    paths = [path.resolve() for path in (request_path, log_path, audio_path, claims_path)]
    request_data, log_data, audio_data, claims_data = (path.read_bytes() for path in paths)
    request, claims = json.loads(request_data), json.loads(claims_data)
    original_hashes = [digest(data) for data in (request_data, log_data, audio_data, claims_data)]
    mutations = [
        ("M26", 1, log_data.replace(b"1872 tokens", b"1872 tokens (truncated)", 1), "E_SEMANTIC_EOS"),
        ("M27", 3, encoded({**claims, "audio_frames": claims["audio_frames"] * 2}), "E_AUDIO_FRAMES"),
        ("M36", 1, log_data.replace(b"budget=9000", b"budget=4500", 1), "E_EFFECTIVE_BUDGET"),
        ("M37", 0, encoded({**request, "abc": "precomputed"}), "E_PRECOMPUTED_ABC"),
        ("M38", 0, encoded({**request, "semantic_tokens": "1,2,3"}), "E_PRECOMPUTED_SEMANTIC"),
        ("M39", 3, encoded({**claims, "cfg_branches": 2}), "E_CFG_BRANCHES"),
        ("M41", 3, encoded({**claims, "duration_class": "natural_180s"}), "E_AUDIO_DURATION_CLASS"),
    ]
    command = [sys.executable, "-m", "scripts.yr_perf_1_3.verify_evidence"]
    control = subprocess.run(command + list(map(str, paths)), capture_output=True, text=True, check=False)
    results = []
    if claims["effective_semantic_max_tokens"] != 9000:
        raise ValueError("This mutation roster is pinned to the 9000-budget A1-en control")
    with tempfile.TemporaryDirectory() as directory:
        for mutation, index, payload, expected in mutations:
            mutated = Path(directory) / f"{mutation}{paths[index].suffix}"
            mutated.write_bytes(payload)
            args = paths.copy()
            args[index] = mutated
            result = subprocess.run(command + list(map(str, args)), capture_output=True, text=True, check=False)
            violations = json.loads(result.stdout).get("violations", []) if result.stdout else []
            preserved = all(digest(path.read_bytes()) == before for path, before in zip(paths, original_hashes))
            after = digest(mutated.read_bytes())
            before = original_hashes[index]
            results.append({
                "id": mutation, "before_sha256": before, "after_sha256": after,
                "expected_violation": expected, "actual_violations": violations,
                "auditor_exit_status": result.returncode, "original_preserved": preserved,
                "killed": control.returncode == 0 and before != after and preserved
                and result.returncode == 1 and expected in violations,
            })
    return {"pristine_exit_status": control.returncode, "mutations": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("request", "log", "audio", "claims"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    result = run(args.request, args.log, args.audio, args.claims)
    print(json.dumps(result, indent=2))
    return int(not all(row["killed"] for row in result["mutations"]))


if __name__ == "__main__":
    raise SystemExit(main())
