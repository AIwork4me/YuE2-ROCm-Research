"""Recompute scope and latency for the pinned cross-environment AOT control."""

import argparse
import hashlib
import json
import math
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

from scripts.yr_perf_1_3.probe_aot_module import PINNED_CODE_SHA256


def verify(rows):
    failures = set()
    seen = set()
    for row in rows:
        system = row.get("os")
        kernel_release = row.get("kernel_release", "").lower()
        observed = ("WSL2" if system == "Linux" and "wsl2" in kernel_release
                    else "Windows Native" if system == "Windows" else None)
        if observed is None or row.get("environment") != observed:
            failures.add("E_ENVIRONMENT")
        if "8060S" not in row.get("device", "") or row.get("verified_values") != 32:
            failures.add("E_DEVICE")
        if row.get("code_object_sha256") != PINNED_CODE_SHA256 or row.get("kernel") != "_Z12write_resultPj":
            failures.add("E_CODE_OBJECT")
        samples = row.get("samples_us", [])
        if (len(samples) != 100 or any(type(x) not in (int, float) or not math.isfinite(x) or x <= 0 for x in samples)
                or row.get("median_us") != statistics.median(samples)):
            failures.add("E_HOST_LATENCY")
        seen.add((observed, row.get("round")))
    if len(rows) != 6 or seen != {(env, repeat) for env in ("Windows Native", "WSL2") for repeat in (1, 2, 3)}:
        failures.add("E_PAIRED_ROSTER")
    return sorted(failures)


def mutate(path):
    original = path.read_bytes()
    before = hashlib.sha256(original).hexdigest()
    rows = json.loads(original)
    index = next(i for i, row in enumerate(rows) if row["environment"] == "WSL2")
    command = [sys.executable, "-m", "scripts.yr_perf_1_3.verify_aot_pair"]
    control = subprocess.run(command + [str(path)], capture_output=True, text=True, check=False)
    cases = [
        ("M31", "environment", "Native Linux", "E_ENVIRONMENT"),
        ("M32", "environment", "Windows Native", "E_ENVIRONMENT"),
        ("M33", "device", "AMD Radeon PRO W7900", "E_DEVICE"),
        ("M45", "kernel", "NVIDIA Hopper WGMMA", "E_CODE_OBJECT"),
    ]
    results = []
    with tempfile.TemporaryDirectory() as directory:
        for mutation, field, wrong_value, expected in cases:
            changed = rows.copy()
            changed[index] = {**changed[index], field: wrong_value}
            data = json.dumps(changed, sort_keys=True).encode()
            mutated = Path(directory) / f"{mutation}.json"
            mutated.write_bytes(data)
            output = subprocess.run(command + [str(mutated)], capture_output=True, text=True, check=False)
            actual = json.loads(output.stdout)["violations"] if output.stdout else []
            after = hashlib.sha256(data).hexdigest()
            preserved = path.read_bytes() == original
            results.append(dict(id=mutation, before_sha256=before, after_sha256=after,
                                expected_violation=expected, actual_violations=actual,
                                auditor_exit_status=output.returncode, original_preserved=preserved,
                                killed=(before != after and preserved and control.returncode == 0
                                        and output.returncode == 1 and expected in actual)))
    return {"pristine_exit_status": control.returncode, "mutations": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--mutations", action="store_true")
    args = parser.parse_args()
    if args.mutations:
        result = mutate(args.evidence)
        print(json.dumps(result, indent=2))
        return int(not all(row["killed"] for row in result["mutations"]))
    violations = verify(json.loads(args.evidence.read_bytes()))
    print(json.dumps({"violations": violations}, indent=2))
    return int(bool(violations))


if __name__ == "__main__":
    raise SystemExit(main())
