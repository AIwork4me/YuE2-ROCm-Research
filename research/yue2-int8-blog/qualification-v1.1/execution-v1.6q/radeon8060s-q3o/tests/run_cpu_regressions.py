#!/usr/bin/env python3
"""Run the CPU regression suite and write CPU_REGRESSION_TESTS.json (the PR evidence file).

Usage: python tests/run_cpu_regressions.py --out <CPU_REGRESSION_TESTS.json>
Pure CPU (no torch/GPU). Exit code 1 if any test fails or the suite is empty."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--tests-dir", default=str(Path(__file__).resolve().parent))
    a = ap.parse_args()
    tdir = Path(a.tests_dir).resolve()
    xml = tdir / ".junit.xml"
    t0 = time.perf_counter()
    r = subprocess.run([sys.executable, "-m", "pytest", str(tdir), "-q", "-p", "no:cacheprovider", f"--junitxml={xml}"],
                       capture_output=True, text=True)
    wall = round(time.perf_counter() - t0, 2)
    cases = []
    if xml.is_file():
        root = ET.parse(xml).getroot()
        for tc in root.iter("testcase"):
            status = "passed"
            for child in tc:
                if child.tag in ("failure", "error"):
                    status = child.tag
                elif child.tag == "skipped":
                    status = "skipped"
            cases.append({"file": Path(tc.get("classname", "").replace(".", "/")).name + ".py", "test": tc.get("name"),
                          "status": status, "seconds": round(float(tc.get("time", 0)), 3)})
        xml.unlink()
    passed = sum(1 for c in cases if c["status"] == "passed")
    failed = [c for c in cases if c["status"] in ("failure", "error")]
    test_files = sorted(p.name for p in tdir.glob("test_*.py"))
    script_shas = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((tdir.parent / "scripts").glob("*.py"))}
    rep = {"schema": "yue2-v16q-cpu-regression-tests/1", "recorded_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "python": platform.python_version(), "platform": platform.platform(), "gpu_required": False,
           "pytest_returncode": r.returncode, "wall_seconds": wall, "n_tests": len(cases), "n_passed": passed, "n_failed": len(failed),
           "all_passed": bool(cases) and not failed and r.returncode == 0, "test_files": test_files,
           "covers": {"test_q3o_receipt_validation.py": "unified validate_q3o_receipt: 384 valid accepted; 384 not_applicable, 383+missing, 383+duplicate, 383+wrong sha, 383+NaN, 383+truncated (output and input), 383+illegal sub-item, mixed engine fingerprints, disallowed engine, tampered result_sha256, score range/model identity, registry FLAC checks -> all refused",
                      "test_q3o_planner_v16q.py": "reserve 4.5/8/12 -> 36/12, 33/15, 30/18; receipt carries the same reserve; hybrid_disk wired with the same arithmetic and frozen-core dispatch; auto fallback; pool never exceeds the measured 50 GiB",
                      "test_analysis_no_q3o.py": "five-metric statistics and cross-device comparison report null + PENDING (never NaN/Infinity/[0,0]) without Q3O data; Q3O join refuses not_applicable/failed/truncated/out-of-range; cross-device set excludes different model/audio/seed"},
           "script_sha256": script_shas, "cases": cases, "pytest_tail": r.stdout[-600:]}
    Path(a.out).write_bytes(json.dumps(rep, indent=1).encode("utf-8"))
    print(json.dumps({k: rep[k] for k in ("n_tests", "n_passed", "n_failed", "all_passed", "wall_seconds")}))
    return 0 if rep["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
