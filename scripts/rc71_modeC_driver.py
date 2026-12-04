#!/usr/bin/env python3
"""RC7.1 M3.2 — Natural complete-song (Mode C) benchmark driver.

Runs the FROZEN 20-prompt test set (examples/rc71_modeC/testset_20prompts.json,
sha256-gated) x 2 seed families = 40 requests per arm, through the hardened
fail-closed executor (rc71_request_exec.py) under one server boot per arm.

Contract measured per request (from server evidence, never token counts):
  abc/semantic termination_reason, semantic_eos, audio seconds, lyric
  integrity (deferred to PER in the full campaign), client monotonic wall.

Acceptance (mode-level, evaluated in the report):
  natural EOS + no truncation + audio in [38, 42] s.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
TESTSET = REPO / "examples/rc71_modeC/testset_20prompts.json"

sys.path.insert(0, str(REPO / "scripts"))
from rc71_perf_benchmark import (  # noqa: E402
    ARM_ENV, RC7_VENV, REF_VENV, build_arm_env, runtime_identity,
)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="A0,B3")
    ap.add_argument("--out-root", default="/data/yue2/rc71/modeC")
    ap.add_argument("--port", type=int, default=31110)
    ap.add_argument("--timeout-s", type=float, default=1800.0)
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--testset", default=str(TESTSET))
    args = ap.parse_args()

    ts_path = Path(args.testset)
    ts = json.loads(ts_path.read_text())
    sha = hashlib.sha256(ts_path.read_bytes()).hexdigest()
    sha_file = ts_path.with_suffix(".sha256")
    if sha_file.is_file() and sha_file.read_text().strip() != sha:
        print(f"[FAIL] testset sha mismatch: {sha} != frozen {sha_file.read_text()}")
        return 4
    if not ts.get("frozen_before_execution"):
        return 4
    budget = ts["generation_request_overrides"]["semantic_max_tokens"]

    run_id = args.run_id or f"rc71_modeC_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
    out_root = Path(args.out_root) / run_id
    if out_root.exists():
        print(f"[FAIL] run root exists (unique-run rule): {out_root}")
        return 4
    out_root.mkdir(parents=True)

    failures = 0
    summary = {"run_id": run_id, "testset_sha256": sha, "arms": {}, "schema": "rc71/modeC/1"}
    for arm in args.arms.split(","):
        arm_dir = out_root / arm
        arm_dir.mkdir()
        venv = REF_VENV if arm == "A0" else RC7_VENV
        ident = runtime_identity(arm, venv)
        ident_path = arm_dir / "runtime_identity.json"
        ident_path.write_text(json.dumps(ident, indent=1))

        requests = []
        for pi, prompt in enumerate(ts["prompts"]):
            for si, base_seed in enumerate(ts["seeds"]):
                seed = base_seed + pi
                rdir = arm_dir / f"{prompt['id']}_s{seed}"
                requests.append({
                    "style": prompt["style"],
                    "lyrics": prompt["lyrics"],
                    "seed": seed,
                    "output_path": str(rdir),
                    "output_file_name": "song.wav",
                    "artifacts_dir": str(rdir / "candidate_0"),
                    "id": f"{run_id}_{arm}_{prompt['id']}_s{seed}",
                    "cot": "full",
                    "ode_steps": 32,
                    "semantic_max_tokens": budget,
                    "abc_max_tokens": 4096,
                    "vae_core_frames": 1024,
                    "vae_halo_frames": 16,
                })
        reqs_path = arm_dir / "requests.json"
        reqs_path.write_text(json.dumps(requests, indent=1))

        env = build_arm_env(arm, args.port, venv)
        inner = [
            sys.executable, str(REPO / "scripts/rc71_request_exec.py"),
            "--port", str(args.port),
            "--requests", str(reqs_path),
            "--receipt-dir", str(arm_dir / "receipts"),
            "--runtime-identity", str(ident_path),
            "--arm", arm,
            "--timeout-s", str(args.timeout_s),
            "--finalize-python", f"{venv}/bin/python",
            "--model-dir", "/data/yue2/models/YuE2-3B",
            "--vae-dir", "/data/yue2/models/YuE2-Vae-legacy",
        ]
        cmd = ["bash", str(REPO / "scripts/campaign_ops/run_with_server.sh"),
               "--log-dir", "/data/yue2/rc71/logs",
               "--port", str(args.port), "--", *inner]
        t0 = time.perf_counter()
        try:
            proc = subprocess.run(cmd, env=env, capture_output=True, text=True,
                                  timeout=args.timeout_s * len(requests) + 7200)
            exec_rc = proc.returncode
            stdout, stderr = proc.stdout, proc.stderr
        except subprocess.TimeoutExpired as e:
            exec_rc = -9
            stdout = ""
            stderr = f"subprocess timeout"
        wall = time.perf_counter() - t0

        receipts = []
        rdir = arm_dir / "receipts"
        for f in sorted(rdir.glob("receipt_*.json")) if rdir.is_dir() else []:
            try:
                receipts.append(json.loads(f.read_text()))
            except Exception as e:
                receipts.append({"status": "FAIL", "error": f"unparsable {f}: {e!r}"})

        contract = [r for r in receipts if (
            r.get("status") == "PASS"
            and r.get("semantic_termination_reason") == "eos"
            and not r.get("semantic_truncated")
            and not r.get("abc_truncated")
            and r.get("audio_seconds") is not None
            and 38.0 <= r["audio_seconds"] <= 42.0)]
        walls_all = sorted(r["client_monotonic_seconds"] for r in receipts
                           if r.get("client_monotonic_seconds"))
        walls_c = sorted(r["client_monotonic_seconds"] for r in contract)

        def pct(v, p):
            if not v:
                return None
            i = min(len(v) - 1, max(0, int(round(p / 100 * (len(v) - 1)))))
            return v[i]

        arm_summary = {
            "exec_rc": exec_rc,
            "boot_plus_requests_wall_s": round(wall, 1),
            "requests_expected": len(requests),
            "receipts": len(receipts),
            "pass_receipts": sum(1 for r in receipts if r.get("status") == "PASS"),
            "natural_eos_receipts": sum(
                1 for r in receipts
                if r.get("semantic_termination_reason") == "eos"),
            "duration_in_range": sum(
                1 for r in receipts if r.get("audio_seconds")
                and 38.0 <= r["audio_seconds"] <= 42.0),
            "contract_complete": len(contract),
            "p50_all_s": pct(walls_all, 50), "p95_all_s": pct(walls_all, 95),
            "p50_contract_s": pct(walls_c, 50), "p95_contract_s": pct(walls_c, 95),
            "cold_first_s": receipts[0].get("client_monotonic_seconds") if receipts else None,
            "audio_seconds_list": [r.get("audio_seconds") for r in receipts],
            "stdout_tail": (stdout or "")[-500:],
            "stderr_tail": (stderr or "")[-400:],
        }
        summary["arms"][arm] = arm_summary
        if exec_rc != 0 or len(receipts) != len(requests):
            failures += 1
        print(json.dumps(arm_summary, indent=1), flush=True)

    out = out_root / "modeC_summary.json"
    out.write_text(json.dumps(summary, indent=1))
    print(f"[saved] {out}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
