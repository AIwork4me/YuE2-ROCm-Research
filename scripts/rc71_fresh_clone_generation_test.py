#!/usr/bin/env python3
"""RC7.1 M1.4 — Fresh-clone REAL generation test (one song on W7900).

Boots the server from the FRESH workspace (fresh venv, fresh patched tree,
fresh model copies, fresh JIT cache) under the GPU lifecycle, generates one
40 s fixed-budget song with the performance profile env, and validates it
with the fail-closed executor. PASS requires: HTTP+business+audio+bundle
evidence complete AND the fresh runtime identity bound in the receipt.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
from rc71_perf_benchmark import build_arm_env, runtime_identity  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fresh-ws", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--port", type=int, default=31300)
    a = ap.parse_args()

    ws = a.fresh_ws.resolve()
    venv = ws / "environments/generation-rc7"
    out_dir = a.out.resolve()
    if out_dir.exists() and any(out_dir.iterdir()):
        print(f"FAIL: out dir not empty {out_dir}")
        return 4
    out_dir.mkdir(parents=True)
    lyrics = (REPO / "examples/rc7_40s/lyrics_en.txt").read_text()
    style = (REPO / "examples/rc7_40s/style.txt").read_text()

    # runtime identity from the FRESH tree
    import hashlib
    ident = {
        "upstream_commit": subprocess.run(
            ["git", "-C", str(ws / "upstream/sglang-rc7"), "rev-parse", "HEAD"],
            capture_output=True, text=True).stdout.strip(),
        "upstream_tree": "series-gated (fresh clone)",
        "series_expected_tree": json.loads(
            (REPO / "patches/rc7/manifest.json").read_text()
        )["result_tree_hashes"]["after_0007_full_series"],
        "patch_series_sha256": hashlib.sha256(json.dumps(
            {e["file"]: e["sha256"] for e in json.loads(
                (REPO / "patches/rc7/manifest.json").read_text())["patches"]},
            sort_keys=True).encode()).hexdigest(),
        "venv": str(venv),
        "env_whitelist": ["MIOPEN_FIND_MODE", "SGLANG_YUE2_JIT_GEMV"],
        "fresh_workspace": str(ws),
    }
    ident_path = out_dir / "runtime_identity.json"
    ident_path.write_text(json.dumps(ident, indent=1))

    reqs = [{
        "style": style, "lyrics": lyrics, "seed": 831001,
        "output_path": str(out_dir / "song"),
        "output_file_name": "song.wav",
        "artifacts_dir": str(out_dir / "song" / "candidate_0"),
        "id": "rc71_fresh_clone_song", "cot": "full", "ode_steps": 32,
        "semantic_max_tokens": 1000, "abc_max_tokens": 4096,
        "vae_core_frames": 1024, "vae_halo_frames": 16,
    }]
    reqs_path = out_dir / "requests.json"
    reqs_path.write_text(json.dumps(reqs, indent=1))

    env = build_arm_env("B3", a.port, str(venv))
    env["YUE2_WORKSPACE"] = str(ws)  # fresh workspace: fresh models!
    env["YUE2_SERVE_SCRIPT"] = str(REPO / "scripts/serve_yue2_gfx1100.sh")
    env["YUE2_VENV"] = str(venv)
    inner = [
        sys.executable, str(REPO / "scripts/rc71_request_exec.py"),
        "--port", str(a.port), "--requests", str(reqs_path),
        "--receipt-dir", str(out_dir / "receipts"),
        "--runtime-identity", str(ident_path), "--arm", "FRESH",
        "--timeout-s", "1800",
        "--finalize-python", str(venv / "bin/python"),
        "--model-dir", str(ws / "models/YuE2-3B"),
        "--vae-dir", str(ws / "models/YuE2-Vae-legacy"),
    ]
    cmd = ["bash", str(REPO / "scripts/campaign_ops/run_with_server.sh"),
           "--log-dir", str(ws / "logs"), "--port", str(a.port), "--", *inner]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, env=env, timeout=3000)
    wall = time.perf_counter() - t0
    receipt_files = sorted((out_dir / "receipts").glob("receipt_*.json"))
    ok = proc.returncode == 0 and len(receipt_files) == 1
    result = {"fresh_ws": str(ws), "lifecycle_rc": proc.returncode,
              "wall_s": round(wall, 1), "verdict": "PASS" if ok else "FAIL"}
    if receipt_files:
        r = json.loads(receipt_files[0].read_text())
        result["request"] = {k: r.get(k) for k in
                             ("status", "client_monotonic_seconds",
                              "audio_seconds", "audio_sha256",
                              "semantic_termination_reason",
                              "ode_steps_executed", "rtf")}
        ok = ok and r.get("status") == "PASS"
        result["verdict"] = "PASS" if ok else "FAIL"
    (out_dir / "fresh_clone_generation.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
