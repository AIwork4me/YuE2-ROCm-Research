#!/usr/bin/env python3
"""RC7.1 M2 — Controlled end-to-end benchmark driver (fail-closed).

Closes the RC7 benchmark credibility defects D01-D10 (see
02_BENCHMARK_HARDENING_RCA.md):

  D01 truncation inferred from sem_n >= 1000        -> server EOS evidence
  D02 except: pass on parse/artifacts               -> missing evidence = FAIL
  D03 main always returns 0                         -> nonzero on any failure
  D04 output dir reuse / stale audio                -> unique run id + empty
                                                        dir gate + mtime check
  D05 inherits external optimization env            -> per-arm whitelist
  D06 HTTP 200 == success                           -> transport+business+audio
  D07 date(1) wall clock                            -> monotonic perf_counter
  D08 requested ODE steps only                      -> executed == requested
  D09 vague runtime identity                        -> commit+tree+series+env hash
  D10 cold/warm mixed receipts                      -> per-request receipts

Arms (env whitelist, one server boot per arm; A0 inherits NO optimization):
  A0  reference venv, no optimization env
  B1  +MIOPEN_FIND_MODE=2
  B2  +SGLANG_YUE2_JIT_GEMV=1
  B3  +both (RC7.1 candidate)

Exit code: 0 only if every requested (arm, seed) produced a PASS receipt.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
LYRICS = REPO / "examples/rc7_40s/lyrics_en.txt"
STYLE = REPO / "examples/rc7_40s/style.txt"

ARM_ENV = {
    "A0": {},
    "B1": {"MIOPEN_FIND_MODE": "2"},
    "B2": {"SGLANG_YUE2_JIT_GEMV": "1",
           "TORCH_EXTENSIONS_DIR": "/data/yue2/rc71/jit-cache/torch-ext",
           "CPATH": "/opt/rocm/include"},
    "B3": {"MIOPEN_FIND_MODE": "2",
           "SGLANG_YUE2_JIT_GEMV": "1",
           "TORCH_EXTENSIONS_DIR": "/data/yue2/rc71/jit-cache/torch-ext",
           "CPATH": "/opt/rocm/include"},
}
REF_VENV = "/data/yue2/environments/generation"
RC7_VENV = "/data/yue2/environments/generation-rc7"

# The ONLY variables passed to the lifecycle/server beyond the arm whitelist
# (D05: no inherited optimization env can reach the server).
ENV_WHITELIST_BASE = [
    "PATH", "HOME", "LANG", "LC_ALL", "TERM", "SHELL", "TMPDIR",
    "http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY",
    "no_proxy", "NO_PROXY",
    "HF_HOME", "XDG_CACHE_HOME", "TORCH_HOME",
    "AMD_GPU_FORCE_SINGLE_GPU", "HIP_VISIBLE_DEVICES",
    "ROCR_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL",
]


def build_arm_env(arm: str, port: int, venv: str) -> dict:
    env = {k: os.environ[k] for k in ENV_WHITELIST_BASE if k in os.environ}
    env.update(ARM_ENV[arm])
    env.update({
        "YUE2_WORKSPACE": "/data/yue2",
        "YUE2_VENV": venv,
        "YUE2_REPO": str(REPO),
        "RWS_PORT": str(port),
        "no_proxy": "127.0.0.1,localhost," + os.environ.get("no_proxy", ""),
        "NO_PROXY": "127.0.0.1,localhost," + os.environ.get("NO_PROXY", ""),
    })
    return env


def runtime_identity(arm: str, venv: str) -> dict:
    """D09: precise runtime identity bound into every receipt."""
    import hashlib
    sgl = Path("/data/yue2/upstream/sglang-rc7" if arm != "A0"
               else "/data/yue2/upstream/sglang-latest")

    def git_out(*argv):
        r = subprocess.run(["git", "-C", str(sgl), *argv], capture_output=True,
                           text=True, timeout=30)
        return r.stdout.strip() if r.returncode == 0 else None

    series = None
    man_path = REPO / "patches/rc7/manifest.json"
    if man_path.is_file():
        man = json.loads(man_path.read_text())
        series = hashlib.sha256(json.dumps(
            {e["file"]: e["sha256"] for e in man["patches"]},
            sort_keys=True).encode()).hexdigest()
    return {
        "upstream_commit": git_out("rev-parse", "HEAD"),
        "upstream_tree": git_out("rev-parse", "HEAD^{tree}"),
        "series_expected_tree": json.loads(man_path.read_text())["result_tree_hashes"][
            "after_0007_full_series"] if man_path.is_file() else None,
        "patch_series_sha256": series,
        "venv": venv,
        "env_whitelist": sorted(ARM_ENV[arm].keys()) or ["none"],
    }


def run_arm(arm: str, seed: int, out_root: Path, run_id: str, port: int = 31100,
            requests_per_boot: int = 1, semantic_budget: int = 1000,
            timeout_s: float = 3600.0) -> dict:
    out_dir = out_root / f"{arm}_s{seed}"
    # D04: refuse non-empty output directory (stale audio must not masquerade)
    if out_dir.exists() and any(out_dir.iterdir()):
        return {"arm": arm, "seed": seed, "status": "FAIL",
                "error": f"output dir not empty: {out_dir} (D04 no-clobber)"}
    out_dir.mkdir(parents=True)

    venv = REF_VENV if arm == "A0" else RC7_VENV
    ident = runtime_identity(arm, venv)
    ident_path = out_dir / "runtime_identity.json"
    ident_path.write_text(json.dumps(ident, indent=1))

    requests = []
    for i in range(requests_per_boot):
        rdir = out_dir / ("warmup" if i == 0 and requests_per_boot > 1 else "measured")
        rdir.mkdir(exist_ok=True)
        requests.append({
            "style": STYLE.read_text(),
            "lyrics": LYRICS.read_text(),
            "seed": seed,
            "output_path": str(rdir),
            "output_file_name": "song.wav",
            "artifacts_dir": str(rdir / "candidate_0"),
            "id": f"{run_id}_{arm}_s{seed}_r{i}",
            "cot": "full",
            "ode_steps": 32,
            "semantic_max_tokens": semantic_budget,
            "abc_max_tokens": 4096,
            "vae_core_frames": 1024,
            "vae_halo_frames": 16,
        })
    reqs_path = out_dir / "requests.json"
    reqs_path.write_text(json.dumps(requests, indent=1))

    env = build_arm_env(arm, port, venv)
    inner = [
        sys.executable, str(REPO / "scripts/rc71_request_exec.py"),
        "--port", str(port),
        "--requests", str(reqs_path),
        "--receipt-dir", str(out_dir / "receipts"),
        "--runtime-identity", str(ident_path),
        "--arm", arm,
        "--timeout-s", str(timeout_s),
        "--finalize-python", f"{venv}/bin/python",
        "--model-dir", "/data/yue2/models/YuE2-3B",
        "--vae-dir", "/data/yue2/models/YuE2-Vae-legacy",
    ]
    cmd = [
        "bash", str(REPO / "scripts/campaign_ops/run_with_server.sh"),
        "--log-dir", "/data/yue2/rc71/logs",
        "--port", str(port),
        "--", *inner,
    ]
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True,
                              timeout=timeout_s + 2400)
        exec_rc = proc.returncode
        stdout, stderr = proc.stdout, proc.stderr
    except subprocess.TimeoutExpired as e:
        exec_rc = -9
        stdout = (e.stdout or b"").decode() if isinstance(e.stdout, bytes) else (e.stdout or "")
        stderr = f"subprocess timeout after {timeout_s + 2400}s"
    wall = time.perf_counter() - t0

    result = {
        "arm": arm, "seed": seed, "run_id": run_id,
        "exec_rc": exec_rc,
        "lifecycle_wall_seconds": round(wall, 2),
        "stdout_tail": (stdout or "")[-800:],
        "stderr_tail": (stderr or "")[-600:],
    }
    # D02/D10: read per-request receipts; a missing receipt is a FAIL
    receipt_dir = out_dir / "receipts"
    receipts = []
    if receipt_dir.is_dir():
        for f in sorted(receipt_dir.glob("receipt_*.json")):
            try:
                receipts.append(json.loads(f.read_text()))
            except Exception as e:
                receipts.append({"status": "FAIL", "error": f"unparsable receipt {f}: {e!r}"})
    expected = requests_per_boot
    if len(receipts) != expected:
        result["status"] = "FAIL"
        result["error"] = f"expected {expected} receipts, found {len(receipts)} (D02)"
    else:
        measured = receipts[1:] if requests_per_boot > 1 else receipts
        result["per_request"] = receipts
        result["status"] = "PASS" if all(r.get("status") == "PASS" for r in receipts) else "FAIL"
        walls = [r.get("client_monotonic_seconds") for r in measured
                 if r.get("client_monotonic_seconds")]
        if walls:
            result["measured_request_seconds"] = walls
            result["warm_or_single_p50"] = sorted(walls)[len(walls) // 2]
        auds = [r.get("audio_seconds") for r in measured if r.get("audio_seconds")]
        if auds:
            result["audio_seconds"] = auds
    (out_dir / "arm_receipt.json").write_text(json.dumps(result, indent=1))
    return result


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="A0,B3")
    ap.add_argument("--seeds", default="831001")
    ap.add_argument("--out-root", default="/data/yue2/rc71/e2e_40s")
    ap.add_argument("--port", type=int, default=31100)
    ap.add_argument("--requests-per-boot", type=int, default=1,
                    help="2 = cold/warmup request + measured warm request")
    ap.add_argument("--semantic-budget", type=int, default=1000)
    ap.add_argument("--timeout-s", type=float, default=3600.0)
    ap.add_argument("--run-id", default=None)
    args = ap.parse_args()

    run_id = args.run_id or f"rc71_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
    out_root = Path(args.out_root) / run_id
    if out_root.exists():
        print(f"[FAIL] run root already exists (D04 unique-run rule): {out_root}")
        return 4
    out_root.mkdir(parents=True)
    (out_root / "run_meta.json").write_text(json.dumps({
        "run_id": run_id,
        "arms": args.arms, "seeds": args.seeds,
        "semantic_budget": args.semantic_budget,
        "requests_per_boot": args.requests_per_boot,
        "driver": sha256_of(__file__),
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }, indent=1))

    results = []
    failures = 0
    for arm in args.arms.split(","):
        for seed in [int(s) for s in args.seeds.split(",")]:
            print(f"[arm {arm} seed {seed}] boot + generating ...", flush=True)
            r = run_arm(arm, seed, out_root, run_id, args.port,
                        args.requests_per_boot, args.semantic_budget,
                        args.timeout_s)
            results.append(r)
            if r.get("status") != "PASS":
                failures += 1
            print(json.dumps({k: v for k, v in r.items()
                              if k not in ("per_request", "stdout_tail", "stderr_tail")},
                             indent=1), flush=True)
            time.sleep(10)
    out = out_root / "receipts.json"
    out.write_text(json.dumps(results, indent=1))
    print(f"[saved] {out}")
    # D03: nonzero exit on any failure
    print(f"[summary] arms={args.arms} failures={failures} run_id={run_id}")
    return 1 if failures else 0


def sha256_of(path: str) -> str:
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


if __name__ == "__main__":
    sys.exit(main())
