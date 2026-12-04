#!/usr/bin/env python3
"""RC7.4.1 C04-b — AR A/B: pristine B3 tree vs GPU-ring-history patch.

Arm C04b: venv generation-rc74b -> sglang-rc74b (pristine frozen tree +
sampling.py window_penalty GPU-ring patch, VERIFIED bit-identical on
synthetic inputs).

Control: the F02 B0 arm (same request, same seed, same B3 runtime, GEMV=1):
audio sha256 07978d24..., 1539 tokens. The patch is numerics-preserving, so
the C04b run MUST reproduce the identical trajectory (audio sha256 match =
fixed-trajectory replay gate) while we measure AR time.

PASS gates: identical audio sha256; identical token count; then the
performance delta is REAL and attributable to the H2D removal alone.
FAIL gate: any trajectory difference -> the patch is not
numerics-preserving in the real loop -> discard (fail-closed).
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
WS = Path("/data/yue2")
OUT = Path("/data/yue2/overnight/rc806-rc73c1-rc74/rc74_c04b_ab")
PORT = 31007

LYRICS = "\n".join([
    "City lights are turning gold", "Every story left untold",
    "We run beneath the evening sky", "Learning how to say goodbye",
    "Paper cranes on window sills", "Coffee gone and candles cold",
    "Radio plays static songs", "Rain rehearses on the roof",
])

CONTROL = {"arm": "F02_B0_gemv1", "audio_sha256": "07978d24143eec1481186d7671513e289ba5c906a021e5b67d7e066c066ab241",
           "semantic_tokens": 1539, "server_inference_time_s": 54.1580432819901, "ar_seconds": 43.736351319006644, "abc_seconds": 13.19820870901458,
           "audio_seconds": 61.559}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    venv = WS / "environments/generation-rc74b"
    src = WS / "upstream/sglang-rc74b"
    ident = {
        "arm": "C04b_gpu_ring_history",
        "upstream_base_commit": subprocess.check_output(
            ["git", "-C", str(src), "rev-parse", "HEAD"], text=True).strip(),
        "upstream_base_tree": "a6bfc2498cbda0e83c0a79ff9da703406f1249d4 (frozen B3)",
        "working_tree_diff": subprocess.run(
            ["git", "-C", str(src), "diff", "--stat"], capture_output=True,
            text=True).stdout.strip(),
        "venv": str(venv),
        "env": {"MIOPEN_FIND_MODE": "2", "SGLANG_YUE2_JIT_GEMV": "1"},
        "numerics_gate": "bit-identical window_penalty verified on synthetic "
                         "GPU inputs before this run",
    }
    (OUT / "runtime_identity.json").write_text(json.dumps(ident, indent=1))
    payload = {
        "style": "pop,steady beat,male vocals", "lyrics": LYRICS,
        "seed": 831001, "output_path": str(OUT), "output_file_name": "song.wav",
        "artifacts_dir": str(OUT / "candidate_0"), "id": "rc74_c04b_ab",
        "cot": "full", "ode_steps": 32, "semantic_max_tokens": 3000,
        "abc_max_tokens": 4096, "vae_core_frames": 1024,
        "vae_halo_frames": 16,
    }
    reqs = OUT / "requests.json"
    reqs.write_text(json.dumps([payload], indent=1))
    env = {
        "YUE2_WORKSPACE": str(WS), "YUE2_VENV": str(venv),
        "YUE2_SGLANG_SRC": str(src), "YUE2_REPO": str(REPO),
        "RWS_PORT": str(PORT), "RWS_HOST": "127.0.0.1",
        "HOST": "127.0.0.1", "PORT": str(PORT),
        "YUE2_SERVE_SCRIPT": str(REPO / "scripts/serve_yue2_gfx1100.sh"),
        "MODEL_PATH": str(WS / "models/YuE2-3B"),
        "VAE_PATH": str(WS / "models/YuE2-Vae-legacy"),
        "MIOPEN_FIND_MODE": "2", "SGLANG_YUE2_JIT_GEMV": "1",
        "TORCH_EXTENSIONS_DIR": str(WS / "rc71/jit-cache/torch-ext"),
        "CPATH": "/opt/rocm/include",
    }
    inner = [sys.executable, str(REPO / "scripts/rc71_request_exec.py"),
             "--port", str(PORT), "--requests", str(reqs),
             "--receipt-dir", str(OUT / "receipts"),
             "--runtime-identity", str(OUT / "runtime_identity.json"),
             "--arm", "C04b", "--timeout-s", "1800",
             "--finalize-python", f"{venv}/bin/python",
             "--model-dir", str(WS / "models/YuE2-3B"),
             "--vae-dir", str(WS / "models/YuE2-Vae-legacy")]
    cmd = ["bash", str(REPO / "scripts/campaign_ops/run_with_server.sh"),
           "--log-dir", str(OUT / "lifecycle"), "--port", str(PORT),
           "--", *inner]
    print("[c04b] launching GPU-ring-history arm", flush=True)
    t0 = time.time()
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    (OUT / "lifecycle_stdout.txt").write_text(
        f"rc={proc.returncode}\n{proc.stdout[-15000:]}\n{proc.stderr[-6000:]}")
    print(f"[c04b] rc={proc.returncode} wall={time.time()-t0:.0f}s")
    rec_path = OUT / "receipts" / "receipt_0.json"
    rec = json.loads(rec_path.read_text()) if rec_path.is_file() else {}
    b = rec.get("validation", {}).get("bundle", {}) if rec else {}
    result = {
        "control": CONTROL,
        "c04b": {"status": rec.get("status"),
                 "audio_sha256": rec.get("audio_sha256"),
                 "audio_seconds": rec.get("audio_seconds"),
                 "semantic_tokens": b.get("semantic_tokens"),
                 "semantic_eos": b.get("semantic_eos"),
                 "server_inference_time_s": rec.get("server_inference_time_s"),
                 "ar_seconds": b.get("semantic_seconds"),
                 "abc_seconds": b.get("abc_seconds")},
        "fixed_trajectory_replay_ok": (
            rec.get("audio_sha256") == CONTROL["audio_sha256"]
            and b.get("semantic_tokens") == CONTROL["semantic_tokens"]),
    }
    if result["fixed_trajectory_replay_ok"]:
        result["verdict"] = {
            "ar_time_s": result["c04b"].get("ar_seconds"),
            "note": "trajectory gate PASSED; compare AR seconds vs control "
                    "from the same request",
        }
    else:
        result["verdict"] = ("FAIL_CLOSED_TRAJECTORY_DIVERGED (patch not "
                             "numerics-preserving in the live loop)")
    (OUT / "C04B_AB_RESULT.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1)[:1200])
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
