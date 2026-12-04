#!/usr/bin/env python3
"""RC7.4.1 C04-a — AR fast-path A/B: reference looped vs FastSampler enabled.

Arm FS (fast sampler): B3 runtime + FLASH_FLOAT_JIT_ROOT=/data/yue2/upstream/
flash-float-jit + SGLANG_YUE2_FAST_SAMPLER=1 (serve script override via env
precedence note: serve_yue2_gfx1100.sh hard-sets FAST_SAMPLER=0 — so this arm
uses a patched serve script copy that honors SGLANG_YUE2_FAST_SAMPLER if the
env is already set; the tree itself is untouched).

Control: the admission B3 en_long measurement (same lyrics/seed/runtime,
reference looped path) — AR semantic stage 114.4 s / 4121 tok.

Measurement: ONE fixed en_long request (identical payload/seed), per-stage
timings from result.json, plus audio identity (expected: DIFFERENT audio —
the fast sampler's math ordering differs; this is a research arm, the
trajectory divergence is recorded honestly and feeds F06).
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
WS = Path("/data/yue2")
OUT = Path("/data/yue2/overnight/rc806-rc73c1-rc74/rc74_c04a_ab")
PORT = 31006

STYLE = "cinematic rock,female vocals,drums"
LYRICS = (
    "Morning breaks across the bay\nShips depart and shadows stay\n"
    "Every wave recites a name\nLetters burned inside the flame\n"
    "And the sirens sing a low refrain\nWe are lanterns in the storm\n"
    "Burning bright before the dawn\nHold the line and hold it long\n"
    "We are lanterns, we belong\nSecond chances cost the most\n"
    "Ghosts arrive without a host\nCount the hours on the shore\n"
    "Every tide brings back the war\nSilence is a loaded gun\n"
    "Aimed at everything we've done\n"
)

# patched serve script: honors pre-set SGLANG_YUE2_FAST_SAMPLER/STEP_GRAPH
SERVE = OUT / "serve_yue2_gfx1100_fs.sh"


def make_serve():
    src = (REPO / "scripts/serve_yue2_gfx1100.sh").read_text()
    # honor caller-set values for the two fast-path flags (default unchanged)
    src = src.replace(
        "export SGLANG_YUE2_FAST_SAMPLER=0",
        'export SGLANG_YUE2_FAST_SAMPLER="${SGLANG_YUE2_FAST_SAMPLER:-0}"')
    src = src.replace(
        "export SGLANG_YUE2_STEP_GRAPH=0",
        'export SGLANG_YUE2_STEP_GRAPH="${SGLANG_YUE2_STEP_GRAPH:-0}"')
    SERVE.write_text(src)
    SERVE.chmod(0o755)
    return SERVE


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    make_serve()
    venv = WS / "environments/generation-rc7"
    src = WS / "upstream/sglang-rc7"
    ident = {
        "upstream_commit": subprocess.check_output(
            ["git", "-C", str(src), "rev-parse", "HEAD"], text=True).strip(),
        "upstream_tree": subprocess.check_output(
            ["git", "-C", str(src), "rev-parse", "HEAD^{tree}"], text=True).strip(),
        "venv": str(venv),
        "arm": "B3+FastSampler(fast_topk_v3 gfx1100)",
        "env": {"FLASH_FLOAT_JIT_ROOT": "/data/yue2/upstream/flash-float-jit",
                "SGLANG_YUE2_FAST_SAMPLER": "1", "SGLANG_YUE2_STEP_GRAPH": "0",
                "MIOPEN_FIND_MODE": "2", "SGLANG_YUE2_JIT_GEMV": "1"},
        "serve_script": str(SERVE) + " (patched copy honoring env flags)",
    }
    (OUT / "runtime_identity.json").write_text(json.dumps(ident, indent=1))
    payload = {
        "style": STYLE, "lyrics": LYRICS, "seed": 831001,
        "output_path": str(OUT / "request"), "output_file_name": "song.wav",
        "artifacts_dir": str(OUT / "request" / "candidate_0"),
        "id": "rc74_c04a_fs_en_long", "cot": "full", "ode_steps": 32,
        "semantic_max_tokens": 9000, "abc_max_tokens": 4096,
        "vae_core_frames": 1024, "vae_halo_frames": 16,
    }
    reqs = OUT / "requests.json"
    reqs.write_text(json.dumps([payload], indent=1))
    env = {
        "YUE2_WORKSPACE": str(WS), "YUE2_VENV": str(venv),
        "YUE2_SGLANG_SRC": str(src), "YUE2_REPO": str(REPO),
        "RWS_PORT": str(PORT), "RWS_HOST": "127.0.0.1",
        "HOST": "127.0.0.1", "PORT": str(PORT),
        "YUE2_SERVE_SCRIPT": str(SERVE),
        "MODEL_PATH": str(WS / "models/YuE2-3B"),
        "VAE_PATH": str(WS / "models/YuE2-Vae-legacy"),
        "FLASH_FLOAT_JIT_ROOT": "/data/yue2/upstream/flash-float-jit",
        "SGLANG_YUE2_FAST_SAMPLER": "1", "SGLANG_YUE2_STEP_GRAPH": "0",
        "MIOPEN_FIND_MODE": "2", "SGLANG_YUE2_JIT_GEMV": "1",
        "TORCH_EXTENSIONS_DIR": str(WS / "rc71/jit-cache/torch-ext"),
        "CPATH": "/opt/rocm/include",
    }
    inner = [sys.executable, str(REPO / "scripts/rc71_request_exec.py"),
             "--port", str(PORT), "--requests", str(reqs),
             "--receipt-dir", str(OUT / "receipts"),
             "--runtime-identity", str(OUT / "runtime_identity.json"),
             "--arm", "B3-FS", "--timeout-s", "1800",
             "--finalize-python", f"{venv}/bin/python",
             "--model-dir", str(WS / "models/YuE2-3B"),
             "--vae-dir", str(WS / "models/YuE2-Vae-legacy")]
    cmd = ["bash", str(REPO / "scripts/campaign_ops/run_with_server.sh"),
           "--log-dir", str(OUT / "lifecycle"), "--port", str(PORT),
           "--", *inner]
    print("[c04a] launching FastSampler arm", flush=True)
    t0 = time.time()
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    (OUT / "lifecycle_stdout.txt").write_text(
        f"rc={proc.returncode}\n{proc.stdout[-15000:]}\n{proc.stderr[-6000:]}")
    print(f"[c04a] rc={proc.returncode} wall={time.time()-t0:.0f}s")
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
