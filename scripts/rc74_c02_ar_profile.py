#!/usr/bin/env python3
"""RC7.4.1 C02 — AR critical-path profiling on W7900D (B3 profile).

Boots the frozen B3 runtime with SGLANG_YUE2_PROFILE=<trace.json> (the
sglang-rc7 AR-stage built-in torch profiler hook: CPU+CUDA chrome trace of
the whole AR stage — ABC planning + semantic decode), then submits ONE fixed
request (same synthetic lyrics/seed as the admission en_long combo so the
unprofiled admission run is the overhead-free control).

Profiler overhead = profiled AR seconds - unprofiled AR seconds (same
lyrics/seed/runtime).
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
WS = Path("/data/yue2")
OUT = Path("/data/yue2/overnight/rc806-rc73c1-rc74/rc74_c02")
TRACE = OUT / "ar_trace.json"
PORT = 31002

ARM = {
    "venv": WS / "environments/generation-rc7",
    "src": WS / "upstream/sglang-rc7",
    "serve": REPO / "scripts/serve_yue2_gfx1100.sh",
    "env": {
        "MIOPEN_FIND_MODE": "2", "SGLANG_YUE2_JIT_GEMV": "1",
        "TORCH_EXTENSIONS_DIR": str(WS / "rc71/jit-cache/torch-ext"),
        "CPATH": "/opt/rocm/include",
        "SGLANG_YUE2_PROFILE": str(TRACE),
    },
}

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


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    ident = {
        "upstream_commit": subprocess.check_output(
            ["git", "-C", str(ARM["src"]), "rev-parse", "HEAD"], text=True).strip(),
        "upstream_tree": subprocess.check_output(
            ["git", "-C", str(ARM["src"]), "rev-parse", "HEAD^{tree}"], text=True).strip(),
        "venv": str(ARM["venv"]),
        "profile_env": "SGLANG_YUE2_PROFILE=" + str(TRACE),
    }
    (OUT / "runtime_identity.json").write_text(json.dumps(ident, indent=1))

    req_dir = OUT / "request"
    payload = {
        "style": STYLE, "lyrics": LYRICS, "seed": 831001,
        "output_path": str(req_dir), "output_file_name": "song.wav",
        "artifacts_dir": str(req_dir / "candidate_0"),
        "id": "rc74_c02_ar_profile_en_long",
        "cot": "full", "ode_steps": 32, "semantic_max_tokens": 9000,
        "abc_max_tokens": 4096, "vae_core_frames": 1024,
        "vae_halo_frames": 16,
    }
    reqs_path = OUT / "requests.json"
    reqs_path.write_text(json.dumps([payload], indent=1))

    env = {
        "YUE2_WORKSPACE": str(WS), "YUE2_VENV": str(ARM["venv"]),
        "YUE2_SGLANG_SRC": str(ARM["src"]), "YUE2_REPO": str(REPO),
        "RWS_PORT": str(PORT), "RWS_HOST": "127.0.0.1",
        "HOST": "127.0.0.1", "PORT": str(PORT),
        "YUE2_SERVE_SCRIPT": str(ARM["serve"]),
        "MODEL_PATH": str(WS / "models/YuE2-3B"),
        "VAE_PATH": str(WS / "models/YuE2-Vae-legacy"),
        **ARM["env"],
    }
    inner = [sys.executable, str(REPO / "scripts/rc71_request_exec.py"),
             "--port", str(PORT), "--requests", str(reqs_path),
             "--receipt-dir", str(OUT / "receipts"),
             "--runtime-identity", str(OUT / "runtime_identity.json"),
             "--arm", "B3-profile", "--timeout-s", "1800",
             "--finalize-python", f"{ARM['venv']}/bin/python",
             "--model-dir", str(WS / "models/YuE2-3B"),
             "--vae-dir", str(WS / "models/YuE2-Vae-legacy")]
    cmd = ["bash", str(REPO / "scripts/campaign_ops/run_with_server.sh"),
           "--log-dir", str(OUT / "lifecycle"), "--port", str(PORT),
           "--", *inner]
    print("[c02] launching profiled AR run", flush=True)
    t0 = time.time()
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    (OUT / "lifecycle_stdout.txt").write_text(
        f"rc={proc.returncode}\n--- stdout ---\n{proc.stdout[-20000:]}\n"
        f"--- stderr ---\n{proc.stderr[-8000:]}")
    print(f"[c02] rc={proc.returncode} wall={time.time()-t0:.0f}s "
          f"trace={TRACE} size={TRACE.stat().st_size if TRACE.exists() else 0}")
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
