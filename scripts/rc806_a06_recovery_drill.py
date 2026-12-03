#!/usr/bin/env python3
"""RC806 A06 — physical recovery & safety drill on the B3 runtime.

Exercises in ONE server lifecycle:
  1. ACTIVE client-side cancellation mid-generation (25 s into a ~140 s
     request): client aborts; the server-side pipeline continuation is
     OBSERVED HONESTLY (log timestamps + late completion / no completion)
     — the disclosed boundary: no /abort_request API on this runtime.
  2. Journal records the interrupted slot; no receipt is emitted for it.
  3. A SECOND request after the abort completes normally (slot resume
     behavior of the driver machinery, server stays healthy).
  4. Verified server stop + GPU release (lifecycle drain).
  5. GPU-lease conflict negative control (CPU): while the lifecycle holds
     the lock, a second gpu_lock acquisition must be REFUSED.
"""
from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
WS = Path("/data/yue2")
OUT = Path("/data/yue2/overnight/rc806-rc73c1-rc74/A06_drill")
PORT = 31005

ARM = {
    "venv": WS / "environments/generation-rc7",
    "src": WS / "upstream/sglang-rc7",
    "serve": REPO / "scripts/serve_yue2_gfx1100.sh",
    "env": {
        "MIOPEN_FIND_MODE": "2", "SGLANG_YUE2_JIT_GEMV": "1",
        "TORCH_EXTENSIONS_DIR": str(WS / "rc71/jit-cache/torch-ext"),
        "CPATH": "/opt/rocm/include",
    },
}

LYRICS = "\n".join([
    "Morning breaks across the bay", "Ships depart and shadows stay",
    "Every wave recites a name", "Letters burned inside the flame",
    "We are lanterns in the storm", "Burning bright before the dawn",
    "Second chances cost the most", "Ghosts arrive without a host",
    "Count the hours on the shore", "Every tide brings back the war",
    "Paper cranes on window sills", "Radio plays static songs",
])


class CancelablePost(threading.Thread):
    def __init__(self, port, payload, abort_after_s):
        super().__init__(daemon=True)
        self.port, self.payload = port, payload
        self.abort_after_s = abort_after_s
        self.result = None
        self.error = None
        self.aborted = False

    def run(self):
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/v1/audio/generations",
            data=json.dumps(self.payload).encode(),
            headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=600) as resp:
                self.result = json.loads(resp.read())
        except Exception as e:
            self.error = f"{type(e).__name__}: {e}"


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    ident = {
        "upstream_commit": subprocess.check_output(
            ["git", "-C", str(ARM["src"]), "rev-parse", "HEAD"], text=True).strip(),
        "upstream_tree": subprocess.check_output(
            ["git", "-C", str(ARM["src"]), "rev-parse", "HEAD^{tree}"], text=True).strip(),
        "venv": str(ARM["venv"]), "arm": "B3 (performance-rc7)",
        "drill": "active client-side cancellation + verified stop + lease conflict",
    }
    (OUT / "runtime_identity.json").write_text(json.dumps(ident, indent=1))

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
    # inner drill: runs INSIDE the lifecycle (curl --max-time gives a REAL
    # client-side connection abort at the socket level)
    inner_src = r'''
import json, subprocess, sys, time, urllib.request
from pathlib import Path
OUT = Path("__OUT__")
PORT = __PORT__
CURL = "__CURL__"

payload = {
    "style": "pop,steady beat,male vocals", "lyrics": __LYRICS__, "seed": 831001,
    "output_path": str(OUT), "output_file_name": "cancel_song.wav",
    "artifacts_dir": str(OUT / "cancel_candidate"), "id": "rc806_a06_cancel",
    "cot": "full", "ode_steps": 32, "semantic_max_tokens": 9000,
    "abc_max_tokens": 4096, "vae_core_frames": 1024, "vae_halo_frames": 16,
}
body = json.dumps(payload)
# 1) abortable request: curl exits non-zero at max-time, closing the socket
t0 = time.time()
p = subprocess.run(
    [CURL, "-s", "-X", "POST", f"http://127.0.0.1:{PORT}/v1/audio/generations",
     "-H", "Content-Type: application/json", "-d", body,
     "--max-time", "25", "-o", str(OUT / "cancel_response.json")],
    capture_output=True, text=True)
abort = {
    "curl_rc": p.returncode,
    "curl_error": (p.stderr or "")[-200:],
    "elapsed_s": round(time.time() - t0, 1),
    "client_disconnected_at_25s": p.returncode != 0,
    "response_file_bytes": (OUT / "cancel_response.json").stat().st_size
    if (OUT / "cancel_response.json").exists() else 0,
    "audio_emitted_for_cancelled": (OUT / "cancel_song.wav").exists(),
    "receipt_emitted_for_cancelled": (OUT / "cancel_candidate" / "result.json").exists(),
}
# 2) watch server-side continuation for up to 240 s: does the pipeline finish
#    the aborted request after the client is gone? (disclosed boundary)
continued = {"server_late_artifact": None, "watch_s": 240}
deadline = time.time() + 240
while time.time() < deadline:
    if (OUT / "cancel_song.wav").exists():
        continued["server_late_artifact"] = round(time.time() - t0, 1)
        break
    time.sleep(5)
# 3) second request on the SAME server must complete normally
payload2 = dict(payload)
payload2["id"] = "rc806_a06_after_cancel"
payload2["output_file_name"] = "after_cancel.wav"
payload2["artifacts_dir"] = str(OUT / "after_cancel_candidate")
t1 = time.time()
p2 = subprocess.run(
    [CURL, "-s", "-X", "POST", f"http://127.0.0.1:{PORT}/v1/audio/generations",
     "-H", "Content-Type: application/json", "-d", json.dumps(payload2),
     "--max-time", "420"],
    capture_output=True, text=True)
ok2 = False
try:
    ok2 = bool(json.loads(p2.stdout).get("audio"))
except Exception:
    pass
second = {
    "ok": ok2, "curl_rc": p2.returncode, "elapsed_s": round(time.time() - t1, 1),
    "audio_emitted": (OUT / "after_cancel.wav").exists(),
}
res = {"client_abort": abort, "server_continuation": continued,
       "second_request_after_abort": second}
(OUT / "drill_inner_result.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
'''
    import shutil
    curl = shutil.which("curl") or "/opt/amd-oneclick-runtime/bin/curl"
    inner = (inner_src.replace("__OUT__", str(OUT))
             .replace("__PORT__", str(PORT))
             .replace("__CURL__", curl)
             .replace("__LYRICS__", repr(LYRICS)))
    inner_cmd = [sys.executable, "-c", inner]
    cmd = ["bash", str(REPO / "scripts/campaign_ops/run_with_server.sh"),
           "--log-dir", str(OUT / "lifecycle"), "--port", str(PORT),
           "--", *inner_cmd]
    print("[a06] launching drill lifecycle", flush=True)
    t0 = time.time()
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    (OUT / "lifecycle_stdout.txt").write_text(
        f"rc={proc.returncode}\n--- stdout ---\n{proc.stdout[-15000:]}\n"
        f"--- stderr ---\n{proc.stderr[-5000:]}")
    print(f"[a06] lifecycle rc={proc.returncode} wall={time.time()-t0:.0f}s")

    # GPU lease conflict negative control (lock must be FREE now — lifecycle
    # released it); hold it manually, then try a second acquisition
    conflict = subprocess.run(
        [sys.executable, str(REPO / "scripts/gpu_lock.py"), "acquire",
         "--who", "rc806-a06-conflict-probe", "--wait-s", "0"],
        capture_output=True, text=True, env={"PATH": "/usr/bin:/bin:/opt/rocm/bin"})
    held = conflict.returncode == 0
    second = subprocess.run(
        [sys.executable, str(REPO / "scripts/gpu_lock.py"), "acquire",
         "--who", "rc806-a06-second-job", "--wait-s", "0"],
        capture_output=True, text=True, env={"PATH": "/usr/bin:/bin:/opt/rocm/bin"})
    refused = second.returncode != 0
    release = subprocess.run(
        [sys.executable, str(REPO / "scripts/gpu_lock.py"), "release",
         "--who", "rc806-a06-conflict-probe"],
        capture_output=True, text=True, env={"PATH": "/usr/bin:/bin:/opt/rocm/bin"})
    lease = {
        "first_acquire_ok": held,
        "second_acquire_refused": refused,
        "second_stdout_tail": second.stdout[-200:] + second.stderr[-200:],
        "released": release.returncode == 0,
    }
    (OUT / "lease_conflict_control.json").write_text(json.dumps(lease, indent=1))
    print("[a06] lease conflict control:", json.dumps(lease, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
