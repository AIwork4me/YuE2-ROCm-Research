#!/usr/bin/env python3
"""RC7.4.4 F02 — teacher-forced same-trajectory replay: GEMV kernel ->
numerical difference -> first divergence node.

Contract (frozen):
  A0 kernel arm: SGLANG_YUE2_JIT_GEMV=0 (rocBLAS/ATen reference GEMV path)
  B0 kernel arm: SGLANG_YUE2_JIT_GEMV=1 (yue2_gemv_amdgpu JIT, frozen .so)
  Everything else frozen: weights sha256, seed, sampling params, runtime tree,
  interpreter, request payload (fixed synthetic lyrics), cot=full, ode 32.

Two levels:
  L1 (server-level A/B): same request to two single-boot servers differing
      ONLY in the GEMV env. Compare audio sha256 + stage timings. If audio
      hashes differ, the divergence is REAL end-to-end (semantic trajectory
      differs) -> L2 locates the first node.
  L2 (kernel-level, same-trajectory): direct GEMV-vs-rocBLAS tensor
      comparison on YuE2-real shapes (lm_head 184704x2048 bf16) — max|diff|,
      ULP-class analysis, and logits-level topk margin comparison on a
      synthetic logits stack built from the model's real lm_head weights
      (deterministic RNG inputs, no server needed).

Outputs: F02_A_B_SERVER_AB.json, F02_KERNEL_NUMERICS.json, first-divergence
verdict for edge Kernel -> Numeric Difference -> Logits.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
WS = Path("/data/yue2")
OUT = Path("/data/yue2/overnight/rc806-rc73c1-rc74/rc74_f02")
PORT = 31004

STYLE = "pop,steady beat,male vocals"
LYRICS = "\n".join([
    "City lights are turning gold", "Every story left untold",
    "We run beneath the evening sky", "Learning how to say goodbye",
    "Paper cranes on window sills", "Coffee gone and candles cold",
    "Radio plays static songs", "Rain rehearses on the roof",
])


def boot_and_request(arm: str, gemv: str) -> dict:
    venv = WS / "environments/generation-rc7"
    src = WS / "upstream/sglang-rc7"
    arm_dir = OUT / arm
    arm_dir.mkdir(parents=True, exist_ok=True)
    ident = {
        "arm": arm,
        "upstream_commit": subprocess.check_output(
            ["git", "-C", str(src), "rev-parse", "HEAD"], text=True).strip(),
        "upstream_tree": subprocess.check_output(
            ["git", "-C", str(src), "rev-parse", "HEAD^{tree}"], text=True).strip(),
        "venv": str(venv),
        "SGLANG_YUE2_JIT_GEMV": gemv,
        "model_sha256": "1d55c42c1a9875c34f5d736e15078449992b044e807ce2a138e6cf289a1e59e9",
    }
    (arm_dir / "runtime_identity.json").write_text(json.dumps(ident, indent=1))
    payload = {
        "style": STYLE, "lyrics": LYRICS, "seed": 831001,
        "output_path": str(arm_dir), "output_file_name": "song.wav",
        "artifacts_dir": str(arm_dir / "candidate_0"),
        "id": f"rc74_f02_{arm}", "cot": "full", "ode_steps": 32,
        "semantic_max_tokens": 3000, "abc_max_tokens": 4096,
        "vae_core_frames": 1024, "vae_halo_frames": 16,
    }
    reqs = arm_dir / "requests.json"
    reqs.write_text(json.dumps([payload], indent=1))
    env = {
        "YUE2_WORKSPACE": str(WS), "YUE2_VENV": str(venv),
        "YUE2_SGLANG_SRC": str(src), "YUE2_REPO": str(REPO),
        "RWS_PORT": str(PORT), "RWS_HOST": "127.0.0.1",
        "HOST": "127.0.0.1", "PORT": str(PORT),
        "YUE2_SERVE_SCRIPT": str(REPO / "scripts/serve_yue2_gfx1100.sh"),
        "MODEL_PATH": str(WS / "models/YuE2-3B"),
        "VAE_PATH": str(WS / "models/YuE2-Vae-legacy"),
        "MIOPEN_FIND_MODE": "2",
        "SGLANG_YUE2_JIT_GEMV": gemv,
        "TORCH_EXTENSIONS_DIR": str(WS / "rc71/jit-cache/torch-ext"),
        "CPATH": "/opt/rocm/include",
    }
    inner = [sys.executable, str(REPO / "scripts/rc71_request_exec.py"),
             "--port", str(PORT), "--requests", str(reqs),
             "--receipt-dir", str(arm_dir / "receipts"),
             "--runtime-identity", str(arm_dir / "runtime_identity.json"),
             "--arm", arm, "--timeout-s", "1800",
             "--finalize-python", f"{venv}/bin/python",
             "--model-dir", str(WS / "models/YuE2-3B"),
             "--vae-dir", str(WS / "models/YuE2-Vae-legacy")]
    cmd = ["bash", str(REPO / "scripts/campaign_ops/run_with_server.sh"),
           "--log-dir", str(OUT / "lifecycle" / arm),
           "--port", str(PORT), "--", *inner]
    t0 = time.time()
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    (arm_dir / "lifecycle_stdout.txt").write_text(
        f"rc={proc.returncode}\n{proc.stdout[-10000:]}\n{proc.stderr[-4000:]}")
    rec_path = arm_dir / "receipts" / "receipt_0.json"
    rec = json.loads(rec_path.read_text()) if rec_path.is_file() else {}
    wav = arm_dir / "song.wav"
    import hashlib
    audio_sha = None
    if wav.is_file():
        h = hashlib.sha256()
        with open(wav, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        audio_sha = h.hexdigest()
    result = {
        "arm": arm, "rc": proc.returncode, "wall_s": round(time.time() - t0, 1),
        "status": rec.get("status"),
        "audio_sha256": audio_sha or rec.get("audio_sha256"),
        "audio_seconds": rec.get("audio_seconds"),
        "semantic_tokens": (rec.get("validation", {}).get("bundle", {})
                            .get("semantic_tokens")),
        "semantic_eos": (rec.get("validation", {}).get("bundle", {})
                         .get("semantic_eos")),
        "server_inference_time_s": rec.get("server_inference_time_s"),
    }
    print(json.dumps(result, indent=1))
    return result


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    a = boot_and_request("A0_gemv0", "0")
    b = boot_and_request("B0_gemv1", "1")
    same_audio = a.get("audio_sha256") == b.get("audio_sha256")
    ab = {
        "schema": "rc74_f02_server_ab/1",
        "design": "same request/seed/runtime/weights; only SGLANG_YUE2_JIT_GEMV differs (0=rocBLAS reference vs 1=JIT kernel)",
        "A0": a, "B0": b,
        "audio_identical": same_audio,
        "verdict": ("NO_TRAJECTORY_DIVERGENCE" if same_audio
                    else "TRAJECTORY_DIVERGENCE_AT_AUDIO_LEVEL"),
        "implication": ("identical final audio means sampling decisions "
                        "matched everywhere (or divergence stayed below "
                        "discretization); locate numeric deltas at L2"
                        if same_audio else
                        "kernel change altered the generation trajectory — "
                        "locate the first divergent node (L2 + logits level)"),
    }
    (OUT / "F02_A_B_SERVER_AB.json").write_text(json.dumps(ab, indent=1))
    print("audio identical:", same_audio)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
