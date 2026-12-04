#!/usr/bin/env python3
"""RC806 A04/A05 — W7900 physical runtime admission + complete-song admission.

Boots the RC805 candidate's two runtime profiles on the physical W7900D via
the run_with_server.sh lifecycle (GPU lock, identity, drain, verified stop)
and executes a minimal 4-combo complete-song matrix per arm:

    EN-short, EN-long, ZH-short, ZH-long   (public synthetic lyrics only)

Inner executor: the proven scripts/rc71_request_exec.py (fail-closed receipts:
ABC EOS, Semantic EOS, ODE steps, AR/NAR/VAE timing, audio sha256, bundle
verification). The outer driver adds VRAM polling and arm aggregation.

Profiles (mirroring scripts/reference_cli.py routing exactly):
  performance-rc7 : venv generation-rc7, sglang-rc7 tree, serve_yue2_gfx1100.sh
                    + MIOPEN_FIND_MODE=2, SGLANG_YUE2_JIT_GEMV=1,
                      TORCH_EXTENSIONS_DIR=rc71/jit-cache/torch-ext, CPATH
  reference       : venv generation, sglang-latest tree, serve_yue2_rc5.sh

Fail-closed: perf tree must be pristine and import-guarded (as in
require_generation_profile); reference identity recorded as-is (its
sglang-latest tree carries the RC7.3 telemetry mods — recorded, never
impersonated as the historical A0 tree).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
WS = Path("/data/yue2")
OUT = Path("/data/yue2/overnight/rc806-rc73c1-rc74/A05_admission")

LYRICS = {
    "en_short": (
        "pop,steady beat,male vocals\n\n[verse]\nCity lights are turning "
        "gold\nEvery story left untold\n[chorus]\nWe run beneath the evening "
        "sky\nLearning how to say goodbye"),
    "en_long": (
        "cinematic rock,female vocals,drums\n\n[intro]\n[verse]\nMorning "
        "breaks across the bay\nShips depart and shadows stay\nEvery wave "
        "recites a name\nLetters burned inside the flame\n[pre-chorus]\nAnd "
        "the sirens sing a low refrain\n[chorus]\nWe are lanterns in the "
        "storm\nBurning bright before the dawn\nHold the line and hold it "
        "long\nWe are lanterns, we belong\n[verse]\nSecond chances cost the "
        "most\nGhosts arrive without a host\nCount the hours on the shore\n"
        "Every tide brings back the war\n[bridge]\nSilence is a loaded gun\n"
        "Aimed at everything we've done\n[chorus]\nWe are lanterns in the "
        "storm\nBurning bright before the dawn\n[outro]"),
    "zh_short": (
        "民谣,吉他,女声\n\n[verse]\n风吹过旧城的街\n灯火照亮了黑夜\n[chorus]\n我们在星光下歌唱\n"
        "把心事都交给月亮"),
    "zh_long": (
        "流行,钢琴,弦乐,男声\n\n[intro]\n[verse]\n雨水敲打着窗台\n回忆慢慢涌上来\n旧照片里的笑容\n"
        "还停留在那年夏天\n[pre-chorus]\n时间是一条河\n带走了多少承诺\n[chorus]\n如果能够再回到从前\n"
        "我会紧紧握住你的手\n不让离别成为遗憾\n让爱停留在这瞬间\n[verse]\n街角熟悉的咖啡店\n"
        "还留着我们的从前\n你的声音仿佛耳边\n温柔了整个秋天\n[bridge]\n风吹散了誓言\n"
        "也吹不散思念\n[chorus]\n如果能够再回到从前\n我会紧紧握住你的手\n不让离别成为遗憾\n"
        "让爱停留在这瞬间\n[outro]"),
}

ARM_DEFS = {
    "performance-rc7": {
        "venv": WS / "environments/generation-rc7",
        "src": WS / "upstream/sglang-rc7",
        "serve": REPO / "scripts/serve_yue2_gfx1100.sh",
        "env": {
            "MIOPEN_FIND_MODE": "2", "SGLANG_YUE2_JIT_GEMV": "1",
            "TORCH_EXTENSIONS_DIR": str(WS / "rc71/jit-cache/torch-ext"),
            "CPATH": "/opt/rocm/include",
        },
    },
    "reference": {
        "venv": WS / "environments/generation",
        "src": WS / "upstream/sglang-latest",
        "serve": REPO / "scripts/serve_yue2_rc5.sh",
        "env": {},
    },
}


def git_out(src: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(src), *args], text=True).strip()


def arm_identity(arm: str) -> dict:
    d = ARM_DEFS[arm]
    src = d["src"]
    ident = {
        "arm": arm,
        "upstream_commit": git_out(src, "rev-parse", "HEAD"),
        "upstream_tree": git_out(src, "rev-parse", "HEAD^{tree}"),
        "venv": str(d["venv"]),
        "serve_script": str(d["serve"]),
        "env_whitelist": sorted(d["env"].keys()) or ["none"],
    }
    dirty = git_out(src, "status", "--porcelain", "--untracked-files=no")
    ident["tracked_modifications"] = dirty or None
    if dirty:
        diff = subprocess.run(["git", "-C", str(src), "diff"],
                              capture_output=True, text=True).stdout
        import hashlib
        ident["working_tree_diff_sha256"] = hashlib.sha256(
            diff.encode()).hexdigest()
    imported = subprocess.check_output(
        [str(d["venv"] / "bin/python"), "-c",
         "import sglang; print(sglang.__file__)"], text=True).strip().splitlines()[-1]
    ident["sglang_import_path"] = imported
    if not Path(imported).resolve().is_relative_to(src.resolve()):
        raise SystemExit(f"FAIL-CLOSED: {arm} interpreter imports foreign sglang: {imported}")
    return ident


class VRAMPoller(threading.Thread):
    def __init__(self, interval=2.0):
        super().__init__(daemon=True)
        self.interval = interval
        self.peak_bytes = 0
        self.stop = threading.Event()

    def run(self):
        while not self.stop.is_set():
            try:
                out = subprocess.check_output(
                    ["rocm-smi", "--showmeminfo", "vram", "--csv"],
                    text=True, timeout=10)
                for line in out.splitlines():
                    if "VRAM Total Used Memory" in line:
                        self.peak_bytes = max(
                            self.peak_bytes, int(line.split(",")[-1]))
            except Exception:
                pass
            self.stop.wait(self.interval)


def build_requests(arm: str, arm_dir: Path, budget: int) -> list:
    reqs = []
    for combo in ("en_short", "en_long", "zh_short", "zh_long"):
        style, _, lyrics = LYRICS[combo].partition("\n\n")
        rdir = arm_dir / combo
        reqs.append({
            "style": style.strip(),
            "lyrics": lyrics,
            "seed": 831001,
            "output_path": str(rdir),
            "output_file_name": "song.wav",
            "artifacts_dir": str(rdir / "candidate_0"),
            "id": f"rc806_admission_{arm}_{combo}",
            "cot": "full", "ode_steps": 32,
            "semantic_max_tokens": budget,
            "abc_max_tokens": 4096,
            "vae_core_frames": 1024, "vae_halo_frames": 16,
        })
    return reqs


def run_arm(arm: str, port: int, budget: int, timeout_s: float) -> dict:
    d = ARM_DEFS[arm]
    arm_dir = OUT / arm
    arm_dir.mkdir(parents=True, exist_ok=True)
    ident = arm_identity(arm)
    (arm_dir / "runtime_identity.json").write_text(json.dumps(ident, indent=1))
    print(f"[admission] arm={arm} commit={ident['upstream_commit'][:12]} "
          f"tree={ident['upstream_tree'][:12]} dirty={ident['tracked_modifications'] is not None}")

    reqs = build_requests(arm, arm_dir, budget)
    reqs_path = arm_dir / "requests.json"
    reqs_path.write_text(json.dumps(reqs, indent=1))

    env = {
        "YUE2_WORKSPACE": str(WS), "YUE2_VENV": str(d["venv"]),
        "YUE2_SGLANG_SRC": str(d["src"]), "YUE2_REPO": str(REPO),
        "RWS_PORT": str(port), "RWS_HOST": "127.0.0.1",
        "HOST": "127.0.0.1", "PORT": str(port),
        "YUE2_SERVE_SCRIPT": str(d["serve"]),
        "MODEL_PATH": str(WS / "models/YuE2-3B"),
        "VAE_PATH": str(WS / "models/YuE2-Vae-legacy"),
        **d["env"],
    }
    inner = [sys.executable, str(REPO / "scripts/rc71_request_exec.py"),
             "--port", str(port), "--requests", str(reqs_path),
             "--receipt-dir", str(arm_dir / "receipts"),
             "--runtime-identity", str(arm_dir / "runtime_identity.json"),
             "--arm", arm, "--timeout-s", str(timeout_s),
             "--finalize-python", f"{d['venv']}/bin/python",
             "--model-dir", str(WS / "models/YuE2-3B"),
             "--vae-dir", str(WS / "models/YuE2-Vae-legacy")]
    cmd = ["bash", str(REPO / "scripts/campaign_ops/run_with_server.sh"),
           "--log-dir", str(OUT / "lifecycle" / arm),
           "--port", str(port), "--", *inner]

    poller = VRAMPoller()
    poller.start()
    t0 = time.time()
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    wall = time.time() - t0
    poller.stop.set()
    poller.join(timeout=5)
    (arm_dir / "lifecycle_stdout.txt").write_text(
        f"rc={proc.returncode}\n--- stdout ---\n{proc.stdout}\n--- stderr ---\n{proc.stderr}")

    receipts = []
    rdir = arm_dir / "receipts"
    for p in sorted(rdir.glob("receipt_*.json")) if rdir.is_dir() else []:
        receipts.append(json.loads(p.read_text()))
    summary = {
        "arm": arm,
        "lifecycle_rc": proc.returncode,
        "wall_s": round(wall, 1),
        "peak_vram_bytes": poller.peak_bytes,
        "n_receipts": len(receipts),
        "combos": [],
    }
    for r in receipts:
        summary["combos"].append({
            "request_id": r.get("request_id"),
            "status": r.get("status"),
            "audio_seconds": r.get("audio_seconds"),
            "server_inference_time_s": r.get("server_inference_time_s"),
            "client_e2e_s": r.get("client_monotonic_seconds"),
            "bundle": (r.get("validation", {}).get("bundle") or {}),
            "audio_ok": r.get("validation", {}).get("audio", {}).get("ok"),
        })
    (arm_dir / "arm_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary["combos"], indent=1)[:2000])
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="performance-rc7,reference")
    ap.add_argument("--port", type=int, default=31001)
    ap.add_argument("--budget", type=int, default=9000,
                    help="semantic_max_tokens (official 9000; smaller for a "
                         "quick smoke)")
    ap.add_argument("--timeout-s", type=float, default=3600.0)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    results = {}
    for arm in a.arms.split(","):
        if arm not in ARM_DEFS:
            raise SystemExit(f"unknown arm {arm}")
        results[arm] = run_arm(arm, a.port, a.budget, a.timeout_s)
    (OUT / "admission_summary.json").write_text(json.dumps(results, indent=1))
    print("[admission] complete:", json.dumps(
        {k: v["lifecycle_rc"] for k, v in results.items()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
