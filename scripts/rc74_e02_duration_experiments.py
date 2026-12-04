#!/usr/bin/env python3
"""RC7.4.3 E02 — controlled duration experiments (GPU, one server boot).

Design: lyrics-line dose-response on natural EOS duration.

E01 established: audio_seconds == semantic_tokens * 0.04 EXACTLY and the
model reaches natural EOS in 378/384 cases. So duration control = making EOS
land near the target. Candidate controllable inputs: lyric line count
(lyrics→ABC planning→semantic length).

Grid (all synthetic public lyrics, same style family, seed fixed):
  D1: lyric lines 4, 6, 8, 10, 12, 14, 16, 20, 24, 32 (EN verse/chorus text)
  + duration-aware style hints: 'short jingle', 'brief', 'extended outro'
  + token budget arms WITHOUT truncation credit: budget = target/0.04 and
    natural EOS required for a HIT (truncated = MISS, never counted).

Per request record: audio_seconds, semantic_tokens, EOS reason, abc tokens,
bars, planned duration, AR/NAR/VAE seconds. This drives the D3 duration
predictor: tokens(lines) regression + hit-rate simulation at the five
product bands.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
WS = Path("/data/yue2")
OUT = Path("/data/yue2/overnight/rc806-rc73c1-rc74/rc74_e02")
PORT = 31003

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

EN_LINE_POOL = [
    "Morning breaks across the bay",
    "Ships depart and shadows stay",
    "Every wave recites a name",
    "Letters burned inside the flame",
    "And the sirens sing a low refrain",
    "We are lanterns in the storm",
    "Burning bright before the dawn",
    "Hold the line and hold it long",
    "We are lanterns, we belong",
    "Second chances cost the most",
    "Ghosts arrive without a host",
    "Count the hours on the shore",
    "Every tide brings back the war",
    "Silence is a loaded gun",
    "Aimed at everything we've done",
    "Paper cranes on window sills",
    "Coffee gone and candles cold",
    "Radio plays static songs",
    "Rain rehearses on the roof",
    "Streetlights hum a minor chord",
    "Photographs in empty drawers",
    "Winter learned our quiet words",
    "Anchors drift and engines stall",
    "Horizons fold the day in half",
    "Ferris wheels forget the crowd",
    "Neon rivers guide us home",
    "Every ending starts a song",
    "Echoes teach the walls our names",
    "Dust and daylight share the floor",
    "Maps of places we won't go",
    "Chairs that hold an absent shape",
    "Clocks negotiate with dawn",
]

ZH_LINE_POOL = [
    "风吹过旧城的街",
    "灯火照亮了黑夜",
    "我们在星光下歌唱",
    "把心事都交给月亮",
    "雨水敲打着窗台",
    "回忆慢慢涌上来",
    "旧照片里的笑容",
    "还停留在那年夏天",
    "时间是一条河",
    "带走了多少承诺",
    "如果能够再回到从前",
    "我会紧紧握住你的手",
    "不让离别成为遗憾",
    "让爱停留在这瞬间",
    "街角熟悉的咖啡店",
    "还留着我们的从前",
    "你的声音仿佛耳边",
    "温柔了整个秋天",
    "风吹散了誓言",
    "也吹不散思念",
    "远方的灯火渐暗",
    "故事写满了信笺",
    "青春是一场大雨",
    "淋湿了所有的从前",
    "掌心的温度未冷",
    "岁月却已走远",
    "翻开泛黄的书页",
    "字里行间都是昨天",
    "夜色温柔地降临",
    "星星眨着眼睛",
    "梦里的那片海洋",
    "藏着我们的小秘密",
]


def build_requests() -> list:
    reqs = []

    def add(rid, style, lyrics, budget=9000, seed=831001):
        rdir = OUT / rid
        reqs.append({
            "style": style, "lyrics": lyrics, "seed": seed,
            "output_path": str(rdir), "output_file_name": "song.wav",
            "artifacts_dir": str(rdir / "candidate_0"), "id": f"rc74_e02_{rid}",
            "cot": "full", "ode_steps": 32, "semantic_max_tokens": budget,
            "abc_max_tokens": 4096, "vae_core_frames": 1024,
            "vae_halo_frames": 16,
        })

    # D1a: lyrics-line dose-response EN (natural budget, no truncation risk)
    for n in (4, 6, 8, 10, 12, 14, 16, 20, 24, 32):
        lines = EN_LINE_POOL[:n]
        if n >= 12:  # add a chorus marker mid-way for realism
            lines = lines[: n - 2] + ["[chorus]"] + lines[n - 2:]
        add(f"en_L{n:02d}", "pop,steady beat,male vocals",
            "\n".join(lines))
    # D1b: same grid ZH
    for n in (4, 6, 8, 10, 12, 16, 20, 24):
        lines = ZH_LINE_POOL[:n]
        if n >= 12:
            lines = lines[: n - 2] + ["[副歌]"] + lines[n - 2:]
        add(f"zh_L{n:02d}", "民谣,吉他,女声", "\n".join(lines))
    # D1c: duration-aware style hints at fixed lyrics (8 lines)
    for hint in ("short jingle", "brief", "extended outro", "long ballad"):
        add(f"hint_{hint.replace(' ', '_')}",
            f"pop,{hint},male vocals", "\n".join(EN_LINE_POOL[:8]))
    # D3: token-budget arms (truncation = MISS; only natural EOS counts)
    for target, budget in ((40, 1000), (60, 1500)):
        add(f"budget{target}_L8", "pop,steady beat,male vocals",
            "\n".join(EN_LINE_POOL[:8]), budget=budget)
        add(f"budget{target}_L16", "pop,steady beat,male vocals",
            "\n".join(EN_LINE_POOL[:16]), budget=budget)
    return reqs


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    ident = {
        "upstream_commit": subprocess.check_output(
            ["git", "-C", str(ARM["src"]), "rev-parse", "HEAD"], text=True).strip(),
        "upstream_tree": subprocess.check_output(
            ["git", "-C", str(ARM["src"]), "rev-parse", "HEAD^{tree}"], text=True).strip(),
        "venv": str(ARM["venv"]),
        "arm": "B3",
    }
    (OUT / "runtime_identity.json").write_text(json.dumps(ident, indent=1))
    reqs = build_requests()
    reqs_path = OUT / "requests.json"
    reqs_path.write_text(json.dumps(reqs, indent=1))
    print(f"[e02] {len(reqs)} requests")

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
             "--arm", "B3", "--timeout-s", "1800",
             "--finalize-python", f"{ARM['venv']}/bin/python",
             "--model-dir", str(WS / "models/YuE2-3B"),
             "--vae-dir", str(WS / "models/YuE2-Vae-legacy")]
    cmd = ["bash", str(REPO / "scripts/campaign_ops/run_with_server.sh"),
           "--log-dir", str(OUT / "lifecycle"), "--port", str(PORT),
           "--", *inner]
    t0 = time.time()
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    (OUT / "lifecycle_stdout.txt").write_text(
        f"rc={proc.returncode}\n--- stdout ---\n{proc.stdout[-20000:]}\n"
        f"--- stderr ---\n{proc.stderr[-8000:]}")
    print(f"[e02] rc={proc.returncode} wall={time.time()-t0:.0f}s")
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
