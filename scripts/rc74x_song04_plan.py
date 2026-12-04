#!/usr/bin/env python3
"""RC7.4-X SONG-04 — target-specific duration A/B with bounded re-planning
(driver-level bounded regeneration, D4 arm).

Design (pre-registered before any run):
  * Targets: 40s ±2s and 180s ±10s, natural dual EOS required for a HIT
    (truncated = MISS, always reported).
  * Roster per target: EN 6-line / 28-line lyrics (dose-response center),
    ZH 6-line / 28-line, 4 prompt shapes × distinct seeds.
  * D0 (baseline first-attempt): one request per roster slot, seed S.
  * D4 (bounded re-planning, driver level): if attempt 1 misses the band,
    retry with seed S+100, then S+200 (max 2 re-plans — each re-roll samples
    a NEW natural ABC plan AND semantic trajectory). Final song = last
    attempt; every attempt, cost, and failure is recorded (no cherry-
    picking: the protocol accepts the LAST attempt, not the best).
  * Cost accounting: per-request E2E server seconds + planning (AR/NAR/VAE)
    split from plan.json receipts.

Baseline for comparison: RC7.4 E02 first-attempt hit rates (same protocol
family, n=22) + this session's D0 first attempts.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

REPO = Path('/data/yue2/wt/rc74x-song')
WS = Path('/data/yue2')
OUT = Path('/data/yue2/overnight/rc74-x/song04_ab')
PORT = 31004
VENV = WS / 'environments/generation-rc7'
SRC = WS / 'upstream/sglang-rc7'
SERVE = REPO / 'scripts/serve_yue2_gfx1100.sh'

EN_LINES = [
    "Morning breaks across the bay", "Ships depart and shadows stay",
    "Every wave recites a name", "Letters burned inside the flame",
    "And the sirens sing a low refrain", "We are lanterns in the storm",
    "Burning bright before the dawn", "Hold the line and hold it long",
    "We are lanterns, we belong", "Second chances cost the most",
    "Ghosts arrive without a host", "Count the hours on the shore",
    "Every tide brings back the war", "Silence is a loaded gun",
    "Aimed at everything we've done", "Paper cranes on window sills",
    "Coffee gone and candles cold", "Radio plays static songs",
    "Rain rehearses on the roof", "Streetlights hum a minor chord",
    "Photographs in empty drawers", "Winter learned our quiet words",
    "Anchors drift and engines stall", "Horizons fold the day in half",
    "Ferris wheels forget the crowd", "Neon rivers guide us home",
    "Every ending starts a song", "Echoes teach the walls our names",
]
ZH_LINES = [
    "风吹过旧城的街", "灯火照亮了黑夜", "我们在星光下歌唱",
    "把心事都交给月亮", "雨水敲打着窗台", "回忆慢慢涌上来",
    "旧照片里的笑容", "还停留在那年夏天", "时间是一条河",
    "带走了多少承诺", "如果能够再回到从前", "我会紧紧握住你的手",
    "不让离别成为遗憾", "让爱停留在这瞬间", "街角熟悉的咖啡店",
    "还留着我们的从前", "你的声音仿佛耳边", "温柔了整个秋天",
    "风吹散了誓言", "也吹不散思念", "远方的灯火渐暗",
    "故事写满了信笺", "青春是一场大雨", "淋湿了所有的从前",
    "掌心的温度未冷", "岁月却已走远", "翻开泛黄的书页",
    "字里行间都是昨天",
]

TARGETS = [
    {'target': 40, 'tol': 2, 'en_lines': 6, 'zh_lines': 6, 'seeds': [840001, 840002, 840003, 840004],
     'max_total_requests': 10},
    {'target': 180, 'tol': 10, 'en_lines': 28, 'zh_lines': 28, 'seeds': [840101, 840102, 840103, 840104],
     'max_total_requests': 10},
]


def build_requests():
    reqs = []
    for t in TARGETS:
        slots = [
            (f"t{t['target']}_en", "pop,steady beat,male vocals",
             "\n".join(EN_LINES[:t['en_lines']])),
            (f"t{t['target']}_zh", "民谣,吉他,女声",
             "\n".join(ZH_LINES[:t['zh_lines']])),
            (f"t{t['target']}_en2", "pop,steady beat,female vocals",
             "\n".join(EN_LINES[:t['en_lines']])),
            (f"t{t['target']}_zh2", "流行,钢琴,男声",
             "\n".join(ZH_LINES[:t['zh_lines']])),
        ]
        for (slot, style, lyrics), seed in zip(slots, t['seeds']):
            rdir = OUT / slot
            reqs.append({
                'slot': slot, 'seed': seed, 'style': style, 'lyrics': lyrics,
                'dir': str(rdir), 'target': t['target'], 'tol': t['tol'],
            })
    return reqs


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    plan = build_requests()
    (OUT / 'experiment_plan.json').write_text(json.dumps(
        {'schema': 'rc74x-song04-plan/1', 'targets': TARGETS, 'slots': plan,
         'protocol': 'D0 first-attempt per slot; D4 retries (seed+100, seed+200) '
                     'on misses; accept LAST attempt; truncated always MISS'}, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
