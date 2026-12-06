#!/usr/bin/env python3
"""ABC-only symbolic planning interface (RC7.4-Y Y05).

Runs WITHOUT the audio decoder and without the semantic AR stage. Given one or
more generated ABC scores (or a directory of candidate artifacts), it
estimates each plan's realized duration from the ABC meter/tempo/bar count,
checks structural integrity, and selects the plan closest to a target.

This is a research interface, not a product duration controller: it can only
choose among plans that already exist. It never truncates, pads, or changes
playback speed.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

TARGETS = (30, 40, 60, 120, 180)


def parse_abc(text: str) -> dict:
    bpm = 120.0
    beats_per_bar = 4.0
    voices: dict[str, int] = {}
    current = None
    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith("Q:"):
            m = re.search(r"1/4\s*=\s*(\d+)", line)
            if m:
                bpm = float(m.group(1))
        elif line.startswith("M:"):
            m = re.match(r"M:(\d+)/(\d+)", line)
            if m:
                beats_per_bar = float(m.group(1)) * 4.0 / float(m.group(2))
        elif line.startswith("V:"):
            current = line[2:].strip().split()[0]
            voices.setdefault(current, 0)
        elif current and line and not line.startswith(("%", "K:", "L:", "T:", "X:", "Z:")):
            voices[current] += line.count("|")
    bars = max(voices.values()) if voices else 0
    return {
        "bpm": bpm,
        "meter_beats_per_bar": beats_per_bar,
        "bars": bars,
        "voices": len(voices),
        "estimated_seconds": bars * beats_per_bar * 60.0 / bpm,
        "structural_ok": bars > 0 and len(voices) >= 1,
    }


def plan_from_abc(path: Path) -> dict:
    text = path.read_text(errors="replace")
    return {"id": path.parent.name if path.name == "score.abc" else path.stem,
            "abc_path": str(path), **parse_abc(text)}


def select(candidates: list[dict], target: float, tolerance: float) -> dict:
    viable = [c for c in candidates if c["structural_ok"]]
    if not viable:
        raise ValueError("no structurally valid ABC plan")
    chosen = min(viable, key=lambda c: (abs(c["estimated_seconds"] - target), c["id"]))
    return {"target_seconds": target, "tolerance_seconds": tolerance,
            "selected": chosen,
            "predicted_hit": abs(chosen["estimated_seconds"] - target) <= tolerance,
            "n_candidates": len(candidates)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--abc", type=Path, nargs="*", help="score.abc files")
    ap.add_argument("--candidate-root", type=Path,
                    help="directory containing candidate dirs with score.abc")
    ap.add_argument("--target", type=float)
    ap.add_argument("--tolerance", type=float, default=3.0)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    paths = list(args.abc or [])
    if args.candidate_root:
        paths += sorted(args.candidate_root.glob("*/score.abc"))
    if not paths:
        raise SystemExit("no ABC inputs")
    plans = [plan_from_abc(p) for p in paths]
    result = {"schema": "rc74y-abc-plan/1", "plans": plans}
    if args.target is not None:
        result["selection"] = select(plans, args.target, args.tolerance)
    text = json.dumps(result, indent=2)
    if args.out:
        args.out.write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
