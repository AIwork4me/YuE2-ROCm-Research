#!/usr/bin/env python3
"""Persistent B-only campaign mode enforcement helpers.

The campaign mode file is authoritative after ``env.sh`` is sourced.  It
cannot be downgraded to A,B by an inherited environment variable or restart.
All production entry points call :func:`enforce_environment` after loading the
mode file and validate arm/slot/metric inputs against it.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

Q = Path(__file__).resolve().parents[1]
def campaign_rel() -> str:
    return os.environ.get("YUE2_CAMPAIGN_REL", "execution-v1.4/rx7900xtx-wsl2-int8-only")


_cd = Q / campaign_rel() / "campaign_mode.json"
DEFAULT_MODE_FILE = (Q / "campaign_mode.json") if (Q / "campaign_mode.json").is_file() else _cd
ARMS = ("B",)
METRICS = ("per", "songbench", "mulan", "allmusiccaps", "q3o")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def validate_mode(mode: dict, source: str = "mode") -> dict:
    if not isinstance(mode, dict):
        raise ValueError(f"{source}: mode is not an object")
    if mode.get("schema") != "yue2-qual-campaign-mode/1":
        raise ValueError(f"{source}: unexpected schema {mode.get('schema')!r}")
    expected_campaign = campaign_rel()
    if mode.get("campaign") != expected_campaign:
        raise ValueError(f"{source}: unexpected campaign {mode.get('campaign')!r} (expected {expected_campaign!r})")
    if mode.get("allowed_arms") != ["B"]:
        raise ValueError(f"{source}: allowed_arms must be exactly ['B']")
    if set(mode.get("forbidden_arms") or []) != {"A", "R"}:
        raise ValueError(f"{source}: forbidden_arms must be ['A','R']")
    metrics = ["per", "songbench", "mulan", "allmusiccaps", "q3o"]
    if mode.get("score_metrics") != metrics:
        raise ValueError(f"{source}: score_metrics must be all five frozen metrics")
    want = {
        "planned_generation_slots": 384,
        "planned_asr_repeats": 1536,
        "planned_candidate_metric_values": 1920,
        "planned_selected_prompts": 192,
        "planned_selected_metric_values": 960,
    }
    for key, value in want.items():
        if int(mode.get(key, -1)) != value:
            raise ValueError(f"{source}: {key} must be {value}")
    if mode.get("require_all_five_metrics") is not True:
        raise ValueError(f"{source}: require_all_five_metrics must be true")
    if mode.get("forbid_new_a_jobs") is not True:
        raise ValueError(f"{source}: forbid_new_a_jobs must be true")
    if mode.get("forbid_mechanism_jobs") is not True:
        raise ValueError(f"{source}: forbid_mechanism_jobs must be true")
    v14 = {"campaign_id": "YUE2-INT8-1.4-RX7900XTX-WSL2-B", "platform": "windows11-wsl2", "require_hardware_identity": True, "require_24gb_receipts": True, "forbid_historical_scoring_merge": True}
    for k, v in v14.items():
        if mode.get(k) != v:
            raise ValueError(f"{source}: v1.4 gate {k}={mode.get(k)!r} != {v!r}")
    return mode


def ensure_mode_file(state_root: Path | None, q: Path = Q,
                     explicit: Path | None = None) -> tuple[Path, dict]:
    """Return a validated mode path.

    Resolution order: explicit argument, YUE2_CAMPAIGN_MODE_FILE, then
    ``<state_root>/campaign_mode.json``.  If the state file is absent, the
    frozen checked-in default is atomically copied there.  If any existing
    file disagrees with the frozen B-only contract this fails closed.
    """
    mode_file = explicit
    if mode_file is None and os.environ.get("YUE2_CAMPAIGN_MODE_FILE"):
        mode_file = Path(os.environ["YUE2_CAMPAIGN_MODE_FILE"])
    if mode_file is None and state_root is not None:
        mode_file = Path(state_root) / "campaign_mode.json"
    if mode_file is None:
        mode_file = DEFAULT_MODE_FILE
    mode_file = Path(mode_file)
    default_file = (q / "campaign_mode.json") if (q / "campaign_mode.json").is_file() else (q / campaign_rel() / "campaign_mode.json")
    if not mode_file.is_file() and state_root is not None:
        default_mode = validate_mode(read_json(default_file), str(default_file))
        mode_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = mode_file.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(default_mode, indent=2, sort_keys=True) + "\n")
        tmp.replace(mode_file)
    if not mode_file.is_file():
        raise FileNotFoundError(f"B-only campaign mode file missing: {mode_file}")
    mode = validate_mode(read_json(mode_file), str(mode_file))
    return mode_file, mode


def enforce_environment(mode_file: Path, state_root: Path | None = None) -> dict:
    mode = validate_mode(read_json(Path(mode_file)), str(mode_file))
    os.environ["YUE2_ARMS"] = "B"
    os.environ["YUE2_SCORE_METRICS"] = ",".join(METRICS)
    os.environ["YUE2_CAMPAIGN_MODE_FILE"] = str(Path(mode_file))
    if state_root is not None:
        os.environ["YUE2_QUAL_STATE"] = str(Path(state_root))
    return mode


def assert_arm(arm: str, context: str = "arm") -> str:
    if arm != "B":
        raise ValueError(f"B-only campaign forbids {context}={arm!r}; allowed arm is 'B'")
    return arm


def assert_slots(slots: list[dict], context: str = "slots") -> None:
    if not slots:
        raise ValueError(f"B-only campaign: empty {context}")
    bad = [s.get("slot_id") for s in slots if s.get("arm") != "B" or not str(s.get("slot_id", "")).startswith("B_")]
    if bad:
        raise ValueError(f"B-only campaign forbids non-B {context}: {bad[:8]}")


def assert_metrics(metrics) -> tuple[str, ...]:
    out = tuple(x.strip() for x in metrics if x and x.strip())
    bad = [m for m in out if m not in METRICS]
    if bad:
        raise ValueError(f"unknown score metric(s): {bad}; allowed={METRICS}")
    if len(set(out)) != len(out):
        raise ValueError(f"duplicate score metrics: {out}")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("--mode-file", type=Path, required=True)
    c.add_argument("--state-root", type=Path, default=None)
    c.add_argument("--write-env", action="store_true")
    a = ap.parse_args()
    mode = enforce_environment(a.mode_file, a.state_root)
    print(json.dumps({"ok": True, "mode_file": str(a.mode_file),
                      "arms": mode["allowed_arms"], "score_metrics": mode["score_metrics"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
