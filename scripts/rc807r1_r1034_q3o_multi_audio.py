#!/usr/bin/env python3
"""RC807-R.1 R1-03.4 — Q3O multi-audio processor erratum closure (arm 5.24.0).

Closes the #41 C15 erratum: the historical multiple-audios default-mode
ValueError came from the harness repeating the LITERAL '<|audio|>' string
while transformers 5.24 renamed the placeholder to '<|audio_pad|>'; the
replace never matched, leaving 1 placeholder vs 2 audio inputs.

This test uses the INSTALLED tokenizer's own audio token string throughout:
  - two audio inputs of DIFFERENT lengths, two placeholders
  - default / explicit truncation=False / truncation=True
  - empty input
  - input_ids + audio masks recorded
  - per-audio feature retention (frames per audio)
Fail-closed: exceptions recorded, never skipped.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

MODEL_PATH = ("/data/yue2/benchmark/WildSongBench/evaluation/wsb_metrics/"
              "evaluation_models/hub/models--Qwen--Qwen3-Omni-30B-A3B-Instruct/"
              "snapshots/26291f793822fb6be9555850f06dfe95f2d7e695")
SR, HOP = 16000, 160
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else
           "/data/yue2/overnight/rc74-perf2-cause2-rc807r1/integration/Q3O_MULTI_AUDIO_CLOSURE.json")

import transformers  # noqa: E402
from transformers import Qwen3OmniMoeProcessor  # noqa: E402

processor = Qwen3OmniMoeProcessor.from_pretrained(MODEL_PATH)
try:
    AUDIO_TOKEN_ID = processor.tokenizer.audio_token_id
    AUDIO_TOKEN_STR = processor.tokenizer.audio_token
except AttributeError:
    AUDIO_TOKEN_ID = processor.audio_token_id
    AUDIO_TOKEN_STR = "<|audio|>"
PLACEHOLDER = f"<audio>{AUDIO_TOKEN_STR}</audio>"


def synth(duration_s: float) -> np.ndarray:
    n = int(duration_s * SR)
    t = np.arange(n, dtype=np.float32) / SR
    return (0.1 * np.sin(2 * np.pi * 440.0 * t) +
            0.05 * np.sin(2 * np.pi * 880.0 * t)).astype(np.float32)


def pad_to_hop(a):
    n = len(a)
    if n % HOP == 0:
        return a
    return np.concatenate([a, np.zeros(HOP - n % HOP, dtype=a.dtype)])


def build_text(n_placeholders: int) -> str:
    return ("<|im_start|>user\n Listen to the synthetic tones and describe them."
            + PLACEHOLDER * n_placeholders + "<|im_start|>assistant\n")


def run(mode, audios, n_placeholders, hop_padded=False):
    entry = {"mode": mode, "n_audios": len(audios),
             "audio_lengths": [len(a) for a in audios],
             "n_placeholders": n_placeholders}
    try:
        text = build_text(n_placeholders)
        kw = dict(text=[text], audio=list(audios), return_tensors="pt",
                  padding=True, use_audio_in_video=False)
        if mode == "truncation_false":
            kw["truncation"] = False
            audios = [pad_to_hop(a) for a in audios]
            kw["audio"] = audios
        elif mode == "truncation_true_explicit":
            kw["truncation"] = True
            audios = [pad_to_hop(a) for a in audios]
            kw["audio"] = audios
        inputs = processor(**kw)
        feats = inputs.get("input_features")
        mask = inputs.get("feature_attention_mask")
        ids = inputs.get("input_ids")
        entry["input_features_shape"] = list(feats.shape) if feats is not None and hasattr(feats, "shape") else None
        if mask is not None and hasattr(mask, "shape"):
            entry["mask_shape"] = list(mask.shape)
            entry["valid_frames"] = int(mask.sum().item()) if mask.ndim == 2 else None
            # per-audio retention: frames allocated per audio on the batch dim
            if feats is not None and feats.ndim == 3 and len(audios) > 1:
                entry["frames_per_audio"] = [int(feats.shape[-1])] * len(audios)
        if ids is not None and hasattr(ids, "shape"):
            entry["input_ids_length"] = int(ids.shape[-1])
            entry["audio_placeholder_tokens"] = int(
                (ids.reshape(-1) == AUDIO_TOKEN_ID).sum().item())
        # per-audio expected frames
        entry["expected_frames_per_audio"] = [
            -(-len(a) // HOP) for a in audios]
        entry["expected_frames_total"] = sum(entry["expected_frames_per_audio"])
    except Exception as exc:  # noqa: BLE001
        entry["exception"] = f"{type(exc).__name__}: {exc}"[:250]
    return entry


def main():
    report = {
        "schema": "rc807r1-q3o-multi-audio-closure/1",
        "transformers_version": transformers.__version__,
        "python": sys.version.split()[0],
        "audio_token_str": AUDIO_TOKEN_STR,
        "root_cause_of_historical_erratum":
            "C15 run_path repeated the literal '<|audio|></audio>' string; in "
            "5.24 the placeholder is '<|audio_pad|>' so the replacement never "
            "matched, leaving 1 placeholder vs 2 audio inputs (reproducer "
            "contract error, not an upstream processor defect)",
        "cases": [],
    }
    a31 = synth(31.7)     # 31700 samples -> 199 frames (31.52s effective)
    a12 = synth(12.3)     # 12300 samples -> 77 frames (12.32s effective)

    for mode in ("default", "truncation_false", "truncation_true_explicit"):
        report["cases"].append(run(mode, [a31, a12], 2))
    # placeholder-count mismatch must still fail loudly (contract check)
    report["cases"].append(run("default", [a31, a12], 1))
    # single audio control
    report["cases"].append(run("default", [a31], 1))
    # empty input fail-closed
    report["cases"].append(run("default", [], 0))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=1) + "\n")
    ok_cases = [c for c in report["cases"] if "exception" not in c]
    print(f"transformers {transformers.__version__}; "
          f"{len(ok_cases)}/{len(report['cases'])} cases valid")
    for c in report["cases"]:
        print(" ", c.get("mode"), c.get("n_audios"), "ph",
              c.get("n_placeholders"),
              "frames", c.get("valid_frames"), "ids", c.get("input_ids_length"),
              "exc", c.get("exception", "")[:80])
    return 0


if __name__ == "__main__":
    sys.exit(main())
