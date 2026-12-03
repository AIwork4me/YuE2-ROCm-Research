#!/usr/bin/env python3
"""RC7.3-C.1 C15 — Qwen3-Omni processor current-version runtime regression.

Runs the B04 boundary matrix against the ACTUAL installed transformers of the
interpreting venv (arm identity = that venv), using the frozen WSB-pinned
Qwen3-Omni processor snapshot. Synthetic waveforms only — no lyrics, no GPU.

Arms (executed one per venv):
  L  4.57.6  (per-asr-vllm)     — historical defective default
  M  5.17.0  (yue2-gfx1100)     — pre-5.23.0 source already sets truncation=False
  C  5.24.0  (/opt/venv)        — current version

Cases: 1/29/30/31/60/180/300/355 s, hop boundaries (30 s ± 1 sample,
exact multiple), empty input, 48 kHz passed as 16 kHz, multiple audios,
explicit truncation=True opt-in vs default vs truncation=False.

Records: valid frames, effective audio seconds, truncation flag,
audio placeholder tokens, input_ids length, feature shapes, exceptions
(fail-closed: recorded, never silently skipped).
"""
import json
import platform
import sys
import time
import tracemalloc
from pathlib import Path

import numpy as np
import torch

MODEL_PATH = ("/data/yue2/benchmark/WildSongBench/evaluation/wsb_metrics/"
              "evaluation_models/hub/models--Qwen--Qwen3-Omni-30B-A3B-Instruct/"
              "snapshots/26291f793822fb6be9555850f06dfe95f2d7e695")
SR = 16000
HOP = 160
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "c15_out.json")

import transformers  # noqa: E402
from transformers import Qwen3OmniMoeProcessor  # noqa: E402

ARM = {"4.57.6": "L_legacy", "5.17.0": "M_mid", "5.24.0": "C_current"}.get(
    transformers.__version__, f"V_{transformers.__version__}")

processor = Qwen3OmniMoeProcessor.from_pretrained(MODEL_PATH)
try:
    AUDIO_TOKEN_ID = processor.tokenizer.audio_token_id
except AttributeError:
    AUDIO_TOKEN_ID = processor.audio_token_id
try:
    AUDIO_TOKEN_STR = processor.tokenizer.audio_token
except AttributeError:
    AUDIO_TOKEN_STR = "<|audio|>"
# transformers 5.24 renamed the placeholder string <|audio|> -> <|audio_pad|>;
# use the installed tokenizer's own token string so each arm tests itself.
PROMPT = ("<|im_start|>user\n Listen to the synthetic tone and describe it."
          f"<audio>{AUDIO_TOKEN_STR}</audio><|im_start|>assistant\n")
fe = processor.feature_extractor
fe_info = {
    "n_samples": getattr(fe, "n_samples", None),
    "nb_max_frames": getattr(fe, "nb_max_frames", None),
    "chunk_length": getattr(fe, "chunk_length", None),
    "hop_length": getattr(fe, "hop_length", None),
    "maybe_sampling_rate": getattr(fe, "sampling_rate", None),
}


def synth(duration_s: float, sr: int = SR) -> np.ndarray:
    n = int(duration_s * sr)
    t = np.arange(n, dtype=np.float32) / sr
    return (0.1 * np.sin(2 * np.pi * 440.0 * t) +
            0.05 * np.sin(2 * np.pi * 880.0 * t)).astype(np.float32)


def pad_to_hop_length(audio, hop: int):
    n = len(audio)
    if n % hop == 0:
        return audio
    return np.concatenate([audio, np.zeros(hop - n % hop, dtype=audio.dtype)])


def summarize(entry, inputs, y_len_padded):
    feats = inputs.get("input_features")
    mask = inputs.get("feature_attention_mask")
    ids = inputs.get("input_ids")
    if feats is not None and hasattr(feats, "shape"):
        entry["input_features_shape"] = list(feats.shape)
    if mask is not None and hasattr(mask, "shape"):
        entry["feature_attention_mask_shape"] = list(mask.shape)
        entry["valid_frames"] = int(mask.sum().item())
        effective = entry["valid_frames"] * HOP / SR
        entry["effective_audio_seconds"] = round(effective, 2)
        entry["truncated"] = bool(entry["valid_frames"] * HOP < y_len_padded)
    else:
        entry["valid_frames"] = None
        entry["truncated"] = None
    if ids is not None and hasattr(ids, "shape"):
        entry["input_ids_length"] = int(ids.shape[-1])
        entry["audio_placeholder_tokens"] = int(
            (ids.reshape(-1) == AUDIO_TOKEN_ID).sum().item())
        entry["frames_per_placeholder"] = round(
            (entry["valid_frames"] or 0) /
            max(entry.get("audio_placeholder_tokens") or 1, 1), 2)
    return entry


def run_path(mode, y, multi=None, sr_note=None):
    entry = {"mode": mode}
    tracemalloc.start()
    t0 = time.time()
    try:
        if mode == "default":
            audios = [y] if multi is None else multi
            text = PROMPT if multi is None else PROMPT.replace(
                "<audio><|audio|></audio>",
                "<audio><|audio|></audio>" * len(audios))
            inputs = processor(text=[text], audio=audios,
                               return_tensors="pt", padding=True,
                               use_audio_in_video=False)
            y_len = len(y) if multi is None else len(multi[0])
        elif mode == "truncation_false":
            y2 = pad_to_hop_length(y, HOP)
            inputs = processor(text=[PROMPT], audio=[y2],
                               return_tensors="pt", padding=True,
                               use_audio_in_video=False, truncation=False)
            y_len = len(y2)
            entry["padded_length"] = int(len(y2))
        elif mode == "truncation_true_explicit":
            y2 = pad_to_hop_length(y, HOP)
            inputs = processor(text=[PROMPT], audio=[y2],
                               return_tensors="pt", padding=True,
                               use_audio_in_video=False, truncation=True)
            y_len = len(y2)
            entry["padded_length"] = int(len(y2))
        dt = time.time() - t0
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        entry["seconds"] = round(dt, 2)
        entry["peak_tracemalloc_mb"] = round(peak / 1e6, 1)
        summarize(entry, inputs, y_len)
    except Exception as exc:  # noqa: BLE001
        tracemalloc.stop()
        entry["exception"] = f"{type(exc).__name__}: {exc}"
    return entry


def run_case(tag, y, multi=None, sr_note=None):
    rec = {"case": tag,
           "original_duration_s": round(len(y) / SR, 3) if len(y) else 0.0,
           "original_length": int(len(y)),
           "sampling_rate_note": sr_note}
    rec["default"] = run_path("default", y, multi, sr_note)
    rec["truncation_false"] = run_path("truncation_false", y, multi, sr_note)
    rec["truncation_true_explicit"] = run_path(
        "truncation_true_explicit", y, multi, sr_note)
    return rec


cases = []
for d in (1, 29, 30, 31, 60, 180, 300, 355):
    cases.append(run_case(f"duration_{d}s", synth(d)))
base = 30 * SR
for tag, n in (("hop_exact_multiple", base),
               ("hop_one_below", base - 1),
               ("hop_one_above", base + 1)):
    y = synth(n / SR)
    cases.append(run_case(tag, y[:n]))
cases.append(run_case("empty_input", np.zeros(0, dtype=np.float32)))
y48 = synth(10.0, sr=48000)
cases.append(run_case(
    "unsupported_rate_48k_passed_as_16k", y48,
    sr_note="48kHz waveform handed over as raw samples (wrong rate)"))
cases.append(run_case(
    "multiple_audios_2x30s", synth(30.0),
    multi=[synth(30.0), synth(30.0)],
    sr_note="two 30s audios in one conversation"))

out = {
    "schema": "rc73c1/c15_processor_boundary_matrix/1",
    "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "arm": ARM,
    "transformers_version": transformers.__version__,
    "python": platform.python_version(),
    "torch": torch.__version__,
    "processor_snapshot": "26291f793822fb6be9555850f06dfe95f2d7e695",
    "model_path": MODEL_PATH,
    "feature_extractor": fe_info,
    "audio_token_id": AUDIO_TOKEN_ID,
    "cases": cases,
}
OUT.write_text(json.dumps(out, indent=1))
print(f"[c15] arm={ARM} transformers={transformers.__version__} "
      f"cases={len(cases)} -> {OUT}")
for c in cases:
    d = c["default"]
    print(f"  {c['case']:38s} valid_frames={d.get('valid_frames')} "
          f"eff_s={d.get('effective_audio_seconds')} "
          f"trunc={d.get('truncated')} exc={d.get('exception') is not None}")
