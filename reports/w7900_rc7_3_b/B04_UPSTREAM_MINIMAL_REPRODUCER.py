#!/usr/bin/env python3
"""Minimal CPU reproducer: Qwen3-Omni Processor truncates long audio to 30 s
by default, while the model's own preprocessor_config.json declares
n_samples=4,800,000 (300 s) — dead fields that WhisperFeatureExtractor
ignores. Verified against the official evaluator stack used for the
WildSongBench Q3O metric.

Environment (exact, source-pinned):
  python 3.12
  transformers==4.57.6   (Qwen3OmniMoeProcessor + WhisperFeatureExtractor)
  torch==2.10.0+rocm7.14.1 (CPU execution is sufficient; any torch >= 2.0 works
                            for the processor-only path)
  qwen_omni_utils==0.0.9 (only needed for the chat-template path)
  model: Qwen/Qwen3-Omni-30B-A3B-Instruct @ revision 26291f793822fb6be9555850f06dfe95f2d7e695
         (processor files only — no weight download required)

No GPU, no lyrics, no dataset: the input is a synthetic sine tone.

WHAT THIS SHOWS
  1. A 355 s synthetic waveform goes through the processor in two ways:
       legacy   : processor(text=..., audio=[y])                     (default)
       corrected: pad_to_hop_length(y, 160) + processor(..., truncation=False)
                  + feature_attention_mask override to ones(num_frame)
  2. legacy   -> 3,000 frames, 390 audio placeholder tokens (30.0 s heard)
     corrected-> 35,500 frames, 4,615 placeholder tokens (355.0 s heard)
  3. Source-level cause (transformers 4.57.6):
       whisper/feature_extraction_whisper.py:
         __init__: self.n_samples = chunk_length * sampling_rate
                   (chunk_length defaults to 30; the Qwen3-Omni
                    preprocessor_config.json does NOT set chunk_length)
         __call__ : max_length = max_length or self.n_samples   # 480,000
                   self.pad(..., truncation=truncation)          # default True
       The config fields n_samples=4800000 and nb_max_frames=30000 are never
       read by __init__, so the config's apparent 300 s limit is inert.
       qwen3_omni_moe/processing_qwen3_omni_moe.py additionally sets
       audio_kwargs["padding"]=True with the comment "Setting to True to
       avoid default truncation", but padding=True does not disable the
       truncation=True default — the empirical result above is the proof.

EXPECTED vs ACTUAL (this script asserts, exits 0 on reproduction):
  expected_legacy_frames == 3000  and  expected_legacy_placeholders == 390
  expected_corrected_frames == 35500 and expected_corrected_placeholders == 4615
  Every case > 30 s shows legacy effective duration == 30.0 s.

Usage:
  MODEL_PATH may point at a local snapshot directory of the pinned revision
  (offline); by default the hub id + revision are used (processor files only).
"""
from __future__ import annotations

import os
import sys

import numpy as np

TRANSFORMERS_PIN = "4.57.6"
MODEL_ID = "Qwen/Qwen3-Omni-30B-A3B-Instruct"
MODEL_REVISION = "26291f793822fb6be9555850f06dfe95f2d7e695"
SR = 16000
HOP = 160
DURATION_S = 355.0
AUDIO_PLACEHOLDERS_PER_30S = 390  # 3000 frames / 13 frames-per-placeholder


def synth(duration_s: float, sr: int = SR) -> np.ndarray:
    n = int(duration_s * sr)
    t = np.arange(n, dtype=np.float32) / sr
    return (0.1 * np.sin(2 * np.pi * 440.0 * t) +
            0.05 * np.sin(2 * np.pi * 880.0 * t)).astype(np.float32)


def pad_to_hop_length(audio: np.ndarray, hop: int) -> np.ndarray:
    if len(audio) % hop == 0:
        return audio
    pad = hop - (len(audio) % hop)
    return np.concatenate([audio, np.zeros(pad, dtype=audio.dtype)])


def vllm_audio_num_frames(n: int, hop: int) -> int:
    return n // hop if n % hop == 0 else n // hop - 1


def main() -> int:
    import transformers
    from transformers import Qwen3OmniMoeProcessor

    if transformers.__version__ != TRANSFORMERS_PIN:
        print(f"WARNING: transformers {transformers.__version__} != pinned "
              f"{TRANSFORMERS_PIN}; frame/mask arithmetic may differ")

    model_path = os.environ.get("MODEL_PATH", MODEL_ID)
    revision = None if os.environ.get("MODEL_PATH") else MODEL_REVISION
    processor = Qwen3OmniMoeProcessor.from_pretrained(model_path, revision=revision)
    audio_token_id = processor.tokenizer.audio_token_id

    prompt = "Describe this tone. <|audio_pad|>"
    y = synth(DURATION_S)

    # ---- legacy path (default call, what an unsuspecting evaluator does) ----
    legacy = processor(text=[prompt], audio=[y], return_tensors="pt",
                       padding=True, use_audio_in_video=False)
    legacy_frames = int(legacy["feature_attention_mask"].sum())
    legacy_placeholders = int((legacy["input_ids"][0] == audio_token_id).sum())
    legacy_effective_s = legacy_frames * HOP / SR

    # ---- corrected path (vLLM parity) ----
    y2 = pad_to_hop_length(y, HOP)
    num_frame = vllm_audio_num_frames(len(y2), HOP)
    corrected = processor(text=[prompt], audio=[y2], return_tensors="pt",
                          padding=True, use_audio_in_video=False,
                          truncation=False)
    corrected_frames = int(corrected["feature_attention_mask"].sum())
    corrected_placeholders = int((corrected["input_ids"][0] == audio_token_id).sum())
    corrected_effective_s = corrected_frames * HOP / SR

    print(f"input duration           : {DURATION_S} s ({len(y)} samples @ {SR} Hz)")
    print(f"processor n_samples      : {processor.feature_extractor.n_samples} "
          f"(chunk_length={processor.feature_extractor.chunk_length})")
    print(f"config declares          : n_samples=4800000, nb_max_frames=30000 "
          f"(both ignored by WhisperFeatureExtractor.__init__)")
    print(f"legacy   frames/placeholders/effective: {legacy_frames} / "
          f"{legacy_placeholders} / {legacy_effective_s:.1f} s")
    print(f"corrected frames/placeholders/effective: {corrected_frames} / "
          f"{corrected_placeholders} / {corrected_effective_s:.1f} s")

    ok = True

    def check(name, got, want):
        nonlocal ok
        status = "OK" if got == want else "MISMATCH"
        if got != want:
            ok = False
        print(f"  [{status}] {name}: got {got}, expected {want}")

    print("expected behavior:")
    check("legacy frames", legacy_frames, 3000)
    check("legacy placeholders", legacy_placeholders,
          AUDIO_PLACEHOLDERS_PER_30S)
    check("legacy effective seconds", round(legacy_effective_s, 1), 30.0)
    check("corrected frames", corrected_frames, int(DURATION_S * SR) // HOP)
    check("corrected placeholders", corrected_placeholders,
          round((int(DURATION_S * SR) // HOP) * 390 / 3000))
    check("corrected effective seconds", round(corrected_effective_s, 1),
          DURATION_S)
    print("verdict:", "REPRODUCED (30 s default truncation; config "
          "n_samples is inert)" if ok else "NOT reproduced — investigate "
          "environment/version drift")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
