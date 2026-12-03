"""RC7.3-B B04 — Qwen3-Omni processor boundary regression tests.

Executed inside the WSB official metrics venv (transformers 4.57.6 pinned)
against the in-bundle pinned model snapshot. Skips automatically when the
pinned snapshot or transformers is unavailable (e.g. public CI runners),
so the public test battery stays green without the private evaluator assets.

Synthetic sine tones only — no lyrics, no dataset, no GPU.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

MODEL_PATH = ("/data/yue2/benchmark/WildSongBench/evaluation/wsb_metrics/"
              "evaluation_models/hub/models--Qwen--Qwen3-Omni-30B-A3B-Instruct/"
              "snapshots/26291f793822fb6be9555850f06dfe95f2d7e695")
SR = 16000
HOP = 160
PROMPT = "Describe this tone. <|audio_pad|>"

transformers = pytest.importorskip("transformers", reason="no transformers")
if transformers.__version__ != "4.57.6":
    pytest.skip(f"transformers {transformers.__version__} != pinned 4.57.6",
                allow_module_level=True)
if not Path(MODEL_PATH).is_dir():
    pytest.skip("pinned Qwen3-Omni processor snapshot not present",
                allow_module_level=True)

import numpy as np  # noqa: E402
from transformers import Qwen3OmniMoeProcessor  # noqa: E402

processor = Qwen3OmniMoeProcessor.from_pretrained(MODEL_PATH)
AUDIO_TOKEN_ID = processor.tokenizer.audio_token_id


def synth(duration_s, sr=SR):
    n = int(duration_s * sr)
    t = np.arange(n, dtype=np.float32) / sr
    return (0.1 * np.sin(2 * np.pi * 440 * t) +
            0.05 * np.sin(2 * np.pi * 880 * t)).astype(np.float32)


def pad_to_hop_length(y, hop=HOP):
    if len(y) % hop == 0:
        return y
    pad = hop - (len(y) % hop)
    return np.concatenate([y, np.zeros(pad, dtype=y.dtype)])


def legacy(y):
    return processor(text=[PROMPT], audio=[y], return_tensors="pt",
                     padding=True, use_audio_in_video=False)


def corrected(y):
    import torch
    y2 = pad_to_hop_length(y)
    num_frame = len(y2) // HOP
    inputs = processor(text=[PROMPT], audio=[y2], return_tensors="pt",
                       padding=True, use_audio_in_video=False,
                       truncation=False)
    inputs["feature_attention_mask"] = torch.ones((1, num_frame), dtype=torch.int32)
    return inputs


def frames_of(inputs):
    return int(inputs["feature_attention_mask"].sum())


def placeholders_of(inputs):
    return int((inputs["input_ids"][0] == AUDIO_TOKEN_ID).sum())


def test_processor_effective_truncation_limit_is_30s():
    assert processor.feature_extractor.n_samples == 480000
    assert processor.feature_extractor.chunk_length == 30
    cfg = json.loads((Path(MODEL_PATH) / "preprocessor_config.json").read_text())
    assert cfg["n_samples"] == 4800000  # declared 300 s ...
    # ... but inert: effective limit remains 30 s (config fields not read)


def test_short_audio_legacy_and_corrected_identical():
    for d in (1.0, 29.0, 30.0):
        y = synth(d)
        assert frames_of(legacy(y)) == frames_of(corrected(y))
        assert placeholders_of(legacy(y)) == placeholders_of(corrected(y))


@pytest.mark.parametrize("d", [31.0, 60.0, 180.0, 300.0, 355.0])
def test_legacy_truncates_long_audio_to_30s(d):
    y = synth(d)
    out = legacy(y)
    assert frames_of(out) == 3000
    assert placeholders_of(out) == 390
    assert frames_of(out) * HOP / SR == 30.0


@pytest.mark.parametrize("d", [31.0, 60.0, 180.0, 300.0, 355.0])
def test_corrected_retains_full_audio(d):
    y = synth(d)
    out = corrected(y)
    want_frames = int(d * SR) // HOP
    assert frames_of(out) == want_frames
    assert placeholders_of(out) == round(want_frames * 390 / 3000)
    assert abs(frames_of(out) * HOP / SR - d) < 0.01


def test_hop_boundary_padding_semantics():
    y = synth(30.0)[:479999]
    out = corrected(y)
    assert frames_of(out) == 3000  # padded to 480000 samples
    legacy_out = legacy(y)
    assert frames_of(legacy_out) == 2999  # FE drops incomplete last frame


def test_empty_audio_fails_closed():
    with pytest.raises(RuntimeError):
        legacy(np.zeros(0, dtype=np.float32))
    with pytest.raises(RuntimeError):
        corrected(np.zeros(0, dtype=np.float32))


def test_placeholder_ratio_is_stable():
    y = synth(30.0)
    out = legacy(y)
    assert frames_of(out) / placeholders_of(out) == 3000 / 390
