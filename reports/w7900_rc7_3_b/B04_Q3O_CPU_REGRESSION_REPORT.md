# B04 — Q3O Full-Audio CPU Processor Regression Report (RC7.3-B)

**Date:** 2026-12-03, original W7900 host, CPU-only (no GPU inference in B04)
**Environment:** the ACTUAL source-pinned evaluator stack — WSB official metrics
venv (`…/wsb_metrics/.venvs/metrics`): transformers **4.57.6**,
torch 2.10.0+rocm7.14.1, qwen_omni_utils 0.0.9; processor
`Qwen3OmniMoeProcessor` loaded from the pinned in-bundle snapshot
`Qwen/Qwen3-Omni-30B-A3B-Instruct @ 26291f793822fb6be9555850f06dfe95f2d7e695`
(processor files only; no model weights needed on CPU).

## 1. Verified correction semantics (B04.1/B04.2 matrix)

Full matrix: `B04_PROCESSOR_BOUNDARY_MATRIX.json`. Synthetic sine tones only
(no lyrics). Both paths driven exactly as the historical evaluator drives them
(`rc5_q3o_judge._generate_text` legacy; `rc72_q3o_rescore.patched_generate_text`
corrected, via real chat template + `process_mm_info`).

| Input | legacy frames / placeholders / effective | corrected frames / placeholders / effective |
|---|---|---|
| 1 s | 100 / 13 / 1.0 s | 100 / 13 / 1.0 s |
| 29 s | 2900 / 377 / 29.0 s | 2900 / 377 / 29.0 s |
| 30 s | 3000 / 390 / 30.0 s | 3000 / 390 / 30.0 s |
| **31 s** | **3000 / 390 / 30.0 s (TRUNCATED)** | 3100 / 403 / 31.0 s |
| 60 s | 3000 / 390 / 30.0 s (TRUNCATED) | 6000 / 780 / 60.0 s |
| 180 s | 3000 / 390 / 30.0 s (TRUNCATED) | 18000 / 2340 / 180.0 s |
| 300 s | 3000 / 390 / 30.0 s (TRUNCATED) | 30000 / 3900 / 300.0 s |
| 355 s | 3000 / 390 / 30.0 s (TRUNCATED) | 35500 / 4615 / 355.0 s |

- **Short-input compatibility (≤30 s): byte-identical behavior** — legacy and
  corrected produce the same frames, masks, placeholders, and input_ids.
- **Legacy long-input truncation: confirmed for every input > 30 s** — always
  exactly 3000 frames / 390 placeholders / 30.0 s, which reproduces the RC7.2
  measurement on wsb_112_r1 (355.0 s → "3000 frames / 390 audio") to the digit.
- **Hop-boundary behavior**: exact multiple → equal; one sample below → legacy
  2999 frames (the FE drops the incomplete last frame), corrected pads to a
  multiple of 160 → 3000; one above → legacy truncates, corrected pads to
  480160 → 3001.
- **Placeholder ratio:** 390 placeholders per 3000 frames (7.69 frames per
  `<|audio_pad|>` token, id 151675) — audio-tower downsampling, consistent
  across all durations.
- **Empty input:** both paths raise `RuntimeError` in the STFT (fail-closed;
  no silent empty scoring).
- **Unsupported sampling rate (48 kHz waveform handed over raw):** the
  processor neither resamples nor errors — it silently interprets the array at
  the FE's 16 kHz. The historical evaluator is safe (it decodes via librosa at
  16 kHz), but this is a fail-open hazard for raw-array callers — documented,
  not fixed here (an evaluator-adapter concern, not an upstream defect).
- **Multiple audio inputs:** supported by the processor (per-audio rows in
  `input_features`/`feature_attention_mask`, placeholders consumed in order);
  legacy and corrected equivalent after per-audio hop-padding.
- **Context limit:** the processor itself has NO context guard. Corrected-path
  probe: 600 s → 7,826 input ids; 2400 s → 31,226 ids — the 32,768
  `max_model_len` of the WSB Q3O config would only be exceeded around ~2,500 s.
  All historical WSB songs (≤ 355 s) are far inside the limit; the evaluator
  additionally enforces `finish_reason == 'length'` fail-closed. No silent
  over-contract acceptance exists for this campaign's data.

## 2. Source-level root cause (upstream semantics, verified in 4.57.6)

1. `transformers/models/whisper/feature_extraction_whisper.py::__init__`
   computes `n_samples = chunk_length * sampling_rate` and
   `nb_max_frames = n_samples // hop_length`. The Qwen3-Omni
   `preprocessor_config.json` contains **`n_samples: 4800000` and
   `nb_max_frames: 30000` (300 s)** but does NOT set `chunk_length`, and
   `__init__` never reads `n_samples`/`nb_max_frames` from the config —
   **those config fields are inert**. Effective default: `chunk_length=30`
   → `n_samples=480,000`.
2. `WhisperFeatureExtractor.__call__` defaults `truncation=True` and uses
   `max_length = max_length or self.n_samples` → **any audio longer than 30 s
   is truncated to 30 s by the default processor call**.
3. `qwen3_omni_moe/processing_qwen3_omni_moe.py` sets
   `audio_kwargs["padding"] = True` with the comment *"Setting to True to
   avoid default truncation"* — but `padding=True` does not disable the
   `truncation=True` default; the empirical matrix above is the disproof.
4. `feature_attention_mask` is derived from the padded sample-level mask
   (`[:, ::hop_length]`); after hop-padding it equals the vLLM frame count
   exactly; without hop-padding the FE mask is `floor(n/hop)` while vLLM's
   `qwen3_omni_moe_thinker` semantics use `floor(n/hop)-1` — hence the RC7.2
   adapter's two-part fix (hop-pad + authoritative mask override) is both
   necessary and sufficient for vLLM parity (probe in the matrix JSON).

**Classification:** upstream configuration/implementation ambiguity, not a
ROCm defect, and not purely a local-adapter defect. The local evaluator
adapter was fixed in RC7.2 (identity `fb0dc1c4…`, audio contract
"pad_to_hop_length(160) + truncation=False + feature_attention_mask override");
the residual upstream issue is the inert `n_samples`/`nb_max_frames` config
fields plus the misleading `padding=True` comment, which together make the
default call truncate at 30 s while the config appears to declare 300 s.

## 3. Maintainer-quality reproducer

`B04_UPSTREAM_MINIMAL_REPRODUCER.py` — CPU-only, no lyrics, no GPU, no model
weights (processor files only), exact pinned versions, expected-vs-actual
assertions, exit 0 on reproduction. Verified on this host inside the official
metrics venv: **REPRODUCED — legacy 3000/390/30.0 s vs corrected
35500/4615/355.0 s.** Upstream issue draft: `B04_EVALUATOR_ISSUE_DRAFT_EN.md`.

## 4. Regression tests

`tests/test_rc73_q3o_processor_boundary.py` (skips automatically when the
pinned model snapshot or transformers is unavailable, e.g. CI runners);
executed for evidence with the metrics venv on this host (see matrix JSON).

## 5. Verdict

- RC73_B_Q3O_PROCESSOR_REGRESSION predicate: **GO** — the corrected path's
  frame/mask/placeholder semantics are verified end-to-end on the actual
  pinned processor, the legacy 30 s truncation is reproduced and root-caused
  at transformers source level, boundary and failure behaviors are
  characterized, and a standalone reproducer exists.
- No defect was found in the corrected adapter itself; no new adapter
  revision is warranted by this regression. Historical RC7.2 scoring is
  untouched by B04 (CPU-only inspection; zero inference on frozen audio).
