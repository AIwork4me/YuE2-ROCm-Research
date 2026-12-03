# Draft upstream issue — NOT SUBMITTED (PREPARED_NOT_SUBMITTED)

**Title:** Qwen3-Omni (and any WhisperFeatureExtractor-based processor):
`preprocessor_config.json` `n_samples`/`nb_max_frames` are inert; default
processor call silently truncates audio to 30 s while the config appears to
declare 300 s

**Packages:** transformers 4.57.6 (also inspected 5.17.0), model
`Qwen/Qwen3-Omni-30B-A3B-Instruct` (revision 26291f79…)
**Component:** `models/whisper/feature_extraction_whisper.py`,
`models/qwen3_omni_moe/processing_qwen3_omni_moe.py`
**Environment:** CPU-only reproduction (Linux, python 3.12, torch 2.10);
no GPU, no dataset, no proprietary content required.

## Summary

`Qwen3OmniMoeProcessor`'s bundled `preprocessor_config.json` declares
`"n_samples": 4800000, "nb_max_frames": 30000` (300 s at 16 kHz / hop 160).
However, `WhisperFeatureExtractor.__init__` computes

```python
self.n_samples = chunk_length * sampling_rate      # chunk_length default 30
self.nb_max_frames = self.n_samples // hop_length
```

and never reads the config's `n_samples`/`nb_max_frames` fields (the model
config does not set `chunk_length`). Consequently the default call

```python
processor(text=[prompt], audio=[waveform], return_tensors="pt", padding=True)
```

truncates any audio longer than **30 s** to 30 s
(`__call__` → `self.pad(..., truncation=True, max_length=self.n_samples)`),
regardless of the 300 s the config appears to declare.

Additionally, `processing_qwen3_omni_moe.py` contains

```python
output_kwargs["audio_kwargs"]["padding"] = True  # Setting to True to avoid default truncation
```

but `padding=True` does not disable the `truncation=True` default, so the
comment is misleading and the truncation still occurs.

## Reproduction (self-contained, CPU, ~1 min)

See attached `B04_UPSTREAM_MINIMAL_REPRODUCER.py`. Requires only processor
files from `Qwen/Qwen3-Omni-30B-A3B-Instruct` (no weights). A synthetic 355 s
sine tone is processed two ways:

```
legacy   : processor(text, audio=[y])                                  (default)
corrected: pad_to_hop_length(y,160) + processor(..., truncation=False)
           + feature_attention_mask override
```

**Expected (by reading preprocessor_config.json):** audio up to 300 s is
retained. **Actual:** default call yields exactly 3,000 frames / 390
`<|audio_pad|>` placeholders / 30.0 s effective for every input ≥ 30 s
(31 s, 60 s, 180 s, 300 s, 355 s all collapse to 30.0 s); the corrected call
retains the full input (355 s → 35,500 frames / 4,615 placeholders).

## Impact

Any evaluation or application that scores long audio through the default
processor call hears only the first 30 seconds. In our benchmark use case
(WildSongBench Q3O judging of 3–6 minute songs) this silently discarded
87–92 % of each song's audio and biased multimodal quality scores downward
(see our published same-audio correction: mean score +0.336 on a 192-song
paired set, 95 % CI [+0.188, +0.460]). The failure is silent: no warning, no
error, identical API surface.

## Suggested fixes (any one would do; the first is the most precise)

1. `WhisperFeatureExtractor.__init__`: honor `n_samples`/`nb_max_frames` from
   the config when present (or accept `chunk_length` from the model config),
   so the declared 300 s limit is effective.
2. `Qwen3OmniMoeProcessor.__call__`: pass `truncation=False` by default for
   audio (the processor already renames and relies on
   `feature_attention_mask`), and correct the `padding=True` comment.
3. At minimum: emit a warning when audio longer than `n_samples` is
   truncated by the default call.

## Notes and boundaries

- vLLM's qwen3-omni path computes frames as `floor(n/hop)` (−1 for
  non-multiples) and does not apply the 30 s truncation, so the same audio
  yields materially different model inputs between the HF and vLLM stacks —
  worth documenting next to the fix.
- We are NOT claiming a ROCm/AMD-specific issue: the reproduction is pure CPU.
- We are NOT claiming all callers are affected: code that passes
  `truncation=False` explicitly (as our corrected evaluator now does) is fine.
- Licensing: the reproducer uses only synthetic waveforms and the model's
  processor config files; no dataset content is redistributed.

## Maintainer question

Is the intended contract "audio up to 300 s is supported" (then the config
fields should be honored), or "audio is truncated at 30 s unless the caller
opts out" (then the config fields should be removed and the truncation should
warn)? Either resolution removes the ambiguity that caused our silent
scoring defect.
