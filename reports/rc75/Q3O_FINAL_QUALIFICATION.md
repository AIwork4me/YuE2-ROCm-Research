# RC7.5 — Q3O Final Qualification

* Model: Qwen3-Omni-30B-A3B-Instruct @ `26291f7938…`, thinker-only BF16,
  transformers/SDPA on gfx1100, hybrid 34 GPU / 14 CPU expert layers.
* Full audio: 21,984 / 17,860 / 24,940 / 25,416 frames at 100 Hz
  (178.6–254.2 s); no 30 s truncation; finish_reason `stop` 4/4; zero invalid
  scores.
* Peak VRAM: 44.26 GiB (repeat) / 44.42 GiB max, below 47.98 GiB.
* Repeatability: `wsb_022_r0` scored **4.833333** in two independent runs,
  with identical 21,984 frames, 347 generated tokens and 44.26 GiB peak.
* Selected 4-prompt mean: **4.5833** vs official 4.6819 (−0.0986).
* Historical full-192 RC5.1 value 4.393986 used the older judge path with
  WhisperFE 30 s truncation; corrected full-length rescoring of all 192 was
  not executed in RC7.5.

Verdict: `Q3O_FULL_AUDIO_PASS_WITHIN_ROCM`; CUDA/vLLM cross-backend
equivalence `NOT_ESTABLISHED`.
