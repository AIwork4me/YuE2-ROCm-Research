# RC7.2 — Evaluator Upstream Findings (vLLM / Qwen3-ASR / Qwen3-Omni / WSB)

**Status: prepared, NOT submitted.** Each finding below is
evidence-backed on this host; nothing is submitted as a bug report
without a minimal reproducer, which is included or explicitly pending.

## 1. Qwen3-Omni HF processor: silent 30 s audio truncation (HIGH VALUE)

* **Where:** any HF `transformers` Qwen3OmniMoeProcessor call WITHOUT
  `truncation=False` — `WhisperFeatureExtractor.n_samples` is a property
  of `chunk_length` (default 30 s); the checkpoint's
  `preprocessor_config.json` sets `n_samples`/`nb_max_frames` directly
  (4,800,000 / 30,000 = 300 s) but omits `chunk_length`, so the property
  silently overrides the config to 30 s.
* **Effect:** Q3O-style audio judgement (full songs, 154–355 s) hears
  only the first 30 s. On our data this produced 13/192 false
  "no vocals" verdicts (audio demonstrably has vocals — ASR PER 0.004)
  and a −0.32 aggregate score bias.
* **Fix:** call the processor with `truncation=False` (and pad the
  waveform to a hop multiple, as vLLM does). Verified: 3,000 → 35,496
  frames on a 355 s song; scores recover to official-caliber levels.
* **Reproducer:** `scripts/rc72_q3o_rescore.py` + the frames experiment
  in `03_Q3O_ROOT_CAUSE_REPORT.md` (5-line processor call).
* **Candidate upstream targets:** transformers (config precedence
  warning when `n_samples` is set but `chunk_length` missing), WSB
  evaluator README (guidance for HF-judge re-implementations).

## 2. Qwen3-ASR: empty-transcript attractor on hard songs (MODEL BEHAVIOR + ENGINE DEPENDENCE)

* 7/384 RC7.1 candidates produce language-header + empty text 4/4
  repeats on vLLM 0.19.1 ROCm (audio has clear vocals: independent
  Qwen3-Omni 30 s probe scored the vocals 5/5; RMS/silence healthy).
* Cross-campaign persistence: wsb_085_r1 / wsb_120_r1 empty under both
  engines and both audio campaigns (RC5.1 RCA) — model-level attractor;
  wsb_120_r0 flips with the audio (transcribable on RC5.1 audio at
  0.022, empty on RC7.1 audio) — audio-content-dependent triggering.
* NOT claimed as a vLLM bug: the official 0.14.0 CUDA behavior on these
  MP3s is unmeasured (no CUDA host). Recorded as an engine/model
  boundary disclosure and an author question (paper PER pathology).

## 3. vLLM ROCm (0.19.1) platform probe workaround

* `vllm.platforms` falls through to UnspecifiedPlatform on this host
  because the amdsmi shim raises AMDSMI_STATUS_NOT_INIT after a
  successful init; the ASR runner registers RocmPlatform directly
  (disclosed in engine receipts). Potential upstream fix in the probe's
  error handling.

## 4. Not defects (checked and cleared)

* Q3O parser/aggregation: official arithmetic replayed exactly over 192
  receipts (0 errors).
* Q3O weights/prompt/template identity: byte-verified pins.
* MuLan/AllMusicCaps/SongBench paths: recomputed from raw receipts,
  values match published to 1e-6.
