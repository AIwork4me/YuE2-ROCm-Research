# RC7.2 M4.0 — PER Official Protocol Research (Sources & Findings)

## 1. Official PER semantics (frozen evaluator bundle)

`configs/evaluation.json` (byte-verified, release 2026.09.09.2):

* ASR: Qwen3-ASR-1.7B, seed 0, **4 official repeats**, asr_batch_size 8,
  max_new_tokens 4096, gpu_memory_utilization 0.85, bf16,
  temperature 0.0, language: null (auto).
* Selection: "minimum PER across ASR repeats of the same audio; also
  report first-pass PER" (per-candidate), then best-of-2 across the
  two candidates per prompt (lower PER, official ordering key
  `per, edits, |Δphonemes|, candidate_index`).
* Aggregate: "sum edits / sum reference phonemes; report macro
  separately" — micro is the official headline.
* Paper reference: 8.44% (YuE2 standard setting; results.md full table).

## 2. Historical engine lineage on this host

* RC5.1 original arm: ROCm transformers ASR -> 17.77% micro (10 empty +
  112 cap-affected of 384); source-level RCA (RC5.1
  07_ASR_SOURCE_LEVEL_RCA.md): the transformers decode path enters a
  repetition/stop attractor on hard candidates; invariant to precision
  (bf16/fp16/fp32), attention (sdpa/eager), batch and device.
* RC5.1 corrected arm: vLLM 0.19.1 native Qwen3ASR on the SAME 384
  audio bytes -> **8.4488%** selected micro (the RC6.1 scoreboard
  reference), with 2/384 loopers remaining under both engines
  (wsb_085_r1, wsb_120_r1) — genuine model behavior on that audio.
* RC7.1: vLLM 0.19.1 native (source build, torch 2.10.0+rocm7.14.1) on
  fresh B3-audio -> **8.702155%** selected micro (384x4 repeats,
  uniform engine identity, all receipts audited in M2).

## 3. RC7.2 recomputation (M4.2, from raw receipts)

* Full-384 micro: **13.535146%**; macro 13.390314%.
* Selected-192 micro: **8.702155%** (recomputed by the v2 auditor and by
  the independent paired analysis — identical).
* Selected-191 (excluding prompt 120): 8.4294% (sensitivity only, not
  the official number).
* zh/en split and S/D/I decomposition: 04_PER_FULL_RECOMPUTATION.json.

## 4. Anomaly candidates (M4.3/M4.4)

Six selected-relevant failures + one per>1 candidate (see
04_PER_ANOMALY_MANIFEST.json):

* All seven have healthy audio (RMS 0.13-0.18, silence <1.3%,
  non-empty 10 s windows throughout).
* **wsb_120_r0 cross-check**: the Q3O judge (which only heard the first
  30 s) scored its vocals 5/5 — while Qwen3-ASR produced EMPTY
  transcripts in 4/4 repeats on the same MP3. The audio is intelligible
  to one Qwen3 model and empty-output for another: an
  **ASR engine failure on intelligible audio**, not missing vocals.
* All ASR failures are "language header + nothing" (language='' text='')
  — the immediate-EOS attractor, NOT the repetition-loop form.

## 5. Cross-campaign persistence (M4.8 paired analysis)

Same evaluator family (vLLM 0.19.1), two audio campaigns:

* Arm A (RC5.1 armB audio, A0 runtime): selected micro **8.4488%**
  (exactly reproduces the historical corrected-arm number).
* Arm B (RC7.1 B3 audio): selected micro **8.702155%**.
* **Audio-campaign effect: +0.2534 pp — entirely attributable to
  prompt 120** (per-prompt selected delta +0.978); the prompt-level
  paired delta 95% bootstrap CI is [-0.0132, +0.0155] (includes 0);
  excluding prompt 120 the RC7.1 audio is slightly BETTER (-0.39 pp
  mean per-prompt delta).
* Loopers under BOTH campaigns: wsb_085_r1, wsb_120_r1 (prompt-level
  pathology, engine-invariant). wsb_120_r0 transcribed fine on armB
  audio (0.022) but empty on RC7.1 audio — the open question M4.5/M4.9
  resolves (generation-trajectory effect vs engine build difference).

## 6. GEMV causal chain status (M4.9)

Unproven as a complete chain. Established so far: the RC7.1 campaign
produced different audio than RC5.1 armB on the same seeds (different
runtime), and prompt 120's r0 flipped from transcribable to
ASR-empty. The intermediate arrows (GEMV kernel numerics -> token
trajectory -> audio -> ASR attractor) are NOT yet demonstrated; the
RC7.1 report's "GEMV re-rolls the looper lottery" framing is downgraded
to a hypothesis pending the M4.5 cross-engine diagnostic.
