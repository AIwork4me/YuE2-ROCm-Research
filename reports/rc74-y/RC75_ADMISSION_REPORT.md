# RC7.5 Admission Report

**Verdict: `RC75_ADMISSION_NOT_GRANTED_MULTIPLE_BLOCKERS`.**

RC7.5 admission here would only mean eligibility to start the 768-song full
campaign; it is not a product-quality release.

## Passed gates

MODEL_IDENTITY; DATASET_IDENTITY; EVALUATOR_RECOVERY; EVALUATOR_EQUIVALENCE
(declared ROCm scope); FIVE_METRIC_COMPLETENESS 5/5; FRESH_PILOT_GENERATION
16/16; B4_SAFE_NUMERICAL (bitwise); SAMPLE_PRESERVATION 8/8; NATURAL_DUAL_EOS
16/16; OFFICIAL_QUALITY_PILOT chain; HTTP_E2E_PERFORMANCE 0.978 RTF (1.022x);
PRODUCTION_WORKER_INTEGRATION; PERSISTENT_RAW_EVIDENCE.

## Blocking gates

* EXTENDED_SOAK (100 requests) — NOT_RUN.
* CANCELLATION_TIMEOUT — NOT_RUN.
* SECOND_HOST_REPRODUCTION — SECOND_HOST_NOT_RUN.
* INDEPENDENT_REVIEW — internal four-role only; external review absent.
* EVALUATOR cross-backend equivalence (CUDA vLLM PER/Q3O) — not proven.
* Absolute quality: MuLan 0.3853 vs 0.5068, AllMusicCaps 0.3459 vs 0.4054,
  PER 22.67% vs 8.44% (same-prompt official 14.32%).
* Full 192-prompt campaign not run (by design; requires owner approval).

## What is strong enough to proceed

B4-Safe is numerically identical to B3 on real weights and on fresh full songs;
it achieves 1.022x realtime on the pilot and does not harm any measured metric.
Q3O and SongBench are close to or above the paper reference on the pilot. The
remaining quality gaps are evaluator-backend/runtime/sample-composition issues,
not the three B4-Safe optimizations.

## Required to grant admission

1. 12/12 basic soak (this round) and staged 100-request soak.
2. Cancellation/timeout matrix at AR/NAR/VAE with resource recovery.
3. Independent external review sign-off.
4. CUDA/vLLM same-audio PER and Q3O comparison on an NVIDIA host.
5. A 20-40 prompt quality bridge (or full RC7.5) demonstrating that MuLan/AMC/PER
   gaps are not a ROCm evaluator regression.
6. Persistent 250-400 GB evidence budget and licensed dataset confirmation.
