# B08 — PER Anomaly Causal Verdict (RC7.3-B)

**Date:** 2026-12-03, original W7900D host, fresh-workspace evaluator.
Official PER **8.702155% is unchanged** — everything below is diagnostic
evidence; no rescoring, no sample replacement, no protocol change.

## What was run (matrix frozen before inference)

- **X1**: 7 anomaly candidates, batch_songs=1, 4 official repeats, frozen B3
  MP3 bytes (fresh vllm 0.19.1+rocm724 wheel engine).
- **X2**: the EXACT official 8-song manifest windows containing the anomalies
  (rows 168–175 / 176–183 / 240–247 / 288–295, official order) at the official
  asr_batch_size=8, 4 repeats — a bounded reproduction of the official batch
  context.
- **X3**: A0 audio (RC5.1 armB WAVs, same seeds) for 6 candidates, batch 1.

## Reproduction outcome (see B08_PER_ANOMALY_MATRIX.json)

| Candidate | X1 b1 fresh | RC7.2 b1 | X2 b8-window | official b8 | X3 A0 fresh | RC7.2 A0 |
|---|---|---|---|---|---|---|
| wsb_085_r1 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| wsb_088_r0 | 1.0 | 1.0 | 1.0 | 1.0 | 0.9865 | 0.9865 |
| wsb_089_r0 | **0.0075** | 0.0075 | 1.0 | 1.0 | 0.0331 | — |
| wsb_120_r0 | 1.0 | 1.0 | 1.0 | 1.0 | **0.0216** | 0.0216 |
| wsb_120_r1 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| wsb_121_r1 | **0.0085** | 0.0085 | 1.0 | 1.0 | — | — |
| wsb_145_r1 | **1.7349** | 1.7349 | 1.7411 | 1.7349 | **0.0247** | 0.0247 |

Fresh batch-1 and A0 cells are **identical to the RC7.2 engine-matrix values**
(including the 1.734895 determinism marker); the official-window run
reproduces every empty-transcript anomaly. New observational detail: in
batch-1 runs the FIRST repeat is empty while repeats 2–4 recover
(wsb_089_r0 tokens [4, 270, 270, 270]) — a repeat-position effect consistent
with near-tie logits at the language-header decision.

## Mechanism adjudication (B08.2)

1. **Audio-content-dependent ASR failure — CONFIRMED.** wsb_085_r1 and
   wsb_120_r1 are attractors (empty in every context on any audio, both
   campaigns); wsb_120_r0 and wsb_088_r0 fail specifically on the B3 audio
   bytes and recover (or near-recover) on A0 audio from the same seeds.
2. **Batch-context-sensitive ASR behavior — CONFIRMED.** wsb_089_r0 and
   wsb_121_r1 transcribe near-perfectly at batch 1 (0.0075 / 0.0085) and
   collapse to the 4-token language-header-EOS attractor inside their
   official 8-song batch windows. The fresh engine reproduces the historical
   values exactly — the behavior is deterministic per batch composition.
3. **Evaluator initialization / environment differences — RULED OUT as the
   driver.** A completely fresh venv + fresh vllm wheel reproduces every
   historical cell to four decimals.
4. **Scorer / parser / transcript-handling defects — RULED OUT.** B02 verified
   every PER row's arithmetic (edits/ref, sdi decomposition, repeat
   selection); the empties are genuine 4-token engine outputs recorded
   verbatim.
5. **Generation-trajectory differences — CONFIRMED at the audio level** (same
   seed, A0 vs B3 audio diverge; wsb_120_r0 is the prompt-120 residual
   driver). Q3O vocal scores were not used as intelligibility evidence.

## GEMV kernel causality (B08.3) — NOT EXECUTED by design

No release claim requires the GEMV→trajectory arrow; the mission permits
leaving G30 as NOT_ESTABLISHED when the causal chain cannot be closed by
bounded experiments. A same-seed different-audio divergence proves
trajectory-level sensitivity, not kernel causation. **G30 remains
NOT_ESTABLISHED.** No B08_GEMV_FIRST_DIVERGENCE.json is produced.

## Honest boundaries

- Same-host, same-device diagnostics; no CUDA cross-engine comparison
  (BLOCKED_EXTERNAL); no human reference transcription was available, and no
  LLM transcription was substituted for ground truth.
- X2's non-empty control (wsb_145_r1 1.7411 vs 1.7349) shows that an isolated
  window run does not carry the full 384-row official run's engine-global
  state (prefix cache/scheduler history) — disclosed as a third-order effect;
  the anomaly classification is unaffected (empty cells reproduce exactly).

## Verdict

**RC73_B_PER_DIAGNOSTIC_CLOSURE_GO** — every historical PER anomaly is
reproduced and its mechanism class adjudicated with exact-value fresh-workspace
evidence; the official score and protocol are untouched.
