# RC7.2 M4 — PER Root Cause Report (Deep RCA)

## 1. The question

Paper PER = 8.44%; RC6.1 = 8.448788%; RC7.1 = 8.702155% (residual
+0.262 pp vs paper). Six empty-transcript candidates + one per>1 in the
RC7.1 campaign. Why?

## 2. Root cause matrix

| Hypothesis | Experiment | Observed | Verdict |
|---|---|---|---|
| PH13 official selection rule mismatch | v2 audit re-derivation | 192/192 winners match official key | REFUTED |
| PH14 phoneme normalization/scorer difference | arithmetic replay of 384 rows | edits/ref exact, S/D/I consistent, full micro 13.535146% recomputed | REFUTED |
| PH01 audio lacks vocals | audio sanity + Q3O cross-check | RMS healthy; **wsb_120_r0 scored vocal 5/5 by the 30 s Q3O judge while ASR is empty 4/4** | REFUTED (for the audio) → ASR_FAILURE_ON_INTELLIGIBLE_AUDIO |
| PH09 repetition loop (transformers-era) | transcript inspection | all six are language-header-then-EMPTY (4/4), not loops; vLLM engine | REFUTED (different attractor than RC5.1 transformers) |
| PH02/PH06 encoding/resampling/chunking differences | same bytes re-run (batch1) + manifest hashes | identical audio sha; core failures reproduce exactly | REFUTED |
| PH03 vLLM source-build vs historical wheel | same-build re-run on same MP3s | failures reproduce EXACTLY (145: 1.734895 == 1.734895) | engine deterministic; NOT flaky-build behavior |
| PH07 batch/padding sensitivity | batch 8 (official) vs batch 1, same bytes | **wsb_089_r0, wsb_121_r1: empty at batch 8, near-perfect (0.0075/0.0085) at batch 1** | **CONFIRMED for a subset** (vLLM batched-inference numerics flip near-ties into the empty attractor) |
| PH10/PH11 GEMV trajectory changes audio → ASR | A0 audio vs B3 audio, same seed, same engine/batch | **wsb_120_r0: 0.022 on A0 audio, empty on B3 audio at BOTH batch settings** | **SUPPORTED (audio-level generation effect)**; kernel arrows unproven |
| PH12 natural-completion lyric integrity | PER of non-anomaly candidates | selected non-anomaly PER band normal (mean ~8.3% excl 120) | REFUTED as driver |
| PH15 interaction | factorial cells | prompt 120: both candidates failed only in RC7.1 (A0 rescued r0) | CONFIRMED (one-prompt interaction) |

## 3. The full decomposition of the RC7.1 residual

Same-evaluator-family paired analysis (RC5.1 armB audio vs RC7.1 audio,
192 prompt-level pairs): net **+0.2534 pp**, entirely prompt 120
(+0.978 per-prompt delta; paired bootstrap 95% CI [-0.0132, +0.0155]
includes 0; excluding prompt 120 the RC7.1 audio is slightly better).

Failure classes (cross-engine diagnostic, official 4 repeats, same
engine build):

1. **Audio-level attractors (batch-invariant):** wsb_085_r1,
   wsb_120_r1 (fail on BOTH campaigns' audio = model-level);
   wsb_120_r0, wsb_145_r1, wsb_088_r0 (fail on B3 audio at both batch
   settings; A0 audio transcribes).
2. **Batch-context-sensitive empties:** wsb_089_r0, wsb_121_r1 —
   official batch 8 → empty; batch 1 on identical bytes → near-perfect.
   Absorbed by best-of-2 in the official selection.

Prompt 120 is the only prompt where BOTH candidates are class-1
failures → best-of-2 cannot rescue → PER 1.0 selected.

## 4. wsb_120 sensitivity (official number keeps it)

* Selected-192 micro: 8.702155% (official, retains wsb_120).
* Excluding prompt 120: 8.4294% — sensitivity analysis ONLY.
* wsb_120 contribution: 462 deletions / 462 reference phonemes
  (empty hypothesis = all deletions).
* Whether the paper's run contained the same pathology class is an
  open author question (Q2).

## 5. Verdict (M4.12 questions)

1. **17.77% → 8.4488% historical conclusion still holds** (the
   transformers→vLLM engine switch; RC5.1 RCA stands).
2. **RC7.1 residual +0.262 pp = prompt 120's double ASR failure** on
   B3-trajectory audio; not a distribution shift (CI includes 0).
3. **Six anomalies = two mechanisms:** audio-level attractors +
   batch-context-sensitive empties (new finding).
4. **wsb_120: ASR failure on intelligible audio** (Q3O vocals 5/5;
   A0-audio transcription of r0 works; the B3 audio content triggers
   the model's empty attractor).
5. **GEMV causal chain: audio-level generation effect CONFIRMED**
   (A0 vs B3 same-seed audio flips ASR outcome); kernel-level arrows
   NOT demonstrated.
6. **Official CUDA ASR: NOT_RUN** (BLOCKED_EXTERNAL) — cannot say
   whether CUDA vLLM 0.14 transcribes these MP3s.
7. **Current vLLM ROCm source build: deterministic; batch-numerics
   sensitivity documented** (upstream candidate, minimal reproducer
   available: same MP3, batch 8 vs batch 1).
8. **Upstream fix candidates:** vLLM ROCm batched-path numerics
   (empty-attractor flip) — to be filed only with owner authorization.
9. **Post-fix selected-192 PER: NOT_APPLICABLE** — no evaluator
   arithmetic defect was found; the official protocol number stands
   (rescoring with batch 1 would be protocol deviation = score
   chasing, NOT done).
10. **Unproven:** official-CUDA behavior; GEMV kernel-level arrows.

`PER_ANOMALY_RCA_VERDICT`: RESOLVED (two mechanisms, one-prompt
residual, honest denominators). `PER_GEMV_CAUSAL_CHAIN_VERDICT`:
GENERATION_TRAJECTORY_EFFECT_CONFIRMED / KERNEL_ARROWS_NOT_ESTABLISHED.
`PER_OFFICIAL_EQUIVALENCE_VERDICT`: NOT_ESTABLISHED (no CUDA host).
