# NUMERICAL_QUALIFICATION — F04 (INT8 H128, v1.5, RX 7900 XTX)

**Campaign:** YUE2-INT8-1.5-RX7900XTX-FINAL-QUALIFICATION  
**Scope:** INT8 H128 activation-quantization numeric qualification only. Original thresholds unchanged.  
**Prereg:** `PREREGISTRATION_V15.json` + `analysis/f04/REFERENCE_CORRECTION_PREREG.md`  
**Thresholds (verbatim):** `execution-v1.4/.../environment/kernel_tolerance.json` sha256 c5624b49…

## 1. Verdict

| comparison | scale rel diff | code agreement | code max diff | deq rel L2 max | gemv exact | gemv rel L2 | forced replay top1 | forced replay rel L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| original v1.4 reference vs B0 (retained) | 1.06e-7 PASS | 0.9998916 PASS | 1 PASS | **0.00151846 FAIL** | 1.0 PASS | 0.0 PASS | — (v1.4 did not run) | — | **FAIL** |
| corrected exact reference vs B0 (2310 calls) | 0 PASS | 1.0 PASS | 0 PASS | 0 PASS | 1.0 PASS | 0.0 PASS | — | — | **PASS on six kernel_tolerance items** |
| corrected exact reference vs B0 forced replay (9435 steps) | — | — | — | — | — | — | **0.96174 FAIL** | **0.05973 FAIL** | **FAIL** |
| old v1.4 reference vs B0 forced replay (same trajectory) | — | — | — | — | — | — | 0.96131 FAIL | 0.12534 FAIL | informational FAIL |

**F04 gate (original thresholds, production B0): FAIL — honestly retained.**

Reasons: (i) the inherited old-reference comparison fails `dequant_relative_l2_max ≤ 1e-4`
(0.00151846); (ii) under the frozen corrected exact reference the activation-level items pass
(0/6,164,480 mismatch, dequant L2 0.0) but the forced-replay R/B thresholds still fail
(top1 0.96174 < 0.99; relL2 0.05973 > 0.01). Root cause is reference-side rounding semantics for
the 668 mismatches and a rare fp32-butterfly rounding boundary for the residual replay divergence —
see `INT8_NUMERICS_RCA.md`.

## 2. Threshold-by-threshold (original values, unchanged)

| threshold | value | old reference 2310 | corrected reference 2310 |
|---|---:|---:|---:|
| scale_relative_diff_max | ≤ 1e-6 | 1.0587e-7 PASS | 0.0 PASS |
| quant_code_exact_agreement_min | ≥ 0.999 | 0.99989164 PASS | 1.0 PASS |
| quant_code_max_abs_diff | ≤ 1 | 1 PASS | 0 PASS |
| dequant_relative_l2_max | ≤ 1e-4 | **0.00151846 FAIL** | 0.0 PASS |
| gemv_bf16_output_exact_agreement_min | ≥ 0.99 | 1.0 PASS | 1.0 PASS |
| gemv_relative_l2_max | ≤ 1e-3 | 0.0 PASS | 0.0 PASS |
| forced_replay_rb_top1_agreement_min | ≥ 0.99 | (not run v1.4) | **0.96174 FAIL** |
| forced_replay_rb_relative_l2_max | ≤ 0.01 | (not run v1.4) | **0.05973 FAIL** |

Same-quantized-input GEMV (unchanged B0 kernel): 165 modules, 16 rows each, bit-exact agreement 1.0,
max abs diff 0, relative L2 0 (both old and corrected verification runs).

## 3. What was re-verified

- Baseline reproduction of the v1.4 verify run: identical real-activation numbers (668 mismatch,
  0.00151846, 1.0587e-7, 2310 calls, 165 modules; extension 12c4e7fc6b19df56).
- Root-cause diagnosis (instrumented kernel copy, block-level scale analysis): 668 = 651 scale-only +
  17 rotation + 0 other; old reference scale == amax*float32(1/127) for all 48,160 blocks; kernel
  scale == correctly-rounded amax/127 for all 48,160 blocks; kernel rotation within 7 bf16 ulp of
  fp64-exact vs 416 for the old reference.
- Corrected exact reference (frozen prereg): fp64 Hadamard → one bf16 round → amax → correctly-rounded
  fp32 scale → RNE → clamp. Implemented reference-path only (`int8_h128._quantize_activation`),
  old arithmetic retained behind `SGLANG_YUE2_INT8_QUANT_REF=legacy`; no production kernel change.
- Extended verification (partial): 4 further requests (zh/en × short/long); edge/random boundary probes unmeasured.
- Forced replay R/B over the full B_p187_c0 token trajectory (9435 steps), corrected R.
- gfx1100 ISA re-verified on the unchanged extension (16 × v_dot4_i32_i8, both kernels present).
- Time-boxed B1 candidate (isolated fp64-butterfly kernel module) prepared but NOT completed: GPU lock queue (see section 6).

## 4. Extended verification (PARTIAL)

Four extra B-candidate requests (same 8-abc + transition + 4-semantic path; 2310 calls / 6,164,480 codes each):

| slot | label | corrected-reference mismatches | old-reference mismatches |
|---|---|---:|---:|
| B_p031_c0 | zh_short | **1** | 728 |
| B_p022_c0 | zh_long | 0 | 707 |
| B_p120_c0 | en_short | 0 | 797 |
| B_p101_c0 | en_long | 0 | 864 |
| total | | **1 / 24,657,920** (0.9999999594) | 3096 / 24,657,920 (0.99987444) |

Combined with the original 2310-call capture: 30,822,400 codes, 1 corrected-reference mismatch
(0.9999999676), 3764 old-reference mismatches (0.99987788); max code diff 1.

**Partial:** the first extended run crashed on a CPU/CUDA tensor device bug while building the edge-tensor
dict (after all 4 trajectories), so its JSON was not written; the counts above are from the run log
(`analysis/f04/extended_verify_partial_from_log.json`). Fixed rerun was queued but did not get the GPU
lock. Therefore for the single zh_short mismatch the module/element/dequant L2 are unmeasured, and the
edge/random boundary probe set (zeros, near-zero, threshold, extremes, all-ones, alternating, sparse,
uniform, randn scales, near-half-tie stress) did NOT complete.

## 5. Forced replay R/B (same B trajectory)

Trajectory: B_p187_c0, full forced token sequence abc 2435 + transition 2 + semantic 6998 = 9435 steps.
R = corrected Python reference (FUSED_QUANT=0, QUANT_REF=exact); B = fused B0 kernel (FUSED_QUANT=1).

- top1 agreement 0.9617382 (threshold ≥0.99 → FAIL)
- relative L2 max 0.0597326 (threshold ≤0.01 → FAIL); median 0.0067540
- first top1 divergence at step 210 (abc); first non-zero logit difference at step 27
- per-phase: abc top1 0.99548; transition 1.0; semantic 0.94999
- old R vs B: top1 0.96131, relL2 max 0.12534 (worse, also FAIL)
- old R vs corrected R: top1 0.95803, relL2 max 0.07464 (corrected reference changes R outputs)

## 6. B1 candidate — ATTEMPTED, NOT COMPLETED (GPU lock queue)

An isolated fp64-butterfly kernel copy was prepared (`analysis/f04/csrc/block_int8_gemv_b1.cu`,
sha256 f4036ff9…) with verify/replay scripts, but its single-lock chain never acquired the GPU lock
(queued 22:43Z, waiter terminated 22:54Z in a queue reorder; time-box expired). **No B1 number exists**,
no B1 claim is made, and the production kernel was NOT changed (B0 sha256 07270eb5…, extension
12c4e7fc6b19df56).

### 6.1 Qualification statement

A tolerance pass is NOT a lossless claim. These numbers compare implementations of the quantisation
arithmetic; they do not measure INT8-vs-BF16 audio quality and do not support any non-inferiority claim.

## 7. Limits / missing

- the forced-replay threshold is FAIL under the corrected reference; no relaxation.
- no new BF16 reference arm; no quality scoring for any B1 candidate.
- extended 1-mismatch detail (which module/element, deq) is unmeasured (partial run; see section 4).
- the old-reference v1.4 FAIL is retained; nothing in v1.4 was overwritten.
- extended 1-mismatch module/element/dequant and the edge/random boundary probe set are unmeasured (partial).
- B1 candidate timed out (lock queue) — no B1 numbers.
