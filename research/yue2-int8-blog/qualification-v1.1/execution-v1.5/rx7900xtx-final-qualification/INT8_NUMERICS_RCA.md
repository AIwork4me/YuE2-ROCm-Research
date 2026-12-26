# INT8 NUMERICS RCA — F04 (v1.5, RX 7900 XTX / gfx1100)

**Campaign:** YUE2-INT8-1.5-RX7900XTX-FINAL-QUALIFICATION
**Scope:** v1.5 execution only; v1.4 / v1.3 evidence read-only, untouched.
**PREREG:** `analysis/f04/REFERENCE_CORRECTION_PREREG.md` (frozen 2026-12-26T22:14:30Z before the corrected rerun; + AMENDMENT A1 for the QUANT_REF switch).
**Original thresholds:** unchanged `execution-v1.4/.../environment/kernel_tolerance.json` sha256 c5624b49…

## 0. Verdict at a glance (original thresholds, no relaxation)

| comparison | codes | code mismatches | code agreement | deq rel L2 max | scale rel diff max | verdict |
|---|---:|---:|---:|---:|---:|---|
| **old v1.4 reference** vs B0 fused kernel (inherited FAIL, reproduced exactly) | 6,164,480 | 668 | 0.9998916372508305 | **0.0015184577787294984** | 1.0587119447791338e-7 | **FAIL** (`dequant_rel_l2_ok=false`) |
| **corrected exact reference** vs B0 fused kernel (same 2310 calls) | 6,164,480 | **0** | **1.0** | **0.0** | **0.0** | **PASS** on all six kernel_tolerance items |
| corrected exact reference vs B0, extended 4 requests (partial) | 24,657,920 | 1 | 0.9999999594 | not measured | see §9 | 1 code flip — see §9 |
| **forced replay R(exact) / B0**, 9435 steps | — | — | top1 0.9617382 | relL2 max 0.0597326 | — | **FAIL** (0.99 / 0.01) |
| forced replay R(old v1.4) / B0 | — | — | top1 0.9613143 | relL2 max 0.1253417 | — | informational (also FAIL) |
| forced replay R(old) / R(exact) | — | — | top1 0.9580286 | relL2 max 0.0746450 | — | changed R outputs |

**Bottom line.** The v1.4 `NUMERICS` FAIL is not caused by an arithmetic bug in the fused HIP kernel.
668 code mismatches decompose exactly into **651 scale-only + 17 rotation + 0 other** (no unexplained residual).
Both are *reference-side* rounding artifacts: (i) PyTorch's scalar-division lowering
`amax / 127.0 -> amax * float32(1/127)` (1-ulp scale on 2319 of 48,160 blocks); (ii) the bf16-matmul
reference rotation accumulates in an implementation-defined hipBLAS order and rounds differently from
the exact normalized Hadamard transform (416 bf16 values differ from exact; the fused butterfly differs
at only 7). A frozen, principled correction of the reference (fp64 Hadamard -> one bf16 round;
correctly-rounded fp32 scale division) gives **0/6,164,480 code mismatch and dequant relative L2 0.0**
on the original 2310-call capture with the **unchanged B0 kernel**.

However, the corrected reference is not bit-identical to the B0 fp32 butterfly everywhere: the extended
4-request capture shows **1 code flip in 24,657,920 codes**, and the full forced replay shows logits
diverging from step 27 (top1 0.96174 < 0.99, relL2 0.05973 > 0.01). The residual is traced to the
rare fp32-butterfly rounding boundary (§5, §10). A time-boxed B1 candidate (fp64 butterfly) was
prepared but not completed (GPU lock queue; §11). **The original-reference comparison FAIL is retained; the corrected-reference activation-level
PASS does not by itself lift the whole F04 gate** while the forced-replay threshold fails.

Nothing here is a lossless claim: a numeric tolerance pass is not losslessness, and no INT8-vs-BF16
quality conclusion is drawn from these reference-comparison numbers.

## 1. Evidence produced (paths under E)

- `analysis/f04/baseline_repro.json` — fresh v1.5 reproduction of the v1.4 verify script (same args).
- `analysis/f04/per_activation.jsonl` — 2310 per-call diagnostics incl. counterfactuals.
- `analysis/f04/mechanism_summary.json`, `mechanism_summary2.json` — totals + block-level checks.
- `analysis/f04/block_level.npz`, `captured_x_u16.npy`, `per_activation2.jsonl` — block-level amax/scale and all 6,164,480 captured bf16 inputs.
- `analysis/f04/first_divergence_raw.json`, `first_divergence_input.npy` → `INT8_FIRST_DIVERGENCE.json`.
- `analysis/f04/corrected_reference_verify.json` — official verify script rerun with corrected reference.
- `analysis/f04/extended_verify_partial_from_log.json` — 4 other requests (partial: trajectories only; edge probes unmeasured).
- `analysis/f04/forced_replay/{B,R,R_old}` + `FORCED_REPLAY_R_B.json`.
- `analysis/f04/csrc/f04_diag.cu` — instrumented copy of the kernel (adds rotated pre-bf16 fp32, post-bf16, amax outputs); production source untouched.
- `analysis/f04/REFERENCE_CORRECTION_PREREG.md`, `analysis/f04/B0_snapshot/int8_h128.py.B0`, `patches/reference_quant_exact_v15.patch`, `KERNEL_PATCH.diff`.
- `INT8_LAYER_ERROR.csv`, `INT8_NUMERICS_BEFORE_AFTER.json`, `INT8_ISA_VERIFICATION.json`, `NUMERICAL_QUALIFICATION.md`, `RESULT_APPLICABILITY.md`.

## 2. Baseline reproduction (old reference vs B0)

Command (identical arguments to v1.4, `--out` redirected to E):

```
python3 D/scripts/verify_int8_activation_numerics.py \
  --trajectory-dir state-v14/wsb/candidates/B/B_p187_c0 \
  --out E/analysis/f04/baseline_repro.json \
  --base-model models/YuE2-3B --int8-model models_int8/yue2-3b \
  --vae-dir models/YuE2-Vae-legacy --steps 8
```

Result: 2310 captured decode linear calls, 165 modules, K=2048/6144, 6,164,480 codes;
**668 mismatches**, agreement **0.9998916372508305**, max code diff **1**;
scale rel diff max **1.0587119447791338e-07**; **dequant rel L2 max 0.0015184577787294984**;
same-quant-input GEMV 165/165 bit-exact (agreement 1.0, rel L2 0.0); all six threshold flags identical
to v1.4 (`dequant_rel_l2_ok=false`, rest true). All 110 real-activation / gemv / tolerance flat fields are
identical to `execution-v1.4/.../activation_numerics.json`; 3 edge-test values differ only because that
tensor is unseeded `torch.randn` (documented). B0 extension version `12c4e7fc6b19df56` (unchanged).

## 3. Mechanism decomposition (instrumented copy of the kernel, 2310 calls)

`analysis/f04/f04_diag_capture.py` re-captured the same 2310 inputs and compared, per element: the old
reference rotation (torch bf16 matmul), the fused butterfly rotation, the exact fp64 Hadamard rotation,
amax, scale and codes.

| quantity | count |
|---|---:|
| codes | 6,164,480 |
| code mismatches | 668 |
| ├ rotation bf16 difference exists at the mismatching element (`mismatch_rot`) | 17 |
| └ rotation identical, scale differs (`mismatch_scale_only`) | 651 |
| └ neither (unexplained) | **0** |
| bf16 rotated elements differing: old reference vs fused kernel | 418 |
| bf16 rotated elements differing: old reference vs exact fp64 | 416 |
| bf16 rotated elements differing: fused kernel vs exact fp64 | **7** |
| block amax differences (old ref vs kernel) | 0 |
| blocks whose scale differs (of 48,160) | 2,319 |

Counterfactuals (all vs the same fused B0 output):

| reference arithmetic | code mismatches |
|---|---:|
| old: bf16-matmul rotation + scalar amax/127 | 668 |
| old rotation + correctly-rounded fp32 division scale | 17 |
| exact fp64 rotation + old scalar scale | 651 |
| **exact fp64 rotation + correctly-rounded fp32 division** | **0** |
| fp32-matmul rotation (same as weight path) + true division | 22 |
| kernel rotation + old scalar scale | 17 |

## 4. Primary mechanism — scalar amax/127 is lowered to a reciprocal multiply (651/668)

PyTorch lowers `tensor / python_float_scalar` on CUDA/ROCm to `tensor * float32(1/127)` (one bit of
precision lost; this is a documented PyTorch scalar-division optimization). The fused kernel computes a
true fp32 division (`fmaxf(amax,1e-8f) / 127.0f`).

Block-level evidence (`mechanism_summary2.json`, 48,160 blocks):
- old reference scale == `amax * float32(1/127)` for **all 48,160** blocks (`sp_ne_recip_ref = 0`);
- old reference scale != correctly-rounded `amax / 127` for **2,319** blocks (`sp_ne_td_ref = 2319`); all are exactly 1 fp32 ulp;
- kernel scale == correctly-rounded `amax / 127` for **all 48,160** blocks (`sf_ne_td_k = 0`);
- amax is identical for both (0 differences).
Exact bit example (zero vector, amax → clamp 1e-8): old reference scale `0x2ead26c4` = float32(1e-8)*float32(1/127);
kernel scale `0x2ead26c5` = correctly rounded 1e-8/127. `scale_max_rel_diff = 1.0587e-7` = 1 fp32 ulp.

With the scale corrected on the reference side only, 651 mismatches disappear; 17 remain.

## 5. Secondary mechanism — bf16-matmul rotation vs exact Hadamard (17/668)

The reference rotates with `x_bf16 @ h_bf16` (torch bf16 GEMM → fp32 internal accumulation, hipBLAS
order, then bf16 round). The last bit of that fp32 sum is an implementation detail, not part of the
stated transform. The frozen fp64-exact transform differs from the reference at 416 of 6,164,480 bf16
values, while the fused fp32 butterfly differs from exact at only **7**. Example: at the first
divergence (below) the exact value −0.0900878996 rounds to bf16 −0.09033203125 (= fused), while the
old reference produced −0.08984375.

Fp32-matmul in the reference (to match the weight-quantisation path) is not a fix either: it differs
from exact at 258 bf16 values and from the kernel at 257 → 22 code mismatches and deq rel L2 up to
7.69e-4 (still > 1e-4). Only the exact fp64 rotation gives 0.

## 6. First divergence (save + minimal reproducer)

`INT8_FIRST_DIVERGENCE.json` (input vector bits, block, values) + `analysis/f04/repro_first_divergence.py`:

- capture seq 11, module `1.down` (layer 1), phase abc, K=6144, flat index 4041, block 31, offset 73;
- old reference: rot_bf16 −0.08984375, scale 0.0011611097725108266, code −77 (quotient −77.3775);
- fused kernel: rot_f32_pre −0.0900879055 → rot_bf16 −0.09033203125, code −78 (quotient −77.7980);
- exact fp64: −0.09008789955987595 → bf16 −0.09033203125 = fused (correct rounding);
- block scale and amax identical; exactly 1 bf16 rotation difference in the block; **not a tie**
  (distance to .5 boundary 0.1225 vs 0.2980) — this is a rotation-rounding case, and the fused code is
  the correct one;
- the first *scale-only* divergence is capture seq 23, `3.down` (651-group starts later).
- with the corrected reference this element agrees with the fused kernel; the 2310-call capture has 0 mismatches.

## 7. Corrected reference definition (frozen in REFERENCE_CORRECTION_PREREG.md)

bf16 input → fp64 normalized Sylvester–Hadamard (same bf16 coefficient matrix, c = 0.08837890625) →
**one** RNE rounding to bf16 → amax over those bf16 values → **correctly-rounded fp32** division
`max(amax,1e-8)/127` (float64 division then float32 round) → RNE round-half-even → clamp [−127,127].

Implemented as a reference-path-only patch to `int8_h128._quantize_activation`; the old arithmetic
stays available behind `SGLANG_YUE2_INT8_QUANT_REF=legacy` (default `exact`); `quant_dispatch()` now
reports `quant_ref` for per-row identity. No production kernel change: `block_int8_gemv.cu` sha256
07270eb5… unchanged, extension version 12c4e7fc6b19df56 unchanged. `KERNEL_PATCH.diff` documents this.

## 8. Verification after the reference correction (original 2310 calls, same thresholds)

Official `verify_int8_activation_numerics.py` rerun → `analysis/f04/corrected_reference_verify.json`:

| threshold item | threshold | result | OK |
|---|---:|---:|---|
| scale max rel diff | ≤1e-6 | 0.0 | PASS |
| quant code exact agreement | ≥0.999 | 1.0 (0 of 6,164,480 mismatches) | PASS |
| quant code max abs diff | ≤1 | 0 | PASS |
| dequant rel L2 max | ≤1e-4 | 0.0 | PASS |
| gemv bf16 exact agreement min | ≥0.99 | 1.0 (165/165 modules) | PASS |
| gemv rel L2 max | ≤1e-3 | 0.0 | PASS |

Edge tests: 9/9 → 0 code mismatch, max scale rel diff 0.0. `tolerance_check` all true.
`dispatch.quant_ref = "exact"`, extension, symbol, version unchanged.

## 9. Extended verification (4 other requests; PARTIAL — edge probes and mismatch detail not measured)

Frozen prereg §4C. Four extra B-candidate requests were captured through the same 8-abc + transition +
4-semantic step path (2310 calls each; 6,164,480 codes each): `B_p031_c0` zh_short, `B_p022_c0` zh_long,
`B_p120_c0` en_short, `B_p101_c0` en_long.

| slot | label | calls | codes | corrected-reference mismatches | old-reference mismatches |
|---|---|---:|---:|---:|---:|
| B_p031_c0 | zh_short | 2310 | 6,164,480 | **1** | 728 |
| B_p022_c0 | zh_long | 2310 | 6,164,480 | 0 | 707 |
| B_p120_c0 | en_short | 2310 | 6,164,480 | 0 | 797 |
| B_p101_c0 | en_long | 2310 | 6,164,480 | 0 | 864 |
| **total** | | 9240 | 24,657,920 | **1** (agreement 0.9999999594) | 3096 (0.99987444) |

Combined with the original 2310-call capture (30,822,400 codes): corrected-reference 1 mismatch
(agreement 0.9999999676), old-reference 3764 mismatches (0.99987788); max code diff 1.

The single corrected-reference mismatch is in `zh_short` (`B_p031_c0`). Its module, element and dequant
relative L2 are **not measured**: the extended script completed all four trajectories, then raised a
CPU/CUDA device error while building the edge-tensor dict (before writing its JSON); the device bug
was fixed and a rerun (which would also save captures + mismatch detail) was queued, but its GPU-lock
waiter was terminated before acquiring the lock (§11). The counts above are the logged first-run
numbers (`logs/f04_post_diag.log`, `analysis/f04/extended_verify_partial_from_log.json`).
The edge/random boundary probe set (zeros, near-zero, threshold, extremes, all-ones, alternating,
sparse, uniform, randn scales 1e-3…500, near-half-tie stress) did NOT complete: unmeasured.

## 10. Forced replay R/B (full B_p187_c0 token trajectory, 9435 steps)

R = corrected Python reference (FUSED_QUANT=0, QUANT_REF=exact), B = fused B0 kernel (FUSED_QUANT=1).
Same forced token sequence (abc 2435 + 2 transition + semantic 6998 = 9435), sequence sha equal.

| pair | top1 match | rel L2 max | rel L2 median | first top1 div |
|---|---:|---:|---:|---|
| **R(exact) vs B0** | **0.9617382** | **0.0597326** | 0.0067540 | step 210 (abc) |
| R(old v1.4) vs B0 | 0.9613143 | 0.1253417 | 0.0068138 | step 135 (abc) |
| R(old) vs R(exact) | 0.9580286 | 0.0746450 | 0.0068135 | step 135 (abc) |

Per-phase R(exact)/B0: abc n=2435 top1 0.99548 relL2 max 0.05973; transition n=2 top1 1.0 relL2 max 0.03314;
semantic n=6998 top1 0.94999 relL2 max 0.04946.
Threshold checks: top1 0.96174 < 0.99 → FAIL; relL2 0.05973 > 0.01 → FAIL.

Diagnosis of the residual: the first non-zero logit difference between R(exact) and B0 appears at step 27
(max|x−y| 0.0625, relL2 0.003576, 66,954 of 184,704 entries), and 9408 of 9435 steps differ afterwards;
before step 27 the two arms are bit-identical. This is consistent with the rare fp32-butterfly boundary
case (§5: 7/6,164,480 on the standard capture → ~1 flip per 24.6M codes on the extended capture) occurring
after ~27 steps of the full trajectory (~10.6M quantised elements). It is NOT a systematic arithmetic
difference: the 2310-call capture is exactly identical (0 mismatches, deq 0).
Step-time medians (worker_result): R_exact 0.0269695 s, B0 0.0191125 s, R_old 0.0227675 s.

## 11. B1 candidate (time-boxed; ATTEMPTED, NOT COMPLETED — GPU lock queue)

- Prepared: isolated fp64-butterfly kernel copy `analysis/f04/csrc/block_int8_gemv_b1.cu`
  (sha256 f4036ff93eb2f8d8ef3f34c1ac0f5acdf41148dd4cdff7eba89187a4d14531a3), a separate extension name
  `yue2_int8_block_gemv_b1_f04`, and scripts `f04_b1_verify.py`, `f04_forced_replay_worker_b1.py`,
  `f04_b1_compare.py`, `f04_b1_chain.sh`. **The production csrc `block_int8_gemv.cu` was NOT changed.**
- Queued on the GPU lock at 22:43Z (behind f06_diag_fullenv / f05 / f02): the chain would have run
  extended-verify rerun → B1 activation verify → B1 forced replay → B1-vs-R/B0 compare.
- The waiter never acquired the lock; it was terminated at ~22:54Z in a lead queue reorder (time-box
  expired). **No B1 number exists**; no B1 claim is made. Whether a fp64 butterfly would close the
  residual (1 extended mismatch / step-27 logit divergence) is unmeasured.
- No production kernel change: B0 sha256 07270eb5…, extension 12c4e7fc6b19df56 unchanged; the 384 v1.4
  B0 results keep their ledger (`RESULT_APPLICABILITY.md`).

## 12. Verdict and limits

- Original-reference comparison **FAIL retained** (668 mismatch, deq L2 0.00151846 > 1e-4).
- Corrected-reference activation comparison on the 2310-call capture: **0/6,164,480 mismatch, deq L2 0, scale diff 0 → six kernel_tolerance items PASS**.
- Extended 4-request capture (partial): 1 corrected-reference code mismatch in 24,657,920 codes
  (agreement 0.9999999594, max code diff 1); detail/dequant unmeasured; boundary probes unmeasured.
- Forced replay R(exact)/B0: **FAIL** (top1 0.96174, relL2 max 0.05973).
- **F04 gate stays FAIL** (original thresholds unchanged; forced-replay fails, old-reference comparison fails). The time-boxed B1 candidate did not complete, so it neither closes nor worsens the verdict.
- This is a reference/quantisation-arithmetic qualification only. It does not measure INT8-vs-BF16 quality
  and is not a lossless claim.
