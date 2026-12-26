# F04 — REFERENCE CORRECTION PREREGISTRATION (v1.5)

- schema: yue2-qual-v15-f04-reference-correction-prereg/1
- recorded_utc: 2026-12-26T22:14:30Z
- status: FROZEN BEFORE THE CORRECTED-REFERENCE RERUN
- author: numerics (F04), on lead decision 2026-12-26 (message: Lead decision on F04 fix)
- scope: qualification-v1.5 / execution-v1.5/rx7900xtx-final-qualification only; v1.4 evidence untouchable.

## 1. What is being changed, and what is NOT

CHANGED (reference definition only, used for the v1.5 comparison and the R arm):
the two reference-side arithmetic artifacts identified by the F04 root-cause analysis:

1. **Rotation rounding.** The old reference computes the H128 rotation with a bf16 GEMM
   (`_rotate(x.to(bfloat16), h)`, torch bf16 matmul, fp32 accumulation in an
   implementation-defined hipBLAS order, then a bf16 round). The corrected reference
   computes the same intended transform in **float64** from the bf16 input and the same
   bf16-rounded normalized Hadamard matrix and applies **one** round-to-nearest-even to
   bfloat16.
2. **Scale rounding.** The old reference computes `amax.clamp_min(1e-8) / 127.0` with a
   Python float scalar. On CUDA/ROCm PyTorch lowers scalar division by a scalar to
   `x * (1/127.0f)` (reciprocal multiply, one bit of precision lost, as PyTorch itself
   notes). The corrected reference computes the correctly-rounded float32 division
   `max(amax, 1e-8) / 127` (float64 division then float32 round).
   The scale CONTRACT text (`max(amax,1e-8)/127`, `environment/kernel_tolerance.json`)
   is not changed.

NOT CHANGED (frozen):
- all thresholds in `execution-v1.4/.../environment/kernel_tolerance.json`
  (sha256 c5624b49..., copy used verbatim: scale_relative_diff_max 1e-6,
  quant_code_exact_agreement_min 0.999, quant_code_max_abs_diff 1,
  dequant_relative_l2_max 1e-4, gemv_bf16_output_exact_agreement_min 0.99,
  gemv_relative_l2_max 1e-3, forced_replay_rb_top1_agreement_min 0.99,
  forced_replay_rb_relative_l2_max 0.01);
- the production fused kernel `csrc/block_int8_gemv.cu` (sha256 07270eb5..., B0) — **no kernel
  change** (decision of lead: B0 stays; the 384 v1.4 results stay applicable);
- the bf16-rounded Hadamard matrix (Sylvester H128 / sqrt(128), bf16 coefficient
  0.08837890625), the bf16 input rounding, the amax-over-bf16-values step,
  RNE round-half-even of `rotated_bf16 / scale`, the clamp [-127,127];
- the model weights (published INT8 delta), the request, the 2310 captured activations,
  the trajectory (B_p187_c0), the GEMV path, the thresholds, the verdict rules;
- the old reference script (D/scripts/verify_int8_activation_numerics.py, sha256 70fa6d79...)
  and the old reference implementation (`int8_h128.py` sha256 55bf5601...) remain on record
  read-only. The correction is a NEW v15 reference definition; the old comparison result
  is retained and re-reported.

## 2. Corrected reference definition (exact)

For a captured bf16 activation vector x (1×K, K∈{2048,6144}), per 128-channel block b:
1. h = the same bf16 Hadamard matrix as the old reference (entries ±c, c = bf16(1/sqrt(128))).
2. rot64 = x.double() @ h.double()  (fp64 matmul, exact for these inputs: bf16→fp64 is
   exact, 8-bit×8-bit products are exact, 128-term sums fit in 53-bit mantissa).
3. rot_bf16 = RNE_bf16(rot64)  (single rounding; torch .to(torch.bfloat16) from float64).
4. amax = max_i |rot_bf16[i]| (exact bf16 value promoted to float32).
5. scale = float32_round( max(amax, 1e-8) / 127 )  (correctly-rounded float32 division).
6. q = clamp(RNE( rot_bf16.float() / scale ), -127, 127) → int8
   (round-half-even; same torch.round / __float2int_rn semantics as before).

No threshold, formula constant, or reference-visible step other than (2)-(5) changes.

## 3. Why this is a more principled definition (and not 'following the kernel')

- The module docstring and the kernel comment state the intent: a normalized
  Sylvester–Hadamard (orthogonal) rotation of bf16 inputs with the bf16-rounded
  1/sqrt(128) coefficient, rounded to bf16 before absmax/quantisation. The exact
  real-valued transform rounded once to bf16 is the mathematical contract; a bf16 GEMM's
  fp32 accumulation order is a hipBLAS implementation detail, not part of the contract.
- Measured on the 2310 real activations (6,164,480 elements):
  - fp64-exact rotation→bf16 differs from the old bf16-matmul reference at 416 elements;
    it differs from the fused kernel's butterfly at only 7 elements. The kernel is
    therefore *closer to the exact transform* than the old reference (416 vs 7).
  - 668 code mismatches = 651 scale-only + 17 rotation (+0 other). With reference scale
    corrected only: 17 mismatches remain. With exact rotation only: 651 remain.
    With both corrected: 0 mismatches.
- `kernel_tolerance.json` notes: 'Thresholds reflect FP32 scale precision (one ulp ~1.2e-7)
  and BF16 output rounding'. A correctly-rounded float32 division of the documented
  max(amax,1e-8)/127 is the intended contract; the scalar-reciprocal lowering is a
  PyTorch optimisation artifact (it can be 1 ulp off, exactly matching the observed
  2319/48160 blocks with 1-ulp scale difference).
- Deviation from old reference is *not* justified by the kernel's output: the correction
  is defined from the mathematical contract alone and checked against it.

## 4. Evaluation plan (same thresholds; both verdicts reported)

A. OLD reference (v1.4 arithmetic) vs B0 kernel: retained as the inherited FAIL result
   (2310 calls, 668 mismatches, dequant L2 max 0.0015184578). Must not be deleted.
B. CORRECTED reference vs the UNCHANGED B0 fused kernel, on the exact same 2310 captured
   activations: all six kernel_tolerance thresholds evaluated unchanged.
C. Extended real-activation set: additional requests (zh + en, short/long) captured from
   the same v1.4 B candidate trajectories + edge/random boundary inputs (zeros, near-zero,
   small/large scales, extremes, near-half rounding boundaries, random vectors at
   K=2048/6144). Same six thresholds and the corrected reference.
D. Same-quantized-input GEMV check (unchanged; should reproduce 165/165 bit-exact).
E. Forced replay R/B on the same B generation trajectory (B_p187_c0, full token sequence):
   R = corrected Python activation quantisation (SGLANG_YUE2_INT8_FUSED_QUANT=0),
   B = fused B0 kernel. Compare top1 agreement (>=0.99) and relative L2 max (<=0.01),
   first top1 divergence, per-phase numbers. Also record old-R vs corrected-R difference
   so old-R attribution is explicit.
F. No production kernel change -> no B1 ledger; the 384 v1.4 B0 results stay applicable
   (B0 dispatch/extension hash unchanged). Applicability documented in
   RESULT_APPLICABILITY.md.

Decision rule: report both comparisons verbatim. A PASS verdict for the corrected
reference is only allowed if all six original thresholds parse from numeric evidence;
otherwise keep FAIL honestly. Never call a tolerance pass 'lossless'.
No threshold is relaxed or removed, no averaging away of max errors, and no claim about
INT8 vs BF16 quality is made from these reference-comparison numbers.


## AMENDMENT A1 (post-freeze, lead request; recorded 2026-12-26T22:19Z)

After the freeze and after the lead's F10 coordination request, int8_h128.py gained an
environment switch so BOTH reference semantics stay available for the F10 R ablation:

- SGLANG_YUE2_INT8_QUANT_REF=exact  (DEFAULT; the corrected definition of section 2);
- SGLANG_YUE2_INT8_QUANT_REF=legacy (v1.4 reference arithmetic: bf16 matmul + scalar
  reciprocal-lowered division; kept as the legacy R arm for F10).

Only _quantize_activation dispatches on this variable; FUSED_QUANT=1 is untouched
(fused kernel unchanged). quant_dispatch() now also reports 'quant_ref': 'exact'|'legacy'
for per-row identity. The corrected definition, thresholds, evaluation plan and decision
rule above are unchanged. Default remains exact so all F04 numerals in this prereg still
apply. Hashes after this amendment: int8_h128.py 27b2da84... (was 470c6505... / B0 55bf5601...).
