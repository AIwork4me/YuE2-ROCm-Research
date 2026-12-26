# RESULT_APPLICABILITY — F04 (INT8 numerics) vs the v1.4 384 B0 results

## 1. Decision (one line)

**The production fused INT8 kernel is unchanged (B0). No production B1 exists. The 384 v1.4 B0
generations/scoring remain applicable as the B0 ledger, and the v1.4 old-reference NUMERICS FAIL is
retained.** A B1 candidate (fp64 butterfly, isolated module only) is documented separately and does
**not** enter the formal 384 ledger.

## 2. What changed, and on which path

| item | B0 (v1.4) | v1.5 |
|---|---|---|
| `csrc/block_int8_gemv.cu` (fused kernel) | sha256 07270eb53e9748ca61272629e8f9ffc977b8bd1d35502ac017bdfd872427638a | **identical** |
| extension version / module name | 12c4e7fc6b19df56 | identical |
| extension .so sha256 | 37dacb4bc4c345754d175af375fcc2f125370a7f6dbaed28563a42d75b90452a | identical |
| device code sha256 | 62b4d39cd42a4741f95e1ebe5c0bb10346351e1009d798a8dac7926f7c0c142b | identical |
| gfx1100 ISA | 16 × v_dot4_i32_i8, both kernels present | identical (re-verified; INT8_ISA_VERIFICATION.json) |
| model weights / delta | unchanged | unchanged |
| thresholds | kernel_tolerance.json c5624b49… | unchanged |
| `int8_h128.py` | sha256 55bf56014f2a4a7ae261a5828e6791545b4931f25d7d7bfcaa40f43ffe3bbc88 | **changed**: 27b2da842329cc33b8e18e499c9b922e3913e54b04d5730db68938015fb764e5 |

Changed in `int8_h128.py` (reference path only):
- `_quantize_activation` now implements the frozen corrected exact reference by default;
- `SGLANG_YUE2_INT8_QUANT_REF=exact` (default) | `legacy` (v1.4 arithmetic) selects the reference
  arithmetic, only when `SGLANG_YUE2_INT8_FUSED_QUANT=0`;
- `quant_dispatch()` adds `quant_ref` for per-row identity; the dispatch cache key includes it.

`_quantize_activation` is reached **only** when `quant_dispatch()['fused']` is False. The production B
path (`SGLANG_YUE2_INT8_FUSED_QUANT=1`) calls `_quantize_activation_fused` →
`block_int8_gemv.quantize_act_h128` (B0 binary, unchanged). Therefore the 384 v1.4 B0 generations were
produced by the exact same kernel binary that is in the tree now.

The source-tree digest changes (int8_h128.py is in the SGLang runtime source) — other v1.5 tasks (F02,
F10) record this as a source-digest deviation; the B path itself is byte-identical. The F04 patch is
`patches/reference_quant_exact_v15.patch` (also inside `KERNEL_PATCH.diff`, which states explicitly
NO PRODUCTION KERNEL CHANGE).

## 3. Why the 384 v1.4 results remain applicable (B0 ledger)

- Same B0 kernel source hash, same extension version, same .so/device code hash, same ISA.
- Same INT8 delta weights, same VAE, same protocol inputs.
- The 384 v1.4 quality results (scores, Q3O, ASR, selection) were produced under B0; nothing in that
  computation path changed.
- What changed is the *reference definition* used for the numeric comparison. The old reference was
  shown to be the artifact (torch scalar reciprocal division + bf16-matmul accumulation order); the
  corrected exact reference gives 0 code mismatch on the 2310-call capture and six PASS thresholds
  with the same B0 kernel.
- The v1.4 NUMERICS FAIL (old-reference comparison) is retained as a disclosed result, not deleted.
  The corrected-reference activation-level PASS is an additional finding, not a retroactive re-scoring.
- Forced-replay R/B failure under the corrected reference (top1 0.96174, relL2 max 0.05973) is a
  numeric-gate result; it does **not** alter the 384 B0 quality ledger (it is not a quality measurement).

## 4. B1 candidate (isolated; ATTEMPTED, NOT COMPLETED; NOT the production ledger)

B1 = intended fp64-butterfly quantization kernel built from an isolated copy
`analysis/f04/csrc/block_int8_gemv_b1.cu` (sha256 f4036ff9…), loaded as a separate module
`yue2_int8_block_gemv_b1_f04` only through an analysis monkeypatch worker. It was never built/run:
the single-lock chain (extended rerun → B1 verify → B1 replay → compare) was queued at 22:43Z and its
waiter was terminated at 22:54Z in a queue reorder, before acquiring the GPU lock (time-box expired).
The production `csrc/block_int8_gemv.cu` and the production extension cache were NOT modified.
**No B1 number exists → no B1 claim, no B1 applicability question is triggered.**

If a B1 were ever adopted: B1 changes the kernel binary, so old 384 audio/scoring could only be
attributed to it with per-row equivalence evidence; absent that, old 384 keeps its original B0 quality
validation and a B1 claim would need a separate B1 ledger and B1-only generation + scoring (not done).
No mixing of B0 and B1. The old 384 B0 results remain applicable as the B0 ledger.

## 5. What is and is not claimed

Claimed:
- The v1.4 INT8 numeric FAIL is caused by reference-side rounding semantics, not by a fused-kernel
  arithmetic bug (668 = 651 scale-only + 17 rotation + 0 other; kernel is closer to the exact
  transform than the old reference: 7 vs 416 differing bf16 values).
- The unchanged B0 kernel matches the frozen corrected exact reference with 0/6,164,480 mismatch and
  dequant relative L2 0.0 on the original 2310-call capture (six kernel_tolerance thresholds PASS).
- The corrected-reference forced replay R/B still fails the original 0.99 / 0.01 thresholds.

NOT claimed:
- not lossless; no INT8-vs-BF16 quality or non-inferiority claim from these numbers;
- not a PASS of the whole F04 gate while the forced-replay threshold fails;
- no B1 quality coverage; no attribution of the old 384 audio to anything other than B0;
- no change to any threshold, preregistration criterion or old ledger.
