# V16 F01 — Independent mathematical reference (R_oracle) and cross-implementation numeric matrix

- **Campaign:** YUE2-INT8-1.6-RX7900XTX-BLOG-FINAL
- **Task:** shared task-6 — F01 independent mathematical reference (R_oracle) owner
- **Owner:** f01-oracle
- **Date (UTC):** 2026-12-27
- **Write scope:** `F/analysis/f01_ref_v16/**`, this report
- **Prereg inputs:** `F/PREREGISTRATION_V16.json` (f01), `E/analysis/f04/REFERENCE_CORRECTION_PREREG.md`
- **Thresholds:** `D/environment/kernel_tolerance.json` sha256 `c5624b49…` — read verbatim, **unchanged / not relaxed**.
- **Inherited v1.4/v1.5 FAILs remain.** No new PASS is declared.

**Follow-up addendum (extension 4-request capture, residual localization): `V16_F01_REFERENCE_EXTENDED.md`.**

## 0. Bottom line

1. A genuinely independent **R_oracle** was built (`r_oracle.py`): exact dyadic bf16 → exact integer
   Sylvester–Hadamard with hcoeff = 181/2048 → true single-rounding bf16 RNE → correctly-rounded float32
   `max(amax,1e-8)/127` → float32 RNE quotient → clamp. It never imports torch, never loads or calls a HIP
   kernel, and never reuses the v1.5 R_exact implementation.
2. On the 2310-call capture (6,164,480 codes / 48,160 blocks) the exact oracle is validated: the float64
   Hadamard sum used by R_exact equals the exact rational sum for **6,164,480/6,164,480** values, bf16 decode
   agrees 100%, 18,210 float32 exact half-ties round half-to-even with **0 violations**; the legacy reciprocal
   scale counterfactual reproduces **651** code mismatches exactly.
3. **Key finding: the v1.5 R_exact implementation is not the single-rounding contract it was frozen as.**
   `rot64.to(torch.bfloat16)` in torch goes float64 → float32 → bfloat16 (verified: torch's f64→bf16 result
   equals the f32-route result for 6,164,480/6,164,480 values). That double-rounds **64** rotated bf16 values
   (out of 6,164,480) → **25 code mismatches** in **10 blocks / 10 calls**, and one block (`31765`, call seq 1523,
   `6.o`, transition) also changes amax → scale (0.0007189653 → 0.0007228100, 0.53% rel), giving 16 of the 25
   code flips. R_oracle vs R_exact: code agreement 0.9999959445 (PASS ≥0.999), code max diff 1 (PASS ≤1),
   **scale max rel diff 5.3476e-3 (FAIL ≤1e-6), dequant rel L2 max 7.6851e-4 (FAIL ≤1e-4)**.
4. A direct v16q capture of B0 and B1 quant outputs on the same 2310 calls (job `f01_oracle_b1_quant`, exit 0)
   shows: **R_oracle vs B0 = 25 code mismatches**, **R_oracle vs B1 = 25**, **B0 vs B1 = 0**. B0 and B1 both
   implement the same (double-rounded) semantics as the torch R_exact; the v1.5/v1.6 `R_exact` 0-mismatch
   numbers are reproduced exactly, but they do **not** pass against the mathematical single-RNE oracle.
5. The deterministic F01.3 synthetic matrix (126 cases, 403,968 codes, 3,156 blocks; all-zero, tiny/clamp,
   ±extremes, wide exponent range, quant boundaries, exact .5-tie stress, fixed-seed random stresses) shows
   **2** code mismatches (both same double-rounding mechanism, random_stress only), 638 exact ties with 0 RNE
   violations, and dequant rel L2 max 5.8045e-4 (FAIL 1e-4) with scale rel diff 0.0 in the synthetic set.
6. Unmeasured and not claimed: the 4-request extension capture inputs (never saved in v1.5), the exact identity
   of the `1/24,657,920` residual, B1 GEMV / forced-replay numbers under R_oracle, and the 3 independent
   replay trajectories. Details in §6/§8.

## 1. Inputs and provenance (sha256)

| input | sha256 | bytes |
|---|---|---:|
| `E/analysis/f04/captured_x_u16.npy` (2310 calls, 6,164,480 u16 bf16 bits) | `34a0cf8f914a98e938bbcac97b02e1a45d9e85d9a54f5c61393aeb8a9bd66c00` | 12,329,088 |
| `E/analysis/f04/per_activation2.jsonl` (2310 rows) | `d3a511972727f0e9a295a8d3ce2199f29f0b8b659914978ea56b2a5230c4a1bb` | 850,943 |
| `E/analysis/f04/block_level.npz` (48,160-block intermediates) | `407d104b887d38d3cde181d9ef7357d4149161bc450f7dff0828329c2c54aeac` | 1,157,324 |
| `E/analysis/f04/corrected_reference_verify.json` | `ebf412618695f05391380ad6bfa4aa726a4d5a42da45b1e63ff7a024292eb876` | 36,948 |
| `E/analysis/f04/baseline_repro.json` | `d5259cd44ad5cdd86a6bb63932c51eafadb98132d53c25d6c86dc9b9f192ed01` | 37,818 |
| `E/analysis/f04/extended_verify_partial_from_log.json` | `cb72c1f51418e43d77338d4030767edd5e5a29bd463bc48b71d8d8316bac126b` | 2,022 |
| `E/analysis/f04/REFERENCE_CORRECTION_PREREG.md` | `6251fd2f280f2693c8e2ad5f5af8bd413f09f6edda7eb21429aeca238c53e7f8` | 8,048 |
| `E/INT8_FIRST_DIVERGENCE.json` | `82dbf6aec1be9098857261170c4a773b4daf67e425a3df0017bc79d56535e1b8` | 66,652 |
| `E/INT8_NUMERICS_RCA.md` | `c3b27820f1fc519372c43ebf4b61db30f2ca7db22432c7d94391ac916b18a8af` | 16,851 |
| `E/NUMERICAL_QUALIFICATION.md` | `75ed392ce62c62e47131e75c940986cf3c37f08201b3b262d6e1d1f5203c3ec3` | 7,213 |
| `D/environment/kernel_tolerance.json` | `c5624b4910beb15123f66f4d60a665970f5d877e9d8b3e19fea7e7d4ada1bfd2` | 733 |
| `src/.../yue2/int8_h128.py` (v1.5 corrected) | `27b2da842329cc33b8e18e499c9b922e3913e54b04d5730db68938015fb764e5` | 19,097 |
| `src/.../yue2/csrc/block_int8_gemv.cu` (B0) | `07270eb53e9748ca61272629e8f9ffc977b8bd1d35502ac017bdfd872427638a` | 6,844 |
| lead `F/analysis/f01_v16/B1_QUANT_VERIFY.json` | `7b75f5af2996362152650512f6a22f833df859b5d1e09bb2b9194e360694c92d` | 5,089 |
| lead `F/analysis/f01_v16/B1_BUILD_MANIFEST.json` | `5eec71cf330f17b2d76b8c98a10b1a19129edf738a5b37fc1718aaa1a0f2e538` | 3,461 |
| our `results/b0_b1_quant_2310.npz` (direct B0/B1 capture) | `7a77d1a9ffb102673dffd0fc471e81ee2503cd6dee11ede963431fbc0f628d59` | 8,903,016 |
| our `results/matrix_reference_outputs.npz` | `7303b6efccaca7099c940d75387c9dbd2bd4dea24f2636ae8117b68b01abb787` | 966,389 |
| our `r_oracle.py` | `5874f7201ed5ce4aba84c66ef12ac757a13d278c81be4f911e1655abee19a8c2` | 17,320 |

Full manifest: `analysis/f01_ref_v16/results/f01_sha_manifest.json`.

## 2. Semantics: four distinct references (kept separate)

| step | R_legacy (v1.4 author) | R_exact **contract** (prereg text) | R_exact **as implemented** (v1.5 torch) | R_oracle (this work) | production B0 / B1 |
|---|---|---|---|---|---|
| rotation | bf16 matmul `x_bf16 @ h_bf16` (hipBLAS fp32 accumulation), bf16 round | fp64 matmul → **one** RNE to bf16 | fp64 matmul → `torch .to(bfloat16)` = f64→**f32**→bf16 (double round) | exact integer Hadamard sum → true single RNE | fp32 butterfly → bf16 |
| hcoeff | bf16(1/√128) = 181/2048 | same | same | exactly 181/2048 (integer) | same |
| amax | max abs of rotated bf16 | same | same | same | same |
| scale | `amax * float32(1/127)` (scalar-division lowering) | float32 RNE of `max(amax,1e-8)/127` | same | same, exact rational rounding | fp32 division |
| quotient | float32 div → `torch.round` (RNE) → clamp | same | same | exact float32 div rounding (checked) → RNE half-even → clamp | int32 dp4a + fp32 accumulation |
| dequant | `q * scale` | same | same | same | block int32 dot × xs × ws → bf16 |

**R_exact_contract == R_oracle** on the capture (0/6,164,480 codes, 0 rotations; verified by an independent
numpy float64 implementation in `reference_impls.py::r_exact_contract_numpy`).
**R_exact_impl != R_exact_contract** at 64 rotated values / 25 codes (§4); the implementation is the one that
v1.5 and v1.6 have actually been running.

Note on `block_level.npz`: its `sp` is the **legacy** reference scale (it equals `amax_ref*float32(1/127)`
for 48,160/48,160 blocks and differs from the correctly-rounded division for 2,319 blocks), while `sf` is the
kernel / corrected-exact scale. We compare the oracle to `sf`/`amax_ex` accordingly.

## 3. R_oracle: independent construction and validation

`r_oracle.py` (no torch import, no HIP call, no int8_h128 import):

1. Decode each u16 bf16 bit pattern exactly as `mant * 2**e2` (subnormal e2=−133, normal e2=exp−134).
2. Per 128-block choose `e_min = min exponent`; form integer `M_i = ±mant_i << (e2_i − e_min)`.
3. Apply the exact integer FWHT butterfly (7 stages, the Sylvester order `H[i,j]=(-1)^popcount(i&j)`).
4. Multiply by 181: exact dyadic value = `(181*s_j) * 2**-(11−e_min)` (no FMA/order ambiguity).
5. True single RNE to bf16 from the exact dyadic value (integer/float64-exact staging; not via float32).
6. `amax` = max |rot_bf16|; `scale` = exact RNE float32 of `max(amax, float32(1e-8))/127` (Fraction/integer rounding).
7. `quot = float32(rot_bf16 / scale)` (IEEE RNE); `np.rint` (half-to-even); clamp [−127,127] → int8.
8. Big-integer/Fraction fallback for blocks with an exponent spread >29 (int64 fast path covers all 48,160 capture blocks).

Validation (`semantics_audit.json`, `selftest_oracle.py`, brute-force Fraction checks):

| check | result |
|---|---|
| h entries are ±0.08837890625, two values only, = ±181/2048 | PASS |
| Sylvester signs == popcount formula; H·Hᵀ = 128·I | PASS |
| integer FWHT == Hsign @ x (20 random blocks, brute force) | PASS |
| bf16 decode u16→f32 == torch bf16 view (6,164,480 values) | 0 diff |
| exact rational rotation == fp64 matmul (6,164,480 values) | **0 diff (max abs diff 0)** |
| oracle rot_u16 == numpy float64 + direct single RNE (`r_exact_contract_numpy`) | 0 diff |
| float32 quotient division is correctly rounded (20,000 sampled exact Fractions) | 0 mismatch |
| exact float32 half-ties in capture | **18,210**, RNE violations **0** (9,195 round up, 9,015 down); min nonzero half-distance 3.8147e-6 |
| clamp active in capture | no (pre-clamp |q|≤127, max 127.0, min −127.0) |
| amax clamp active in capture | no (min amax 0.0048828, max 17.5; scale 3.8447e-5…0.13780) |
| legacy reciprocal scale differs from correct division on | 2,319 / 48,160 blocks |
| oracle rotation + legacy reciprocal scale (counterfactual) vs oracle | **651** code mismatches — matches v1.5's 651 exactly |
| oracle amax == recorded `amax_ex` | 48,159/48,160 (one block: 31765) |
| oracle scale == recorded kernel scale `sf` | 48,159/48,160 |
| brute-force Fraction recheck of differing rotations (blocks 10676, 12907, 31765) | oracle confirmed |

## 4. R_oracle vs R_exact on the 2310 captured calls

Source: `results/oracle_vs_exact_2310_full_summary.json`, `results/oracle_vs_exact_25_details.json`,
`results/oracle_vs_exact_2310_percall.jsonl`, `results/oracle_vs_exact_10blocks.json`.

| quantity | value |
|---|---:|
| calls / codes / blocks | 2310 / 6,164,480 / 48,160 |
| rotated bf16 values that differ vs torch R_exact | **64** |
| code mismatches | **25** (agreement 0.9999959445078903) |
| code max abs diff | 1 |
| scale-differing blocks | 1 / 48,160 |
| scale max rel diff (oracle denominator) | **0.0053475909** (reverse 0.00531915) |
| dequant relative L2 max | **0.0007685081** (call seq 1523) |
| calls with dequant > 1e-4 | 10 |
| calls with scale rel > 1e-6 | 1 (seq 1523) |

**Root cause.** R_exact's `rot64.to(torch.bfloat16)` double-rounds: torch f64→bf16 equals f64→f32→bf16 for
6,164,480/6,164,480 values. In each differing case the exact rational value sits ~3.7e-9 from a bf16 midpoint;
float32 rounds it *onto* the midpoint and the tie is then broken to even — taking the wrong side of the true
single-RNE result. Example: block 10676 col 126, exact = −397410297/4294967296 = −0.0925292952451855,
bf16 midpoint = −0.092529296875, float32(exact) == midpoint (tie → even → torch 0xbdbe = −0.0927734375),
true RNE → 0xbdbd = −0.09228515625; code oracle −58 vs exact −59 (scale equal).

**Affected blocks (all 25 code diffs):**

| block | seq | key | phase | K | block-in-call | code diffs | rot diffs | scale equal |
|---:|---:|---|---|---:|---:|---:|---:|---|
| 10676 | 512 | 2.down | abc | 6144 | 20 | 1 | 1 | yes |
| 12907 | 620 | 21.o | abc | 2048 | 11 | 1 | 1 | yes |
| 20509 | 983 | 26.down | abc | 6144 | 45 | 1 | 1 | yes |
| 21770 | 1043 | 8.down | abc | 6144 | 26 | 1 | 1 | yes |
| 22635 | 1084 | 15.down | abc | 6144 | 43 | 1 | 1 | yes |
| **31765** | **1523** | **6.o** | **transition** | 2048 | 5 | **16** | 1 | **no** |
| 34281 | 1644 | 27.q | transition | 2048 | 9 | 1 | 1 | yes |
| 34297 | 1645 | 27.k | transition | 2048 | 9 | 1 | 1 | yes |
| 39697 | 1903 | 14.down | semantic | 6144 | 33 | 1 | 1 | yes |
| 44565 | 2138 | 26.down | semantic | 6144 | 21 | 1 | 1 | yes |

Capture step index = seq // 165 (165 modules per step, 14 steps = 8 abc + 2 transition + 4 semantic): the
affected steps are 3, 5, 6, 9, 11, 12 (step 9 = transition, 11/12 = semantic).

**Scale-cascade block 31765** (call seq 1523, `6.o`, transition, K=2048, block-in-call 5): col 22 exact
rotation 24575999/268435456 = 0.0915527306497097 (midpoint 0.091552734375, float32 rounds to midpoint →
torch 0x3dbc = 0.091796875; oracle true RNE 0x3dbb = 0.09130859375). amax 0.09130859375 → 0.091796875;
scale 0.0007189653115347028 → 0.0007228100439533591; the shifted scale changes 16 codes by ±1.

**Minimal reproducer** (self-contained block bits, CPU only):

`analysis/f01_ref_v16/repro/repro_oracle_vs_exact_double_rounding.py`
(data: `repro/case_block10676_single_code_flip.json`, `repro/case_block31765_scale_cascade.json`; run with the
runtime-rocm101 venv python). It prints exact rational, midpoint, float32(exact)==midpoint, both codes.

**Threshold result for this pair (frozen thresholds, no relaxation):** code agreement PASS; code max diff PASS;
**scale_relative_diff FAIL (5.3476e-3 > 1e-6); dequant_relative_l2 FAIL (7.6851e-4 > 1e-4)**. GEMV/forced replay
are separate measurements (not part of this pair).

## 5. F01.3 numeric matrix

### 5.1 Coverage (`results/matrix_coverage.json`)

| dimension | coverage |
|---|---|
| original 2310 calls | 2310 calls / 6,164,480 codes / 48,160 blocks; 14 steps × 165 modules |
| all 165 modules | **165/165**: 140 K=2048 (28×q/k/o/gate/up) + 25 K=6144 (down; missing = 17.down, 9.down, 16.down; all *.v bf16) |
| layers | 0…27 (28) |
| phases | abc 1320 calls / 3,522,560 codes; transition 330 / 880,640; semantic 660 / 1,761,280 |
| zh / en | en **measured** (prompt 187, `B_p187_c0`, eval id `201_en_df12cb59…`, lang en); **zh unmeasured** (no captured inputs exist; extension logs only) |
| short / medium / long | long measured (`B_p187_c0`: 2435 abc + 6998 semantic = 9433 tokens, p84.4 of 192 c0); short/medium unmeasured for oracle |
| extension 4 requests | `B_p031_c0` zh_short, `B_p022_c0` zh_long, `B_p120_c0` en_short, `B_p101_c0` en_long — **inputs never saved** (v1.5 partial run crashed before npz); only aggregate counts exist |
| all-zero / tiny / ±extremes / boundary / tie / random | synthetic matrix, 126 cases (below) |

Caveat: the v1.5 short/long labels are not token-length classes (en_short B_p120_c0 = 9551 tokens, p84.9, but
756 lyrics chars). They are v1.5 labels only; no authoritative short/medium/long definition exists in F01.

### 5.2 Deterministic synthetic matrix (`matrix_spec.py`, `run_matrix.py`)

- 126 fixed-seed uint16 bf16 tensors, 403,968 codes, 3,156 blocks; reference outputs stored in
  `results/matrix_reference_outputs.npz` (inputs + oracle codes/scale/amax/rot_u16); per-case rows:
  `results/matrix_cases.jsonl` / `.csv`; summary: `results/matrix_summary.json`.
- categories: structural 18, tiny_clamp 16, extremes 16, quant_boundary 10, rounding_tie 16, random_stress 50.
- categories cover: zeros/ones/alternating/sparse/linspace; subnormal-min, min-normal, 1e-12 nearzero,
  threshold below/above 1e-8, amax-clamp just below/above; ±100, ±1e4, ±1e30, alternating extremes, outlier,
  wide exponent-range (incl. big-int fallback), near-integer boundary, ±127 boundary; 8 blocks with exact
  float32 .5 ties and 8 near-tie blocks; randn at 7 scales × K=2048/6144, 12 seeds × 2 K, uniform, lognormal.

| aggregate (R_oracle vs R_exact as implemented) | value |
|---|---:|
| cases / codes / blocks | 126 / 403,968 / 3,156 |
| code mismatch | **2** (agreement 0.9999950491) |
| code max abs diff | 1 |
| scale max rel diff | 0.0 |
| dequant relative L2 max | **0.0005804495** |
| exact float32 half-ties / RNE violations | 638 / **0** (312 up, 326 down) |
| legacy reciprocal-scale counterfactual mismatches | 29 |
| cases passing all 4 measured thresholds | 124 / 126 |

The 2 mismatches (both same double-rounding mechanism; no scale change):

| case | block | col | oracle code | exact code | oracle rot | exact rot | oracle quot | exact quot | deq L2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| randn_2048_seed3 (default_rng 3003) | 12 | 107 | 58 | 59 | 1.4609375 | 1.46875 | 58.2083 | 58.5196 | 5.8045e-4 |
| randn_6144_seed6 (default_rng 3006) | 47 | 65 | −82 | −81 | −1.3671875 | −1.359375 | −81.7096 | −81.2427 | 2.1000e-4 |

details: `results/matrix_mismatch_details.json`. By-category: only random_stress has mismatches (2); all other
categories 0. Thresholds for the matrix: scale PASS, code agreement PASS, max diff PASS, dequant FAIL.

### 5.3 Reference-pair matrix (`results/f01_pair_matrix.json`)

| pair | codes | mismatch | agreement | maxdiff | scale rel | deq relL2 | source |
|---|---:|---:|---:|---:|---:|---:|---|
| R_legacy vs B0 | 6,164,480 | 668 | 0.99989164 | 1 | 1.0587e-7 | 0.00151846 | E `baseline_repro.json` (v1.5 repro) |
| R_exact vs B0 | 6,164,480 | 0 | 1.0 | 0 | 0.0 | 0.0 | E `corrected_reference_verify.json` |
| **R_oracle vs B0** | 6,164,480 | **25** | 0.9999959445 | 1 | **0.00534759** | **0.000768508** | this work, direct v16q capture |
| R_exact vs B1 | 6,164,480 | 0 | 1.0 | 0 | 0.0 | 0.0 | lead `B1_QUANT_VERIFY.json` |
| **R_oracle vs B1** | 6,164,480 | **25** | 0.9999959445 | 1 | **0.00534759** | **0.000768508** | this work, direct v16q capture |
| B0 vs B1 | 6,164,480 | 0 | 1.0 | 0 | 0.0 | 0.0 | lead, reproduced by our direct capture |
| R_legacy vs B1 | 6,164,480 | 668 | 0.99989164 | 1 | 1.0587e-7 | 0.00151846 | lead `B1_QUANT_VERIFY.json` |
| R_oracle vs R_exact | 6,164,480 | 25 | 0.9999959445 | 1 | 0.00534759 | 0.000768508 | this work |
| R_oracle vs R_exact_contract | 6,164,480 | 0 | 1.0 | 0 | 0.0 | 0.0 | this work |

Direct B0/B1 capture: job `f01_oracle_b1_quant` (submitted to state-v16 v16q, exit 0, 2.6 s),
`results/b0_b1_quant_2310.npz`; its B0 scales equal the recorded `block_level.npz::sf` for all 48,160 blocks;
B0 vs B1 = 0 mismatch; oracle-vs-B1 details = same 25 elements as §4.

**Frozen threshold reading, verbatim (no PASS declared):**

- Under R_exact as implemented (torch): 4 activation-level items PASS on the 2310 capture (as v1.5 reported);
  forced replay remains FAIL (v1.5: top1 0.9617382 < 0.99, relL2 0.0597326 > 0.01).
- Under R_oracle (true single RNE): **scale_relative_diff FAIL and dequant_relative_l2 FAIL** on both B0 and B1
  (same 25-code / 1-scale-block event). code agreement / code max diff PASS.
- B1 does not fix the oracle-vs-B0 divergence: B1 == B0 on all 6,164,480 codes and scales.
- GEMV same-quant metric for B1 and all forced-replay numbers under R_oracle are **unmeasured** here
  (v1.5 B0 GEMV record: 165/165 bit-exact, relL2 0.0; lead's B1_QUANT_VERIFY has no GEMV block).

### 5.4 Metric definitions and checks (`checks.py`)

All read `kernel_tolerance.json` verbatim:

- `scale_relative_diff = max_b |s_ref[b]−s_test[b]| / max(s_ref[b],1e-30)` (reference in denominator; reverse also computed).
- `quant_code_exact_agreement = 1 − #mismatch/#codes`; `quant_code_max_abs_diff = max |q_ref−q_test|`.
- `dequant_relative_l2` per activation = `‖q_ref·s_ref − q_test·s_test‖₂ / max(‖q_ref·s_ref‖₂,1e-30)`; reported max over activations.
- GEMV (same quantized input): reference = exact integer per-128-block dot in int64 → float64 `dot·xs·ws` sum → bf16;
  `gemv_bf16_exact_agreement = fraction of equal bf16 output bits`; `gemv_relative_l2` from float outputs.
  API: `checks.gemv_blockwise_reference`, `checks.gemv_metrics` (needs a kernel output, not measured here).
- forced replay: threshold fields `forced_replay_rb_top1_agreement_min=0.99`, `relative_l2_max=0.01`; only the
  v1.5 record exists (FAIL); B1/oracle replay is the lead's arm.

## 6. The 1 / 24,657,920 residual and propagation

Recorded (v1.5, E): 4 extension requests × 2310 calls = 24,657,920 codes, corrected-reference (torch) vs B0 =
**1** mismatch in `zh_short` (`B_p031_c0`), 0 in the other 3; combined 1/30,822,400. The v1.5 run crashed before
saving `extended_captured_*.npz` or the mismatch detail, so **request/step/layer/module/block/channel/input/
intermediate/reference code of that single element remain unmeasured**. No extended captured inputs exist.

What this work adds:

- The comparison that produced the “1” was R_exact-as-implemented (torch double-rounding), not R_oracle.
  We now know R_oracle differs from that reference on 25/6,164,480 codes in one capture (64 rotation values).
  If the extension inputs were compared to the single-RNE oracle, the expected count would be of order 4×25 ≈100
  (not measured: inputs absent); the recorded “1” is not an oracle result.
- Two distinct boundary mechanisms are now quantified on the 2310 capture: (i) fp64→f32→bf16 double rounding
  (64 rot values / 25 codes, this report); (ii) fp32-butterfly-vs-exact rotation (E recorded 7 bf16 values,
  0 code flips on 2310 calls). The recorded extended 1-mismatch is of class (ii) per v1.5 (exact-vs-kernel), but
  without the input we cannot name its seq/key/block/channel.
- Propagation: E's forced replay (R_exact vs B0, B_p187_c0, 9435 steps) shows activation-level residuals do
  propagate to logits: first nonzero logit diff at step 27, first top1 divergence at step 210, top1 0.96174
  (FAIL), relL2 max 0.05973 (FAIL). For the single extended mismatch no replay exists.
- Our 25 oracle-vs-B1 diffs sit at capture steps 3,5,6,9,11,12 (earliest seq 512 = step 3, `2.down`, abc) — earlier
  than the R_exact-vs-B0 logit divergence step 27 — but whether they change logits requires a dedicated R_oracle
  replay (lead); it is **not measured**. No new replay/logits claim is made here.

- **Immediate GEMV output effect (CPU estimate, actual weights).** For each of the 10 affected calls we loaded that
  module's int8 weight / weight_scale from `models_int8/yue2-3b/ar_int8.safetensors` and ran the same-quant-input GEMV
  reference for the B0 and oracle code vectors (both the v1.5 exact-blockwise float64 reference and an emulation of
  the B0 kernel fp32 lane-accumulation order; they agree to within 1 output element). The immediate bf16 GEMV output
  differs in **143–467 of 1024–2048 output channels** per affected call: seq 1523 `6.o` 467/2048 (rel L2 5.881e-4,
  max abs 2.60e-4), seq 983 `26.down` 233/2048 (max abs 4.09e-3), seq 1645 `27.k` 143/1024 (max abs 1.90e-3).
  So the 25 code diffs are **not inert**: they change the affected module outputs at baseline and enter the residual
  stream. Whether they change final logits/top-1 is a replay question and is **not measured** here.
  Files: `immediate_gemv_effect.py`, `immediate_gemv_effect_exactblock.py`, `results/immediate_gemv_effect*.json`.

## 7. Files

All under `F/analysis/f01_ref_v16/`:

- `r_oracle.py` — exact integer oracle (the core deliverable); `r_oracle.oracle_quantize_blocks/calls`;
  `selftest_oracle.py` — brute-force Fraction self-test; `semantics_audit.py` → `results/semantics_audit.json`.
- `reference_impls.py` — R_exact contract (numpy), R_exact as-implemented (torch), R_legacy (CPU approx),
  legacy-scale counterfactual; `checks.py` — metric/threshold definitions; `oracle_api.py` — lead-facing API.
- `validate_capture_2310.py`, `build_capture_details.py`, `analyze_oracle_findings.py` → `results/oracle_vs_exact_*.json`,
  `oracle_vs_exact_2310_percall.jsonl`, `oracle_vs_exact_25_details.json`, `oracle_vs_exact_10blocks.json`.
- `b1_oracle_capture.py` + `job_b1_oracle_capture.sh` → `results/b0_b1_quant_2310.npz`, `compare_b0_b1_oracle.py` →
  `results/oracle_vs_b0_b1.json`; `assemble_pair_matrix.py` → `results/f01_pair_matrix.json`, `results/f01_sha_manifest.json`.
- `matrix_spec.py`, `run_matrix.py` → `results/matrix_cases.jsonl|.csv`, `matrix_summary.json`,
  `matrix_reference_outputs.npz`, `matrix_mismatch_details.json`; `build_coverage.py` → `matrix_coverage.json`.
- `repro/repro_oracle_vs_exact_double_rounding.py` + two case JSONs (minimal reproducer).
- `results/oracle_2310_reference.npz` — oracle codes/scale/amax/rot_u16 for the 2310 capture (lead reuse).
- `ORACLE_API.md` — API usage for lead; this report is `F/V16_F01_REFERENCE_REPORT.md`.

## 8. Limitations / unmeasured / blockers

- **No new overall F01 PASS**: under R_oracle the 2310-call activation comparison fails scale (5.35e-3) and
  dequant (7.69e-4). Under R_exact-as-implemented it passes (v1.5), but that reference is not single-rounding.
  This is a reported discrepancy, not a threshold change; thresholds untouched.
- 4-request extension inputs and their single mismatch detail: unmeasured (never saved).
- B1 GEMV same-quant metrics, B1/R_oracle forced-replay, 3 independent trajectories: not in this report.
- short/medium/long coverage: only long (en, p187) has captured inputs; no medium captured; labels are v1.5 names.
- GPU usage in this task: exactly one v16q job `f01_oracle_b1_quant` (exit 0, 2.6 s) — the direct B0/B1
  activation-quant capture. Everything else is CPU-only (no HIP kernel, oracle never calls a kernel).
- No files outside `F/analysis/f01_ref_v16/**` and this report were modified; E/D/lead files untouched.

