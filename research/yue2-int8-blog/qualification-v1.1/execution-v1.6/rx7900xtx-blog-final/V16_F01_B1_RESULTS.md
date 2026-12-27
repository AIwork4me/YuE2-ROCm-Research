# F01 — INT8 B1 kernel: actual execution, numerics and cross-reference qualification (v1.6)

**Status: B1 actually compiled, loaded, dispatched and full-replay verified on the RX 7900 XTX (gfx1100).** B1 is bit-identical to the v1.5 corrected-as-implemented reference R_exact across all 9,435 replay steps and all 24,657,920 extended-capture codes. However, the independent exact R_oracle exposes a double-rounding defect in R_exact: B0 and B1 both inherit it and fail two of four inherited activation thresholds against R_oracle. B2 (`F/V16_F03_B2_REPORT.md`) matches R_oracle exactly but fails the inherited thresholds (and forced replay) against R_exact. **No candidate passes every reference simultaneously; thresholds were not relaxed; no blanket INT8 numerical-qualification PASS is declared.**

Thresholds: `D/environment/kernel_tolerance.json` sha256 `c5624b49…` verbatim. All comparisons below are measured; none is inferred except where marked unmeasured.

## 1. Build, actual execution and identity

- B1 clean extension: `f4036ff93eb2f8d8ef3f34c1ac0f5acdf41148dd4cdff7eba89187a4d14531a3` source; `.so` sha256 `6f0f6a47d8b65ba480c37ce2e2d8101f1bc4515ca7df6b1c4ae9410c345b2d9d`; device code sha256 `bfa419f8b600c3029d0ac556140bad50350788d5257550502bdda292608bc26c`; gfx1100.
- B1 audit extension (distinct name/build/cache, adds device-side dispatch counters only): source `72145cf472a36d4368d61b5217beecaee1d2e83e7c26889860f134a7a14c114b`, `.so` `a0eb519f50f57bf10c0bdd5bb25b497f75f7c69383905112a25af99ff1b83226`, device code `d6effd9f1647a41c44d2f5bfaeac2727fb3108658464b7f71f444b0bfb15a0bd`.
- Compiler: AMD clang 24.0.0git / HIP 7.16.26385; flags `-O3 -D__HIP_PLATFORM_AMD__=1 --offload-arch=gfx1100` (cflags `-O2`). Full manifest: `analysis/f01_v16/B1_BUILD_MANIFEST.json`.
- Static gfx1100 ISA: **16 `v_dot4_i32_i8`** in each clean/audit GEMV kernel; both `gemv_int8_block_kernel` and `quantize_act_h128_kernel` present. Static ISA count only — dynamic per-instruction count was not measured; this is not WMMA.
- B1 was loaded **instead of B0**: B0 extension name is absent from `/proc/self/maps`; B1 extension is present. The loaded module name and path were asserted against the build manifest before model load. No function-level monkeypatch was used; `int8_h128._MODULE` was installed before model load and `resolve_quant_dispatch(force=True)` reported the B1 extension name/path.
- Full forced replay used original sequence: 9,435 steps; sequence sha256 `d2df21dbecb3d6c7f2c370b5a45e86974f9600bd25bb260bb6f1a75e4672c71f`, prefix sha256 `a8c732be56f14030a746f90c045c6629e3e1464a9ced66e7240ee3c03a37d74b`; `is_full_official_sequence=true`, actual request seed 831188. B0 was not loaded in this process.
- **Device-side execution counters** reset after prefill and read after 9,434 graph steps: quant blocks 24,000,096 = 2,544×9,434; quant launches 1,028,306 = 109×9,434; GEMV blocks 317,586,176; GEMV launches 1,556,610 = 165×9,434. All equal the program-derived expectations exactly. This proves actual B1 quantization and GEMV dispatch during graph replay.

## 2. Activation-level numerics on the original 2310-call capture (6,164,480 codes / 48,160 blocks)

| comparison | codes | code mismatch | code agreement | max code diff | scale rel max | dequant rel L2 max |
|---|---:|---:|---:|---:|---:|---:|
| R_legacy vs B0 | 6164480 | 668 | 0.999891637251 | 1 | 1.05871e-07 | 0.00151846 |
| R_exact vs B0 | 6164480 | 0 | 1 | 0 | 0 | 0 |
| R_oracle vs B0 | 6164480 | 25 | 0.999995944508 | 1 | 0.00534759 | 0.000768508 |
| R_exact vs B1 | 6164480 | 0 | 1 | 0 | 0 | 0 |
| R_oracle vs B1 | 6164480 | 25 | 0.999995944508 | 1 | 0.00534759 | 0.000768508 |
| R_legacy vs B1 | 6164480 | 668 | 0.999891637251 | 1 | 1.05871e-07 | 0.00151846 |
| B0 vs B1 | 6164480 | 0 | 1 | 0 | 0 | 0 |
| R_oracle vs R_exact | 6164480 | 25 | 0.999995944508 | 1 | 0.00534759 | 0.000768508 |

Threshold checks (scale <=1e-6, code agreement >=0.999, max code diff <=1, dequant <=1e-4):

- R_legacy vs B0: scale_relative_diff_ok=PASS, quant_code_exact_agreement_ok=PASS, quant_code_max_abs_diff_ok=PASS, dequant_relative_l2_ok=FAIL
- R_exact vs B0: scale_relative_diff_ok=PASS, quant_code_exact_agreement_ok=PASS, quant_code_max_abs_diff_ok=PASS, dequant_relative_l2_ok=PASS
- R_oracle vs B0: scale_relative_diff_ok=FAIL, quant_code_exact_agreement_ok=PASS, quant_code_max_abs_diff_ok=PASS, dequant_relative_l2_ok=FAIL
- R_exact vs B1: scale_relative_diff_ok=PASS, quant_code_exact_agreement_ok=PASS, quant_code_max_abs_diff_ok=PASS, dequant_relative_l2_ok=PASS
- R_oracle vs B1: scale_relative_diff_ok=FAIL, quant_code_exact_agreement_ok=PASS, quant_code_max_abs_diff_ok=PASS, dequant_relative_l2_ok=FAIL
- B0 vs B1: scale_relative_diff_ok=PASS, quant_code_exact_agreement_ok=PASS, quant_code_max_abs_diff_ok=PASS, dequant_relative_l2_ok=PASS

The 25 oracle-vs-B0/B1 code differences are in 10 blocks / 10 calls: seq 512,620,983,1043,1084,1523,1644,1645,1903,2138. Worst: seq 1523, `6.o`, transition, block 31765 (block-in-call 5): amax 0.09130859375→0.091796875; scale 0.0007189653→0.0007228100; 16 of 25 code flips. Root cause: torch float64→bfloat16 routes via float32 → double rounding at 64 rotated values. See `V16_F01_REFERENCE_REPORT.md`.

## 3. Extended four-request capture (9,240 calls / 24,657,920 codes / 192,640 blocks)

Slots `B_p031_c0` (zh), `B_p022_c0` (zh), `B_p120_c0` (en), `B_p101_c0` (en); all 14 steps each, 2310 calls per slot, phase 1320/330/660. Self-captured at F; inputs saved (`analysis/f01_ref_v16/extended_captured_*.npz`, 49.3 MB). v1.5 partial counts reproduced exactly: R_exact-vs-B0 1/0/0/0; R_legacy-vs-B0 728/707/797/864=3096.

| comparison | codes | code mismatch | code agreement | max code diff | scale rel max | dequant rel L2 max |
|---|---:|---:|---:|---:|---:|---:|
| R_exact vs B0 | 24657920 | 1 | 0.999999959445 | 1 | 0 | 0.000196597 |
| R_exact vs B1 | 24657920 | 0 | 1 | 0 | 0 | 0 |
| B0 vs B1 | 24657920 | 1 | 0.999999959445 | 1 | 0 | 0.000196596 |
| R_oracle vs B1 | 24657920 | 143 | 0.999994200646 | 1 | 0.00751879 | 0.00221836 |
| R_oracle vs B0 | 24657920 | 144 | 0.999994160091 | 1 | 0.00751879 | 0.00221836 |
| R_oracle vs R_exact | 24657920 | 143 | 0.999994200646 | 1 | 0.00751879 | 0.00221836 |
| R_legacy vs B0 | 24657920 | 3096 | 0.999874441964 | 1 | 0.00714285 | 0.00255382 |
| R_legacy vs B1 | 24657920 | 3095 | 0.999874482519 | 1 | 0.00714285 | 0.00255382 |

R_exact-vs-B0 fails dequant (1.96597e-4>1e-4) already on the extended set; R_exact-vs-B1 is 0/0/0/0. Under R_oracle, B1 has 143 code diffs (agreement 0.9999942006, maxdiff 1, pass), scale max rel 0.00751879 and dequant rel L2 max 0.00221836 (both FAIL). This is the same double-rounding class (310 rotation diffs, 3 scale blocks, 72 code blocks), not the fp32 butterfly residual.

### 3.1 Localization of the v1.5 1/24,657,920 residual

Exact: `B_p031_c0` zh, step 3 (abc), global seq 577, layer 13, module `13.down`, K=6144, block-in-call 8 (global block 12024), channel 126, flat index 1150 (global 1539198): R_exact code 70 → B0 code 71; B1 code 70; oracle code 70; scale equal 0.0018992987461388111; amax 0.2412109375. Exact rotated value 147639492343/1099511627776 = 0.1342773360584033 is 7.69e-9 below the bf16 midpoint 0.13427734375 → RNE 0.1337890625 → code 70. B0’s fp32 butterfly lands exactly on the midpoint and ties-to-even selects the upper even bf16 → code 71. **B1 eliminates this residual: R_exact-vs-B1 = 0/24,657,920.** Immediate GEMV propagation: 199/2048 bf16 outputs of 13.down differ for B0; B1 is 0 difference.

## 4. Synthetic boundary matrix (126 deterministic cases, 403,968 codes, 3,156 blocks) and GEMV

B1 equals R_exact on 403,968/403,968 codes (all 126 cases). Against R_oracle: 2 code differences (agreement 0.9999950491; maxdiff 1; dequant max 5.8045e-4 FAIL; scale 0). B0 has the same 2 vs oracle. Matrix covers all-zero, tiny/clamp, extremes, wide exponent, boundary, exact-half ties, random stress; 638 exact ties → 0 RNE violations. Audit counters: 3,156 blocks / 126 launches exactly.

GEMV same-quantized-input verification, 165/165 modules, first 16 rows each: B1 vs blockwise exact reference exact agreement min 1.0, max_abs 0.0, relative L2 0.0; B0 the same; B1 vs B0 same quantized input exact 1.0 (max_abs 0, relL2 0). Thresholds PASS. Full record: `analysis/f01_v16/B1_GEMV_VERIFY.json`.

## 5. Forced replay (full B_p187_c0 9,435 steps)

| comparison | top1 agreement | top5 overlap | rel L2 mean | median | P95 | max | max abs | first nonzero | first top1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| R_exact vs B1 | 1.000000 | 1.000000 | 0 | 0 | 0 | 0 | 0 | none | none |
| R_exact vs B0 (strict np.argmax) | 0.977424 | 0.970323 | 0.0081686 | 0.0067540 | 0.0176414 | 0.0597326 | 0.796875 | 27 | 728 |

**R_exact vs B1: top1 = 1.0 (9,435/9,435), top5 overlap 1.0, every relative L2 = 0, max abs diff 0, zero first divergence → PASS the unchanged forced-replay thresholds (>=0.99 and <=0.01).** R_exact vs B0 fails: strict argmax top1 0.977424 (213 mismatches), relative L2 max 0.059733, first nonzero 27. The v1.5 value 0.961738/first 210 was a top_rows/argpartition tie-ordering artifact (see F02 tie audit); at step 210 both canonical argmax values are 91 (max 22.0 tied with 96750). B0 vs B1 reproduces B0-vs-R_exact; the B1 change is causal.

## 6. Conclusion / scope

- **B1 actually executed** and is defensively the best candidate under the v1.5 corrected-as-implemented reference: all measured activation thresholds PASS at 2310 and extended 24.66M capture, GEMV PASS, full replay bit-identical, dispatch counters exact.
- **Independent mathematical R_oracle:** B1 fails scale_relative_diff_max (0.00535 main / 0.00752 extended) and dequant_relative_l2_max (7.69e-4 / 2.22e-3). B0 behaves the same. The flaw is R_exact’s float64→float32→bf16 double rounding, not an INT8 GEMV error. The R_legacy comparison remains FAIL (668 mismatches, dequant 0.001518) as inherited.
- **B2** (true single-RNE from float64) is exact vs R_oracle (0 diff; 126/126 matrix) but FAIL vs R_exact and FAIL forced replay (top1 0.973079, relative L2 max 0.061319). Not adopted.
- **No blanket INT8 numerical qualification PASS**: no candidate passes both R_exact and R_oracle; thresholds were not changed. Production stays B0; see `F/V16_F03_B2_REPORT.md` and FINAL_ACCEPTANCE for gate decision.
- Unmeasured: an R_oracle full forced replay (activation-level oracle was measured; no independent oracle runtime path was claimed); B2 independent trajectories/repeatability; per-instruction dynamic DOT4 counts.

Evidence: `analysis/f01_v16/B1_QUANT_VERIFY.json`, `B1_SYNTHETIC_MATRIX_VERIFY.json`, `B1_GEMV_VERIFY.json`, `B1_ISA_VERIFICATION.json`, `B1_BUILD_MANIFEST.json`, `F01_B1_SUMMARY.json`, `forced_replay/B1_audit/worker_result.json`, `analysis/f02_v16/compare_R_B1.json`; `V16_F01_REFERENCE_REPORT.md`, `V16_F01_REFERENCE_EXTENDED.md`.
