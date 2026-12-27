# V16 F01 — Extended 4-request capture (24,657,920 codes), R_oracle validation, and localization of the 1/24,657,920 residual

- **Campaign:** YUE2-INT8-1.6-RX7900XTX-BLOG-FINAL
- **Task:** task-6 continuation (F01.3 = existing extension 4 requests; residual localization)
- **Owner:** f01-oracle
- **Date (UTC):** 2026-12-27
- **Predecessor report:** `V16_F01_REFERENCE_REPORT.md` (main 2310-call capture; all thresholds unchanged)
- **GPU job:** `f01_oracle_extended_capture` (v16q priority 1000, timeout 3600): exit 0, wall 31.594 s, acquired 2026-12-27T04:27:10Z, finished 04:27:41Z.
- **Deliverable JSON:** `analysis/f01_ref_v16/results/extended_capture_results.json`

## 0. Bottom line

1. All four predeclared slots were recaptured on GPU (same path as v1.5): **B_p031_c0, B_p022_c0, B_p120_c0, B_p101_c0**, 2310 calls each → **9240 calls / 24,657,920 codes / 192,640 blocks**. Captured `x_u16` plus K/key/phase/step metadata are saved (4 npz, 49.3 MB total), and quant outputs for R_exact, R_legacy, B0, B1.
2. The v1.5 partial record is reproduced exactly: **R_exact vs B0 = 1** (only B_p031_c0), 0/0/0 in the others; R_legacy vs B0 per slot = 728/707/797/864 (total 3096) = v1.5 record. So the capture is faithful.
3. **The single residual is localized**: slot **B_p031_c0** (zh_short), **step 3** (0-based; abc), seq 577, layer **13**, module **13.down**, K=6144, **block-in-call 8**, **channel-in-block 126**, flat index 1150 (global 1539198): **R_exact code 70 → B0 code 71**.
4. **B1 eliminates the residual**: R_exact vs B1 = **0 / 24,657,920** codes (also 0 scales, deq 0.0); B0 vs B1 = 1 (the same element). At the residual element B1 code = 70 = R_exact = R_oracle.
5. **Mechanism is the fp32 butterfly boundary, not double rounding**: the exact rotation `147639492343/1099511627776 = 0.1342773360584` lies **7.69e-9 below** the bf16 midpoint `0.13427734375`. True single RNE (R_oracle) and R_exact both give bf16 `0.1337890625` (u16 15881), quotient 70.441 → code 70. The B0 fp32 butterfly gives pre-bf16 **exactly the midpoint** `0.13427734375` → tie-to-even picks the upper even bf16 `0.134765625` (u16 15882) → quotient 70.955 → code 71. The kernel-butterfly emulation reproduces all 128 block codes exactly and differs from the oracle at only column 126 of that block.
6. **R_oracle over all 24,657,920 codes**: vs R_exact **143** code diffs (agreement 0.9999942006, max diff 1), vs B0 **144** (=143 + the residual), vs B1 **143**. Root cause of the 143: the same torch f64→f32→bf16 double rounding found on the main capture — 310 rotated bf16 diffs, 3 scale-diff blocks, 72 code blocks; scale max rel **0.00751879**, dequant rel L2 max **0.00221836** (worst call seq 5530, B_p120_c0 14.o).
7. **Propagation evidence:** for the residual call (13.down, N=2048 outputs) the immediate GEMV bf16 output differs in **199/2048** channels (max abs 3.042e-4, rel L2 1.68e-4; blockwise and kernel-order references agree); R_exact vs B1 = 0, B0 vs B1 = 199. The residual is not inert at the module output; whether it changes logits requires a replay (not measured).
8. No thresholds were changed; no new PASS declared. Under R_oracle both B0 and B1 fail the same two activation thresholds (scale, dequant) as on the main capture; code agreement/max-diff pass.

## 1. Capture protocol and artifacts

`extended_capture.py` (job `job_extended_capture.sh`) is a copy/adaptation of `E/analysis/f04/f04_extended_verify.py`: env `SGLANG_YUE2_INT8=1`, `SCOPE=all`, `LM_HEAD=0`, `KEEP_BF16=*.v,17.down,9.down,16.down`, `FUSED_QUANT=1`, `JIT_GEMV=1`, quant ref default `exact`; same `SongRequest(... cot='full', seed=831001, ...)` substitution, first 8 abc tokens + 2 transition (`ABC_END`, `MUSIC_START`) + first 4 semantic = 14 steps, hooks on the 165 Int8H128Linear modules. Added: phase/step recorded in each capture; per-slot `x_u16`, K, key, phase, step, seq, offset saved.

For every captured activation the GPU job stores:

| semantics | call | sha / identity |
|---|---|---|
| R_exact | `m._quantize_activation(x, h)` | v1.5 corrected (torch f64→bf16 as implemented) |
| R_legacy | `m._quantize_activation_legacy(x, h)` | v1.4 author path |
| B0 | `m._module().quantize_act_h128(...)` | `yue2_int8_block_gemv_12c4e7fc6b19df56` |
| B1 | clean extension `yue2_int8_block_gemv_b1_clean_f4036ff9` from `B1_BUILD_MANIFEST.json` | so sha `6f0f6a47d8b65ba480c37ce2e2d8101f1bc4515ca7df6b1c4ae9410c345b2d9d`, source sha `f4036ff93eb2f8d8ef3f34c1ac0f5acdf41148dd4cdff7eba89187a4d14531a3` |

`hc = m._H128_COEFF = 0.08837890625`; B1 loaded with importlib exactly as in lead's `B1_QUANT_VERIFY.json`. B1 was used as a separate quantizer arm on the captured `x` (same call as lead's quant verify); the model arm itself stayed R_exact. B0 likewise was the production `m._module()`.

Counts per slot: calls 2310, codes 6,164,480, blocks 48,160; phases abc 1320 / transition 330 / semantic 660; steps 14 × 165. Total: **9240 calls / 24,657,920 codes / 192,640 blocks** (equals the v1.5 extension total).

Files:
- `extended_captured_{slot}.npz` — `x_u16` (flat), K, key, phase, step, seq, offset (4 files, ~7.5 MB each; 49.3 MB).
- `results/extended_quant_{slot}.npz` — q_exact/s_exact, q_legacy/s_legacy, q_b0/s_b0, q_b1/s_b1.
- `results/extended_per_call.jsonl` — 9240 call records (seq, slot, slot_seq, step, phase, key, layer, alias, K, offsets).
- `results/extended_oracle_reference.npz` — R_oracle codes/scale/amax/rot_u16 for all 24,657,920 codes (47.6 MB).
- `results/extended_capture_gpu_summary.json`, `results/extended_capture_results.json` (main deliverable), `results/extended_rootcause.json`, `results/extended_residual_kernel_rotation.json`, `results/extended_residual_propagation.json`.

Key hashes: `extended_captured_B_p031_c0.npz` `761a8117…`, B_p022_c0 `1774402c…`, B_p120_c0 `e74b3a07…`, B_p101_c0 `f06e4653…`; `extended_oracle_reference.npz` `59e87f11…`; `extended_capture_results.json` `84fd45a5…`; full list in `results/f01_extended_sha256.txt` (created with this addendum).

### 1.1 Validation against the v1.5 partial record

| slot | label | recorded R_exact-vs-B0 | our R_exact-vs-B0 | recorded legacy-vs-B0 | our legacy-vs-B0 |
|---|---|---:|---:|---:|---:|
| B_p031_c0 | zh_short | 1 | **1** | 728 | **728** |
| B_p022_c0 | zh_long | 0 | 0 | 707 | **707** |
| B_p120_c0 | en_short | 0 | 0 | 797 | **797** |
| B_p101_c0 | en_long | 0 | 0 | 864 | **864** |
| total | | 1 | **1** | 3096 | **3096** |

`v15_partial_validation` in `extended_capture_results.json`; all four slots `matches: true`. Also validated: recomputed exact scale equals captured `s_exact` for 192,640/192,640 blocks; the emulated kernel-butterfly codes equal captured B0 codes for **24,657,920/24,657,920** codes.

## 2. Pair results on all 24,657,920 codes

| pair | mismatch | agreement | maxdiff | scale max rel | dequant relL2 max |
|---|---:|---:|---:|---:|---:|
| R_exact vs B0 | **1** | 0.9999999594 | 1 | 0.0 | 1.96597e-4 |
| R_exact vs B1 | **0** | 1.0 | 0 | 0.0 | 0.0 |
| B0 vs B1 | **1** | 0.9999999594 | 1 | 0.0 | 1.96596e-4 |
| R_oracle vs R_exact | **143** | 0.9999942006 | 1 | **0.00751879** | **0.00221836** |
| R_oracle vs B0 | **144** | 0.9999941601 | 1 | 0.00751879 | 0.00221836 |
| R_oracle vs B1 | **143** | 0.9999942006 | 1 | 0.00751879 | 0.00221836 |
| R_legacy vs B0 | 3096 | 0.9998744420 | 1 | 0.00714285 | 0.00255382 |
| R_legacy vs B1 | 3095 | 0.9998744825 | 1 | 0.00714285 | 0.00255382 |

Per-slot mismatch (R_oracle-vs-B1 = same as R_oracle-vs-R_exact):

| slot | R_exact vs B0 | R_exact vs B1 | B0 vs B1 | R_oracle vs R_exact | R_oracle vs B0 | R_oracle vs B1 |
|---|---:|---:|---:|---:|---:|---:|
| B_p031_c0 | 1 | 0 | 1 | 22 | 23 | 22 |
| B_p022_c0 | 0 | 0 | 0 | 16 | 16 | 16 |
| B_p120_c0 | 0 | 0 | 0 | 41 | 41 | 41 |
| B_p101_c0 | 0 | 0 | 0 | 64 | 64 | 64 |
| total | 1 | 0 | 1 | 143 | 144 | 143 |

Worst for R_oracle-vs-B1 (and vs R_exact): dequant relL2 **0.00221836** at seq 5530, B_p120_c0, `14.o`, layer 14, abc (K=2048); scale max rel **0.00751879** at block 115299, seq 5530, `14.o`, block-in-call 3 (oracle scale 0.00409079716 vs exact 0.00406003930).

The 3 scale-diff blocks are: 115299 (seq 5530, B_p120_c0 14.o abc), 146897 (seq 7047, B_p101_c0 20.q abc step 0, bic 1), 146913 (seq 7048, B_p101_c0 20.k abc, step 0, bic 1; rel 0.00571437 each).

Threshold reading (frozen thresholds): under R_oracle, code agreement PASS (≥0.999), maxdiff PASS (≤1), **scale_relative_diff FAIL (7.52e-3 > 1e-6), dequant_relative_l2 FAIL (2.22e-3 > 1e-4)** — same as the main capture. Under R_exact (torch) the record is 1 mismatch (B0) / 0 (B1) and `dequant_relative_l2_max` for the single residual is 1.96597e-4 (>1e-4) → also a threshold FAIL for R_exact-vs-B0 on this extended set. R_exact-vs-B1 is exact 0/0/0/0. GEMV same-quant metrics for B1 and forced replay remain unmeasured here.

## 3. The 1/24,657,920 residual, localized

| field | value |
|---|---|
| request/slot | **B_p031_c0** = zh_short |
| global code index | 1539198 |
| slot seq | 577 (of 2310) |
| step | **3** (0-based, of 14; abc phase) |
| layer / module | **13** / **13.down** (layer 13, mlp.down_proj) |
| K | 6144 |
| block-in-call | **8** (global block 12024) |
| channel-in-block | **126** |
| call flat index | 1150 |
| reference code (R_exact) | **70** |
| actual code (B0) | **71** |
| B1 code | **70** |
| R_oracle code | **70** |
| scale (all: R_exact = B0 = B1 = oracle) | 0.0018992987461388111 |
| amax (R_exact = oracle) | 0.2412109375 |
| exact rotation rational | 147639492343 / 1099511627776 = 0.1342773360584033 |
| bf16 midpoint | 0.13427734375 |
| exact − midpoint | **−7.6915967e-9** (below) |
| R_exact / R_oracle bf16 rot | 0.1337890625 (u16 15881) → quot 70.4413 → code 70 |
| B0 kernel pre-bf16 rot | **0.13427734375 (exactly the midpoint)** |
| B0 kernel bf16 rot | 0.134765625 (u16 15882) → quot 70.9555 → code 71 |
| block rot diffs (kernel emu vs oracle) | 1, only col 126 |

Mechanism: the exact fp64-valued rotation is a hair (7.69e-9) below the bf16 midpoint, so true single RNE and the torch R_exact both round down (0.1337890625) and get code 70. The B0 fp32 butterfly sum rounds to exactly the midpoint 0.13427734375 (float32), and ties-to-even picks the upper even bf16 0.134765625 → quotient 70.955 → code 71. This is the fp32-butterfly boundary class (E recorded 7 such bf16 diffs in the main capture, 0 code flips); on the extended 24.66M codes it yields exactly this one code flip.

**B1 outcome (measured)**: R_exact vs B1 = **0** mismatches over 24,657,920; B0 vs B1 = **1** (this element); at the element B1 = 70 = R_exact = R_oracle. So **B1 eliminates the v1.5 residual exactly**. It does not eliminate the separate 143-code double-rounding class (oracle-vs-B1 remains 143 = oracle-vs-R_exact).

Reproducer data: `repro/extended_residual_block_u16.npy` (128 u16 input block), full detail in `extended_capture_results.json::residual_R_exact_vs_B0.element_0` (includes the 128 u16 values) and `extended_residual_kernel_rotation.json`; the kernel-butterfly emulation is in `refine_extended_residual.py`.

## 4. R_oracle over 24,657,920 codes: counts and root cause

- R_oracle was run on all 24,657,920 codes (192,640 blocks); `extended_oracle_reference.npz` stores its codes, scale, amax, rot_u16. vs R_exact: **143** code diffs in **72 blocks** (agreement 0.9999942006, max diff 1); vs B0: 144 = 143 + the residual; vs B1: 143.
- Double-rounding mechanism confirmed by independent rotation recomputation: torch exact rotation vs oracle rotation differs at **310** values (per slot 75/65/65/105) → the 143 code diffs; **3** blocks have an amax/scale change (list in §2; max rel 7.52e-3).
- Kernel fp32-butterfly emulation (validated: its codes equal captured B0 codes for all 24,657,920) differs from oracle rotation at **339** values (80/69/72/118); vs torch exact rotation at **33** values (main capture had 7). Those 33 produce only **1** code diff: the localized residual (`kernel-vs-exact` code diffs 1 in 1 block).
- Phase split of the 143 oracle-vs-exact diffs: abc 119, transition 11, semantic 13; by step: 0:50, 1:7, 2:6, 3:8, 4:2, 5:35, 6:7, 7:4, 8:5, 9:6, 10:2, 11:7, 12:4. Per slot: 22/16/41/64.
- Worst oracle-vs-B1 scale/dequant = same as §2: scale 7.52e-3 (block 115299), dequant 2.22e-3 (seq 5530).

## 5. Propagation evidence for the residual

Using the actual `model.layers.13.mlp.down_proj` int8 weights/weight_scale from `models_int8/yue2-3b/ar_int8.safetensors` (N=2048, K=6144), the same-quant-input GEMV reference for the R_exact quant vector vs the B0 quant vector gives (both the v1.5 exact-blockwise float64 reference and the B0 fp32 lane-accumulation-order emulation agree on the count):

| pair (13.down, seq 577) | bf16 outputs differ | max abs diff | rel L2 |
|---|---:|---:|---:|
| R_exact vs B0 | **199 / 2048** | 3.042e-4 | 1.684e-4 |
| R_exact vs B1 | 0 / 2048 | 0 | 0 |
| B0 vs B1 | 199 / 2048 | 3.042e-4 | 1.684e-4 |

So the single code flip is not inert: it changes 199 of 2048 immediate module outputs and enters the residual stream. Whether it changes final logits/top-1 needs a forced replay (not measured here; lead). Note the main capture's 25 oracle-vs-B0 code diffs likewise changed 143–467/1024–2048 immediate outputs per affected call.

## 6. Commands (repro)

```
# GPU: v16q job f01_oracle_extended_capture -> job_extended_capture.sh -> python3 extended_capture.py
python3 analyze_extended.py                  # oracle over 24.66M + pair results + residual localization
python3 refine_extended_residual.py          # kernel butterfly emulation + boundary geometry
python3 extended_residual_propagation.py     # immediate GEMV effect (13.down)
python3 extended_oracle_rootcause.py          # rotation/scale diff counts over 24.66M
```

## 7. Limitations

- Activation-quant capture only (no logits replay): propagation is measured to the immediate module GEMV output.
- The capture is one repeat; it reproduces all v1.5 aggregates exactly (1 corrected mismatch, legacy 3096) and the kernel-butterfly emulation reproduces all B0 codes, but no independent repeat capture was done.
- GEMV same-quant metrics for B1 and forced-replay numbers: still unmeasured in this addendum.
- No thresholds changed; no new PASS declared.

