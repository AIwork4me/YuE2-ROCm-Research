# V16 F11 — Independent numeric claim audit (F01/F02/F03 and the blog-claims draft)

- **Campaign:** YUE2-INT8-1.6-RX7900XTX-BLOG-FINAL
- **Audit date (UTC):** 2026-12-27
- **Auditor:** f01-oracle (independent read-back of the four documents against their JSON/CSV evidence)
- **Scope:** `V16_F01_B1_RESULTS.md`, `V16_F02_DIVERGENCE_REPORT.md`, `V16_F03_B2_REPORT.md`, `analysis/f11_v16/drafts/v16_blog_claims_draft.md`
- **Method:** read-only. Every value below was compared with the named source JSON/CSV (and where practical recomputed from raw arrays: logits via mmap, caps.npz, quant.npz, safe file hashes). No thresholds changed; no other file was edited. This file is the only output.
- **Verdict counts (this table):** 98 checks: 97 PASS, 1 FAIL, 0 MISSING (a 99th lead-flagged item “945/2310” is not a claim in these documents; see §8)

Documents audited (sha256, bytes):

| document | sha256 | bytes |
|---|---|---:|
| `V16_F01_B1_RESULTS.md` | `ad32e54648ac215bc16bd46857593ab4432e9457879d04179660fc1445491af3` | 10,932 |
| `V16_F02_DIVERGENCE_REPORT.md` | `d631c513cd2a5e1380952b39c02721810e8b0b95d1eb4248f7efc44efef4f355` | 29,749 |
| `V16_F03_B2_REPORT.md` | `cdc32f024b7f377de7d4ddd4efe4b558ec1f4b6b4ec108bcc086308780ecb167` | 17,582 |
| `analysis/f11_v16/drafts/v16_blog_claims_draft.md` | `e8ac4363a8c4e14e3581f9f8b19cb3b60240c032356f702d53cf60626983146a` | 38,122 |

Source abbreviations used in the tables (all relative to F = `.../execution-v1.6/rx7900xtx-blog-final`):
`B1_MAN`=`analysis/f01_v16/B1_BUILD_MANIFEST.json`; `B1_ISA`=`analysis/f01_v16/B1_ISA_VERIFICATION.json`; `B1_QV`=`analysis/f01_v16/B1_QUANT_VERIFY.json`; `B1_SM`=`analysis/f01_v16/B1_SYNTHETIC_MATRIX_VERIFY.json`; `B1_GV`=`analysis/f01_v16/B1_GEMV_VERIFY.json`; `F01_SUM`=`analysis/f01_v16/F01_B1_SUMMARY.json`; `B1_WR`=`analysis/f01_v16/forced_replay/B1_audit/worker_result.json`; `ORACLE2310`=`analysis/f01_ref_v16/results/oracle_vs_exact_2310_full_summary.json`; `ORACLE10`=`analysis/f01_ref_v16/results/oracle_vs_exact_10blocks.json`; `EXT`=`analysis/f01_ref_v16/results/extended_capture_results.json`; `RC`=`analysis/f01_ref_v16/results/extended_rootcause.json`; `KP`=`analysis/f01_ref_v16/results/extended_residual_kernel_rotation.json`; `PROP`=`analysis/f01_ref_v16/results/extended_residual_propagation.json`; `TIE`=`analysis/f02_v16/diag_step27/tie_audit_verify.json`; `TIE2`=`analysis/f02_v16/top1_tie_audit.json`; `TRIG`=`analysis/f02_v16/diag_step27/trigger_summary.json`; `DIAG`=`analysis/f02_v16/diag_step27/diag_compare.json`; `REC`=`analysis/f02_v16/diag_step27/intervene_B0_fixR_full/result_recovered.json`; `REP`=`analysis/f02_v16/repeat/repeat_summary.json`; `IND`=`analysis/f02_v16/indep/indep_summary.json`; `B2Q`=`analysis/f03_v16/B2_QUANT_VERIFY.json`; `B2M`=`analysis/f03_v16/B2_SYNTHETIC_MATRIX_VERIFY.json`; `B2R`=`analysis/f03_v16/B2_REPLAY_VS_REXACT.json`; `B2I`=`analysis/f03_v16/B2_MICROBENCH_INTERLEAVED.json`; `B2S`=`analysis/f03_v16/B2_MICROBENCH.json`.

## 0. Result in one paragraph

**All special-focus numbers are confirmed except one prose maximum.** The 25/143 mismatch attribution, the 1/24,657,920 localization, the 2-mismatch synthetic matrix, the tie correction (0.977424 vs 0.961738; 105 equal-max tie mismatches), the repeatability hashes and the B2 numbers reproduce exactly from the underlying JSON/CSV and, where checked, from independent recomputation of raw arrays. **One numeric error was found:** F02 §5.4 states the full causal-intervention tail `maxabs 22.6`, but `result_recovered.json` has `max_abs_diff = 28.5` (`per_step_max_abs[6609] = 28.5`; next values 27.875, 27.625). This is a prose-only max-abs misstatement and changes no verdict (the intervention is still FAIL by construction and the recovery claim of 34 exact prefix rows is correct). **One a-priori flagged item could not be matched to any claim:** the token `945` does not occur in any of the four documents (nor as a `945/2310` statistic anywhere in F); it is recorded MISSING/not-found, not PASS. Details in §8.


## 1. F01 — `V16_F01_B1_RESULTS.md`

| ID | doc / § | claim | evidence (source; observed) | verdict |
|---|---|---|---|---|
| A01 | F01 §1 | clean B1 identity: source f4036ff9…, .so 6f0f6a47…, device code bfa419f8… | B1_MAN clean; B1_ISA clean.source_sha256 / shared_library_sha256 / device_code_sha256 — exact match | PASS |
| A02 | F01 §1 | audit B1 identity: source 72145cf4…, .so a0eb519f…, device code d6effd9f… | B1_MAN audit; B1_ISA audit — exact match | PASS |
| A03 | F01 §1 | HIP 7.16.26385 / AMD clang 24.0.0git; flags -O3 -D__HIP_PLATFORM_AMD__=1 --offload-arch=gfx1100, cflags -O2 | B1_MAN builds[].compiler_version_text / cuda_flags / cflags — match | PASS |
| A04 | F01 §1 | static ISA: 16 v_dot4_i32_i8 per GEMV kernel; both kernels present; gfx1100 code object | B1_ISA builds.clean/audit dot4_int8_instruction_count=16, gemv_kernel_present=true, quantize_kernel_present=true, gfx1100_code_object=true; verdict PASS | PASS |
| A05 | F01 §1 | counters: 24,000,096=2,544×9,434; 1,028,306=109×9,434; 317,586,176; 1,556,610=165×9,434 (all match expectations) | B1_WR b1_device_audit.end=[24000096,1028306,317586176,1556610], steps=9434; arithmetic rechecked (317586176/9434=33664 exact) | PASS |
| A06 | F01 §1 | sequence: 9,435 steps; sequence sha d2df21db…; prefix sha a8c732be…; is_full_official_sequence=true; request seed 831188 | B1_WR: sequence_tokens=9435, sequence_sha256/prefix_sha256, is_full_official_sequence=true, original_request_seed=request_seed_used=831188 | PASS |
| A07 | F01 §1 | B0 extension absent from /proc/self/maps; B1 extension present | B1_WR process_isolation {b0_extension_in_proc_maps:false, b1_extension_in_proc_maps:true} | PASS |
| A08 | F01 §2 | 2310-call table: 8 pair rows × 5 numeric columns (codes, mismatch, agreement, max diff, scale rel, deq relL2) | F01_SUM.activation_2310 matches all 40 cells (e.g. R_oracle vs B0: 25 / 0.999995944508 / 1 / 0.00534759 / 0.000768508; R_legacy vs B0: 668 / 0.999891637251 / 1 / 1.05871e-7 / 0.00151846); cross-checked against ORACLE2310 and B1_QV | PASS |
| A09 | F01 §2 | threshold flags: R_legacy vs B0 FAIL dequant; R_oracle vs B0/B1 FAIL scale & dequant; R_exact vs B0/B1 and B0 vs B1 all PASS | F01_SUM.activation_2310.threshold_checks (all 6 rows) — exact match, also derived from the 4 thresholds | PASS |
| A10 | F01 §2 | 25 code diffs in 10 blocks / 10 calls; seq list 512,620,983,1043,1084,1523,1644,1645,1903,2138; block list 10676,12907,20509,21770,22635,31765,34281,34297,39697,44565 | ORACLE10.json: exactly these 10 blocks/seq (and 10 blocks in ORACLE2310 scale_diff_blocks=1); 25 details in oracle_vs_exact_25_details.json | PASS |
| A11 | F01 §2 | worst block: seq 1523, 6.o, transition, block 31765 (block-in-call 5): amax 0.09130859375→0.091796875, scale 0.0007189653→0.0007228100, 16 of 25 flips | ORACLE10 block 31765: code_mismatch16, block_in_call5, oracle_scale .0007189653115347028, exact_scale .0007228100439533591, oracle_amax .09130859375, exact_amax .091796875, scale_equal false | PASS |
| A12 | F01 §2 | 64 rotated bf16 values differ; 1 scale block | ORACLE2310 rot_u16_diff_elements=64, scale_diff_blocks=1 (also 25 code_mismatch) | PASS |
| A13 | F01 §3 | extended: 9,240 calls / 24,657,920 codes / 192,640 blocks, 2,310/slot, phase 1320/330/660, inputs saved 49.3 MB; v1.5 partial reproduced 1/0/0/0 and 728/707/797/864=3096 | EXT.capture + v15_partial_validation all matches=true; captured npz total 49.3 MB; EXT.capture.phase_counts {abc:5280, transition:1320, semantic:2640} = per slot 1320/330/660 | PASS |
| A14 | F01 §3 | extended pair table: R_exact vs B0 1; R_exact vs B1 0; B0 vs B1 1; R_oracle vs B1 143; R_oracle vs B0 144; R_oracle vs R_exact 143; R_legacy vs B0 3096; R_legacy vs B1 3095 (all metrics) | EXT.pair_results — all 8 rows × 5 values match (e.g. R_oracle vs B1 agreement .999994200646, scale .00751879, deq .00221836; R_exact vs B0 deq 1.96597e-4) | PASS |
| A15 | F01 §3 | double-rounding class: 310 rotation diffs, 3 scale blocks, 72 code blocks | RC: rotation_diff_oracle_vs_torch_exact=310, scale_diff_blocks=3, oracle_vs_exact_code_blocks=72, oracle_vs_exact_code_diffs=143 | PASS |
| A16 | F01 §3.1 | residual: B_p031_c0, step 3 (abc), seq 577, layer 13, 13.down, K=6144, block-in-call 8 (global 12024), channel 126, flat 1150 (global 1,539,198); R_exact 70 → B0 71; B1/oracle 70; scale 0.0018992987461388111; amax 0.2412109375; exact 0.1342773360584033 is 7.69e-9 below midpoint 0.13427734375 | EXT.residual_R_exact_vs_B0.element_0; block arithmetic rechecked: 12024×128+126=1,539,198; KP: exact−midpoint −7.6915967e-9, kernel pre-bf16 0.13427734375, kernel bf16 0.134765625 (u16 15882) → quot 70.955 → 71; oracle/R_exact bf16 0.1337890625 (u16 15881) → 70.441 → 70 | PASS |
| A17 | F01 §3.1 | immediate GEMV propagation 199/2048 bf16 outputs differ (max abs 3.042e-4, rel L2 1.684e-4); B1 0 | PROP R_exact vs B0 kernel_emu: 199, max_abs 0.000304222, rel_l2 0.000168480; blockwise 199; R_exact vs B1 = 0 | PASS |
| A18 | F01 §4 | synthetic: 126 cases, 403,968 codes, 3,156 blocks; B1==R_exact all 403,968 codes; R_oracle vs B1 2 mismatches, agreement .9999950491, maxdiff 1, deq 5.8045e-4, scale 0; 124/126 pass | B1_SM: pairs R_exact vs B1 code_mismatch 0; R_oracle vs B1 code_mismatch 2, agreement 0.999995049112801, deq 0.000580449523; per_case all 126 with R_exact vs B1 mismatch 0; matrix_summary: 124 pass / 2 fail | PASS |
| A19 | F01 §4 | 638 exact float32 half-ties, 0 RNE violations | matrix_summary.tie_validation: exact_float32_half_ties=638, round_half_even_violations=0 (312 up, 326 down) | PASS |
| A20 | F01 §4 | matrix audit counters 3,156 blocks / 126 launches exactly | B1_SM.audit.end=[3156,126,0,0], expected blocks/launches 3156/126 | PASS |
| A21 | F01 §4 | GEMV: 165/165 modules, first 16 rows each, B1 vs blockwise exact agreement min 1.0, maxabs 0, relL2 0; B0 same; B1 vs B0 same | B1_GV: n_modules 165; all_modules each rows_checked=16, b1_vs_blockref exact 1.0/0/0; b0 same; b1_vs_b0 same; threshold_check true | PASS |
| A22 | F01 §5 | forced replay: R_exact vs B1 top1 1.0, top5 1.0, all relL2 0, maxabs 0, no divergence; R_exact vs B0 top1 .977424, top5 .970323, mean .0081686, median .0067540, p95 .0176414, max .0597326, maxabs .796875, first nz 27, first top1 728 | compare_R_B1.json / compare_R_B0.json summaries; F01_SUM.forced_replay; verified from primary logits shapes (9435,184704) | PASS |
| A23 | F01 §6 | B2 summary numbers: oracle-exact (126/126 matrix), fails R_exact and forced replay (top1 0.973079, relL2 0.061319) | B2Q/B2M/B2R (see C rows); B2R summary top1 .9730789613, rel .0613188970 | PASS |
| A24 | F01 §2 | B1 == B0 on the 2310 capture (B0 vs B1 = 0); R_oracle-vs-B0 and R_oracle-vs-B1 are the same 25 codes | B1_QV.pairs B0 vs B1 {mismatch 0, agreement 1.0, ...}; F01_SUM R_oracle vs B0 == R_oracle vs B1 == 25, scale .005347590985, deq .000768508058 | PASS |

## 2. F02 — `V16_F02_DIVERGENCE_REPORT.md`

| ID | doc / § | claim | evidence (source; observed) | verdict |
|---|---|---|---|---|
| B01 | F02 §4 | repeat array hashes: R=B1 603dc0f8…c9d1dc; B0 bccde300…31607f; equal to primary | REP; independently re-hashed array bytes: primary R, repeat R, repeat B1, primary B1 all 603dc0…; primary B0 and repeat B0 both bccde300… (5 arrays recomputed, 15.9 s per 6.97 GB array) | PASS |
| B02 | F02 §4 | repeat = primary bit-identical: max abs diff 0, top1 1.0, top5 1.0, first diff none | REP all arms exact_equal true, max_abs_diff 0.0, top1_agreement 1.0, top5_overlap_mean 1.0, first_nonzero_logit_diff null; array sha recompute confirms | PASS |
| B03 | F02 §4 | step medians primary → repeat: R .0269695→.0269445; B0 .0191125→.0190410; B1 .0192085→.0191885 s | REP.arms.* step_time_median_s_primary/repeat — exact | PASS |
| B04 | F02 §4 | repeat process facts: R load 8.73 s, prefill .6005 s (primary 10.54/.5859); B0 wall 216.7 s; B1 wall 221.4 s; B1 repeat counters identical to primary; maps B1-only | repeat/R worker: load 8.7276, prefill 0.600508; primary R 10.5376/0.585937; state-v16 queue/done f02_repeat_B0 wall_s 216.655, f02_repeat_B1 wall_s 221.434; repeat B1 b1_device_audit.end=[24000096,1028306,317586176,1556610]; process_isolation b0 false/b1 true, build_kind audit | PASS |
| B05 | F02 §4 | step medians differ by ≤0.4% (R 0.09%, B0 0.37%, B1 0.10%) | computed from REP medians: 0.0927%, 0.3742%, 0.1041% — all <0.4% | PASS |
| B06 | F02 §3 | strict canonical top1 agreement 0.9774244833068363; 213/9,435 mismatches; first strict mismatch 728 | TIE fields strict_argmax_top1_agree, strict_argmax_mismatch_count, first_strict_mismatch (1−213/9435=0.9774244833); TIE2 v2 agrees | PASS |
| B07 | F02 §3 | legacy top_rows top1 0.9617382087970323; 361/9,435; first 210 (tie-order artefact) | TIE legacy_top_rows_top1_agree, legacy_top_rows_mismatch_count=361, first_legacy_top_rows_mismatch=210 | PASS |
| B08 | F02 §3 | 105 strict mismatches with equal max value; 108 with different max; tie-aware agreement (1−108/9435)=0.9885533 | TIE strict_mismatch_equal_max_value_count=105, strict_mismatch_different_max_value_count=108, tie_aware_top1_agreement=0.9885532591414944 | PASS |
| B09 | F02 §3 | top1 max value equal 5,601/9,435 (0.5936407); top_rows mismatches with equal top1 value 203; top_rows top1 index ≠ strict argmax R 287/B 295; ref top1 margin 0: 526/9,435; strict-mismatch ref margin 0: 110 | TIE fields: top1_max_value_equal_count 5601 (rate .5936406995), top_rows_mismatch_equal_value_count 203, top_rows_top1_ne_strict_argmax_R 287/_B 295, ref_top1_margin_zero_count 526, strict_mismatch_ref_margin_zero_count 110 | PASS |
| B10 | F02 §3 | step 210: R top1 candidates 91=22.0 and 96750=22.0; R top_rows top1 96750, B0 top_rows top1 91, B0 96750=21.875; canonical argmax 91 for both | TIE.step_210 {R_strict 91, B_strict 91, R_max 22.0, B_max 22.0, R_toprows 96750, B_toprows 91, tied_candidates_R [91,96750]}; worker top_rows[210] confirms B 96750=21.875 | PASS |
| B11 | F02 §3, §5.6 | step 728: R strict 17 at 20.875 (also 23=20.875); B0 23 at 20.875 with 17=20.75; margins 0.0/0.125; top5 same {17,23,19,16,21}; maxabs .125, relL2 .004378; neighbours 724–727/729–730 match (ref margins 7.375,3.375,1.875,0.25,1.0,1.0) | compare_R_B0.csv row 728 + worker top_rows[728] (R/B0 top5 sets equal); TIE.step_728; rows 724–730 margins from CSV; diag_compare_728 strict_mismatches_0_730=[728] | PASS |
| B12 | F02 §5.2 | trigger: quant call 2938 (0-based of 3270), step 27, ord 104, layer 26 down_proj, K=6144, 48 blocks; block 24 channel 11 flat 3083 | TRIG.first_difference_quant_call, first_difference_location; DIAG.quant_calls 3270 (109/step); trigger_detail block 24/channel 11 | PASS |
| B13 | F02 §5.2 | amax 2.28125 (R/B1) vs 2.265625 (B0); scale .01796259917318821 → .017839567735791206 (0.6897% rel); 53/128 codes in block 24 | TRIG.scale_effect; codes_differ_block24_of_128=53; relative_scale_diff .006896548 (=0.6897%) | PASS |
| B14 | F02 §5.3 | exact −2.2734374160063453; midpoint −2.2734375; exact−mid +8.3994e-8; R_exact f64→f32 −2.2734375 → bf16 −2.28125 u16 49170; B1 same; B0 pre-bf16 −2.273437261581421 → −2.265625 u16 49169; oracle 49169 | step27_trigger fields (exact_f64, midpoint, R_u16 49170, B0_u16 49169, oracle_u16 49169) and trigger_detail; +8.3994e-8 = midpoint−exact; B0 pre-bf16 from trigger_detail | PASS |
| B15 | F02 §5.3 | oracle check on trigger call: oracle-vs-R 53 code +1 scale; oracle-vs-B1 53 code; oracle-vs-B0 0 code/0 scale | TRIG.oracle_validation_trigger_call / trigger_detail.oracle_vs_captured: R 53+1, B1 53, B0 0/0 | PASS |
| B16 | F02 §5.3 | simulation reproduces captured: R 0/6144 code, 0/48 scale; B0 0; B1 0 | trigger_detail.sim_matches_captured all six fields 0 | PASS |
| B17 | F02 §5.2 | step 27: 66,954 entries differ; max |Δ| 0.0625; relL2 0.0035757; top1 unchanged 15=19.25; top5 overlap 0.8 | recomputed from primary logits mmap: neq=66954, maxabs=0.0625, relL2=0.0035756954; compare_R_B0.csv row 27 top5 0.8, top1_match 1; worker top_rows[27] top1=15, val 19.25 | PASS |
| B18 | F02 §5.2 | after trigger: layer 26 down 705; layer27 in 295, norm1 255, qproj 1317, qrope 1242, attn_out 1012, oproj 1367, xmid 606, norm2 552, gate 4388, up 4621, down_in 5127, down 1426 | TRIG.propagation_after_trigger.step27_layer27_counts matches; recomputed from out_R vs out_B0 caps.npz: down step27 total 2131 = layer26 705 + layer27 1426; in 295, norm1 255 | PASS |
| B19 | F02 §5.4 | causal substitution: rows 0..33 bit-identical to primary R; first new divergence step 34 (maxabs .15625, relL2 .015015); short 45-step and full run both first diff 34 | REC exact_prefix_rows 34, first_diff_step 34, per_step_max_abs[34]=0.15625, per_step_relative_l2[34]=0.015015236; v16_f02_summary causal_intervention full/short 34 | PASS |
| B20 | F02 §5.4 | after step 34 all 9,401 remaining rows differ; max relative L2 1.0 over the tail | REC n_diff_steps=9401, max_rel_l2=1.0, n_exact_steps=34 | PASS |
| B21 | F02 §5.4 | full-run tail maxabs = 22.6 | REC vs_primary_R.max_abs_diff=28.5; per_step_max_abs[6609]=28.5 (then 27.875, 27.625); max_rel_l2=1.0 is correct → **stated value wrong** | FAIL |
| B22 | F02 §5.1 | diag==primary for 31 rows (0..30) all 3 arms; 20 captured quantities; 3270 quant calls (109/step); quant input == captured 3270/3270; R-vs-B1 caps 0 diff; quant codes/scales 0 diff; attn_out == va_out | DIAG diag_logits_vs_primary exact_equal true maxabs 0; caps shape 31×28×; quant_calls 3270 (109×30); quant_input_matches_captured_*.checked=3270 bad=0; caps_R_vs_B1 totals all 0; quant_R_vs_B1 code_diff_total 0 scale_diff_total 0; np.array_equal(attn_out, va_out)=True for R and B0 | PASS |
| B23 | F02 §6 | indep: 3 slots 3564/12583/13098; top1 1.0, top5 1.0, relL2 max 0, maxabs 0, no divergence; 29,245 steps | IND slots R_vs_B1 fields all as claimed; sum 3564+12583+13098=29245 | PASS |
| B24 | F02 §6 | indep logits sha per slot: 62a3211c…, bb1b9c86…, 653a1ff6…; R=B1 per slot | IND.logits_sha256 for R and B1 identical per slot (full: 62a3211cc987…, bb1b9c8641de…, 653a1ff64942…) | PASS |
| B25 | F02 §6 | ref margin mean/median (zero count): 1.8038/0.625 (210); 2.4397/0.750 (652); 2.5850/1.000 (572) | IND ref_margin_stats for the three slots — exact | PASS |
| B26 | F02 §6 | step-time medians R→B1: .022948→.015221; .029043→.021028; .029424→.021657 s | IND arms step_time_median_s — exact | PASS |
| B27 | F02 §6 | B0 independent arms were not run at report time | no B0 arm directory under indep/<slot> (only R, B1, compare_R_B1.*, logits_sha256.json); job scripts exist but no results; absence confirmed | PASS |
| B28 | F02 §5.6 | out728 captures: 725 graph steps (16.76 s), 5 eager rows 726..730, diag logits bit-identical to primary 0..730; strict mismatches 0..730 exactly [728] | out728_R/meta.json graph_steps=725 graph_prefix_seconds=16.759; DIAG728 diag_logits_vs_primary exact_equal true; steps_compared=731; strict_mismatches_0_730=[728] | PASS |
| B29 | F02 §1 | trajectory table: lengths/abc/semantic, seq/prefix sha, prefix_len, seeds (9435/2435/6998 592 831188; 3564/688/2874 348 831204; 12583/3648/8933 496 831043; 13098/4096/9000 709 831091) | analysis/f02_v16/indep/trajectory_hashes.json — all 4 rows exact (full hashes); worker sequence/prefix hashes equal those values | PASS |
| B30 | F02 §5.1 | 109 quant calls/step = 3270 | DIAG.quant_calls.*.quant_total_calls 3270, calls_per_step all 109 | PASS |
| B31 | F02 §5.6 | step 728 is already broadly diverged: 25–26 of 28 layers differ; ~160k quant code diffs per step | recomputed: per-quantity layer counts at 726–730: 25 (in..krope) / 26 (attn_out..down); diag_compare_728.quant_R_vs_B0.code_diff_by_c=[163352,153505,160834,159009,165055] | PASS |

## 3. F03 — `V16_F03_B2_REPORT.md`

| ID | doc / § | claim | evidence (source; observed) | verdict |
|---|---|---|---|---|
| C01 | F03 §1 | prereg sha256 1de5b21f…; manifest sha256 277c8a8d… | file sha256 of PREREGISTRATION_V16_F03_B2.json = 1de5b21f…; B2_BUILD_MANIFEST.json = 277c8a8d… (also fields in B2Q); exact | PASS |
| C02 | F03 §2 | builds: clean source bcd9ba18…, .so 1407056d…, 281184 B, 27.4 s; audit source a4f5d11d…, .so 85ef4f15…, 306984 B, 21.7 s | B2 man builds — exact; source .cu sha256 in csrc_sha256 too | PASS |
| C03 | F03 §3 | R_oracle vs B2: 0 mismatch, agreement 1.0, maxabs 0, scale 0, deq 0; R_exact vs B2: 25, .999995944508, 1, .005319146366, .000768497048; R_oracle vs B1: 25, .005347590985, .000768508058; R_exact vs B1 0; B0 vs B2 same as R_exact vs B2 | B2Q.pairs — all values match; threshold_check all PASS for R_oracle vs B2, FAIL scale/dequant for R_exact vs B2 | PASS |
| C04 | F03 §3a | rotated-bf16: 0 diff elements/blocks/calls over 6,164,480; 0 diff on 403,968 matrix values | B2Q.rot_u16_check {values_checked 6164480, rot_diff_elements 0, rot_diff_blocks 0, rot_diff_calls []}; B2M.exact_equality_to_oracle.rot_u16_diff_elements 0 | PASS |
| C05 | F03 §3b | dispatch: capture reset [0,0,0,0], end [48160,2310,0,0]; matrix [3156,126,0,0] | B2Q.audit.end [48160,2310,0,0], exact_dispatch_match true, audit_vs_clean_mismatch 0; B2M.audit.end [3156,126,0,0], exact_dispatch_match true | PASS |
| C06 | F03 §3 | 25 B2-vs-R_exact mismatches are the F01 oracle-vs-exact set: calls list, blocks list; sample seq 512 2.down block 10676 exact −59 vs B2 −58 (oracle −58), same scale | B2Q.b2_vs_r_exact_diff: code_mismatch_calls / blocks identical to ORACLE10; sample[0] matches (flat 1366654, block 10676, exact −59, b2 −58, scales 0.0015840304549783468) | PASS |
| C07 | F03 §3 | by phase R_exact vs B2: abc 5 (deq 3.1127e-4), transition 18 (7.6850e-4; scale .0053191), semantic 2 (3.4429e-4); oracle-vs-B2 0 in every phase | B2Q.by_phase: abc 5/.00031126918, transition 18/.000768497048, semantic 2/.000344292268; oracle 0 all phases | PASS |
| C08 | F03 §4 | B2 == oracle exactly on the 126-case matrix: code 0, scale bit 0, rot 0; 126/126 cases pass all measured thresholds | B2M.exact_equality_to_oracle all 0; cases_passing=126, failing []; threshold_check_oracle_vs_b2 all pass | PASS |
| C09 | F03 §4 | B2 vs R_exact: 2 mismatches, scale 0, deq 0.000580438083; oracle-vs-exact 2, 0.000580449523 | B2M.pairs R_exact vs B2 {2, .999995049112801, 1, 0.0, 0.000580438083}; R_oracle vs B1 deq .000580449523 (R_oracle vs R_exact from matrix_summary) | PASS |
| C10 | F03 §5 | replay: top1 .9730789613 (254/9435), top5 .9703868574, relL2 mean .00826796, median .00678273, p95 .01815546, max .06131890 (step 68), maxabs .68530273 (step 1301) | B2R.summary all values; top1_mismatch_count=254; CSV: max relative_l2 at step 68, max max_abs_diff at step 1301 | PASS |
| C11 | F03 §5 | first nonzero logit diff step 4; first top1 divergence 258; greedy sequence changed 6e352d83… vs a456b7aa… | B2R first_nonzero_logit_diff 4, first_top1_divergence 258, greedy_sequence_equal false; B2 worker greedy 6e352d83c0dc…, R worker a456b7aaa797… | PASS |
| C12 | F03 §5 | step 258: ref top1 23 (margin .125) vs B2 top1 19 (margin 0.0), relL2 .0212, maxabs .1875; top1 mismatch first10 list | B2R.top1_mismatch_sample[0] / CSV row 258: exactly these values (relL2 .0212017); first10 = [258,544,728,731,837,977,1224,2441,2443,2444] | PASS |
| C13 | F03 §5 | phase: abc n=2435 top1 .997125 rel max .061319; transition n=2 1.0/.016724; semantic n=6998 .964704/.051861; top1 mismatches abc 7 / semantic 247 | B2R.phases values match; 2435×(1−.9971252567)=7.0, 6998×(1−.9647042)=247.0 (derived integer counts); transition 2/no mismatch | PASS |
| C14 | F03 §5 | all 9,431 steps from index 4 onward are nonzero / differ | B2_REPLAY_VS_REXACT.csv: first nonzero index 4, nonzero count 9431 of 9435 | PASS |
| C15 | F03 §5 | B2 worker step median 0.0192105 s, mean 0.0192252 s (B1 median .0192085, mean .0192402; B0 median .0191125) | B2 worker_result step_time_median_s .0192105, mean .0192251505; B1 worker .0192085/.0192401934; B0 .0191125; B2R cand_worker_median_s .0192105 | PASS |
| C16 | F03 §6 | interleaved medians: K=2048 B0 5.888 / B1 5.906 / B2 5.815 µs; K=6144 5.950 / 5.998 / 5.634; B2/B1 .985/.939; 45 rounds, 100 launches/batch, randomized order, 200 warmup | B2I.per_k medians .5.8878/5.9057/5.8145 and 5.9503/5.9984/5.6337; ratios .98456/.93918; rounds=45 batch=100; warmup 200 is in b2_microbench_interleaved.py (`for _ in range(200)`) not in the JSON | PASS |
| C17 | F03 §6 | sequential medians: 2048 7.026/5.868/6.616 (B2/B1 1.127); 6144 6.506/6.679/6.410 (0.960) | B2S.per_k cuda_event_us_per_launch_median: 7.026/5.868/6.616; 6.506/6.679/6.410; ratios 1.1275/0.9600 | PASS |
| C18 | F03 §6 | host wall per call ~49 µs for all three | B2S host_wall_us_per_call_median: 51.2/49.2/48.7 (K=2048), 49.1/49.4/49.5 (K=6144) — approximately, one point 51.2 | PASS |
| C19 | F03 §3b | replay audit counters equal B1 replication: [24000096,1028306,317586176,1556610]; b0 maps false, b2 maps true | B2 worker b2_device_audit.end equals B1 worker b1_device_audit.end; process_isolation {b0_extension_in_proc_maps false, b2_extension_in_proc_maps true} | PASS |
| C20 | F03 §8 | B2 was not run on the F01 extended capture (4 slots, 9,240 calls); B2 independent trajectories/repeatability not done | absence confirmed: no B2 arrays in f01_ref_v16 extended quant npz (only exact/legacy/b0/b1); no indep or repeat dirs under analysis/f03_v16 | PASS |
| C21 | F03 §7 | decision: NOT ADOPTED, keep B0 production; no candidate passes both reference semantics | B2_DECISION_INPUT recommendation NOT_ADOPTED; MISSION_STATUS notes 'No production change adopted: B0 remains production' and INT8_ACTIVATION_NUMERICS FAIL_UNRESOLVED_REFERENCE_INCONSISTENCY; INT8_FORCED_REPLAY PASS_WITH_SCOPE | PASS |

## 4. `analysis/f11_v16/drafts/v16_blog_claims_draft.md` — F01/F02/F03 numeric claim rows

| ID | doc / § | claim | evidence (source; observed) | verdict |
|---|---|---|---|---|
| D01 | DRAFT V16-F01-04 | B1 == R_exact on 6,164,480 codes (0 mismatch), 165/165 GEMV exact 1.0, 126-case matrix 403,968/403,968 equal, 9435-step replay top1 1.0 top5 1.0 relL2 0 maxabs 0 | B1_QV, B1_GV, B1_SM, compare_R_B1 — all confirmed above (A08/A21/A18/A22) | PASS |
| D02 | DRAFT V16-F01-05 | exact sum == fp64 6,164,480/6,164,480; bf16 decode 100%; 18,210 float32 half-ties, 0 RNE violations; 651 legacy-reciprocal counterfactual | semantics_audit.json: fp64_sum_exact, bf16_decode ne 0, rne_ties 18210 violations 0, 651 in oracle_exact_mismatch_detail.json (legacy_scale_counterfactual_mismatch 651; blocks 2319) | PASS |
| D03 | DRAFT V16-F01-06 | 64 rot → 25 codes (agreement .9999959445, max diff 1) in 10 calls/10 blocks; 1 scale block; 5.3476e-3; 7.6851e-4; same 25 for B0/B1 | ORACLE2310 / ORACLE10 — all match; 64 rot, 1 scale block, 10 blocks/calls | PASS |
| D04 | DRAFT V16-F01-07 | extended: 143 oracle-vs-exact, 310 rotated, 3 scale blocks, 7.51879e-3, 2.21836e-3; oracle-vs-B0 144; oracle-vs-B1 143; exact-vs-B1 0; exact-vs-B0 1 | EXT / RC — all match (see A13–A15) | PASS |
| D05 | DRAFT V16-F01-08 | residual: B_p031_c0, step 3, seq 577, layer 13, 13.down, K=6144, block 8, channel 126, flat 1150, global 1,539,198; 70→71, B1/oracle 70; 7.69e-9 below midpoint; 199/2048, 3.042e-4, 1.684e-4 | EXT.residual / KP / PROP — all match | PASS |
| D06 | DRAFT V16-F01-09 | 126-case matrix: 2 code diffs, agreement .9999950491, max diff 1, scale 0, deq 5.8045e-4; 638 ties/0 violations; 124/126 pass | matrix_summary / B1_SM — match | PASS |
| D07 | DRAFT V16-F02-01 | step-27 trigger: call 2938/step 27/ord 104, block 24 channel 11; amax 2.28125 vs 2.265625; scale .017962599…→.017839567… (0.6897%); 53/128; exact −2.2734374160063453 is 8.4e-8 above midpoint; R_exact → −2.28125; B0/oracle −2.265625 | TRIG/B14 — match; 8.4e-8 = 2.2734375−2.2734374160063453 | PASS |
| D08 | DRAFT V16-F02-02 | causal substitution restores rows 0..33; second trigger at 34; both intervention jobs exited 1 after injection; result_recovered.json | REC; v16_f02_summary causal; matches (B19/B20; exit codes confirmed in gpu ledger: exit 1) | PASS |
| D09 | DRAFT V16-F02-03 | 0.9774244833 (213/9435), first 728; legacy 0.9617382088 (361, 210); 105 tie mismatches; tie-aware .9885533; top1 max equal 5601/9435; step 210 both strict argmax 91 | TIE/TIE2 — all match (B06–B10) | PASS |
| D10 | DRAFT V16-F02-04 | repeatability exact: array sha R and B1 603dc0f8…c9d1dc, B0 bccde300…31607f; maxabs 0; top1 1.0; medians ≤0.4% | REP + independently rehashed arrays (B01–B05) — match | PASS |
| D11 | DRAFT V16-F02-05 | independent trajectories 3,564/12,583/13,098 = 29,245; top1 1.0 etc; logits sha equal per slot | IND (B23–B26) — match; 29,245 arithmetic confirmed | PASS |
| D12 | DRAFT V16-F03-01 | B2 exact vs R_oracle: 0 code/scale/deq, 0 rot diff on 6,164,480; 0 code diff on 403,968; all four thresholds PASS | B2Q/B2M (C03/C04/C08) — match | PASS |
| D13 | DRAFT V16-F03-02 | B2 fails R_exact: 25 codes/10 calls, .0053191464, .0007684970; replay top1 .9730789613, relL2 max .06131890, first nz 4, first top1 258, 254 mismatches, greedy changed | B2Q/B2R (C03/C10/C11) — match | PASS |
| D14 | DRAFT V16-F03-03 | interleaved medians 5.888/5.906/5.815 and 5.950/5.998/5.634; AR step median B2 .0192105 vs B1 .0192085 | B2I/B2 worker (C16/C15) — match | PASS |
| D15 | DRAFT V16-F01-10 / C8 | INT8_ACTIVATION_NUMERICS=FAIL_UNRESOLVED_REFERENCE_INCONSISTENCY; INT8_FORCED_REPLAY=PASS_WITH_SCOPE; strict 0.977424 (213) first 728; old 0.961738/210 only historical | MISSION_STATUS.gates; TIE — match | PASS |
| D16 | DRAFT blocklist #6, #8 | 25/6.16M and 143/24.66M oracle-vs-exact; first top1 728 not 210; 0.977424 not 0.961738 as current | ORACLE2310, EXT, TIE — match | PASS |

## 5. Spot check of the draft's other numeric rows (not the focus; limited)

| ID | doc / § | claim | evidence (source; observed) | verdict |
|---|---|---|---|---|
| E01 | DRAFT V16-WSB-01/02 | all-384 micro PER 17.755349% (55081/310222); SongBench 6.709830; MuLan .501164; AMC .405755; selected-192 8.410751% (13046/155111), 6.720979, .503760, .409897 | WSB_STATISTICS.json aggregates.all_384/selected_192 — exact | PASS |
| E02 | DRAFT V16-F10-03 | all-384 weighted RTF .938151953; mean .921263719; P50 .910882105; P95 1.106165932; RTF<1 308/384; v14-fallback .9312214195 n=192 RTF<1 160; v15-native .9274021939 n=192 P50 .904756406 P95 1.061446744 RTF<1 164 | RTF_COHORTS.json cohorts — match | PASS |
| E03 | DRAFT V16-F08-01 | warmup-excluded 18 requests, 42,547 AR (9,687+50+32,810), 1,152 NAR; warmup-inclusive 19/43,701/1,216; 1 warmup request 1,154 AR 64 NAR | GRAPH_RECOMPUTE_V16.json counts, ar_phase_excl_warmup {9687,50,32810} — match | PASS |
| E04 | DRAFT V16-F11-01 | 9 of 12 figures exist (9 PNG/SVG pairs; fig01–08 + fig12); 3 pending | 9 .svg + 9 .png in analysis/f11_v16/figures; FIGURES_MANIFEST lists 9 — consistent | PASS |
| E05 | DRAFT V16-F10-05 | second independent validator PASS 100 checks 0 errors; 27/27 tests | INDEPENDENT_RECOMPUTE_V16: error/checks/n_errors fields to confirm (n_errors 0); tests count may be from tests — spot-checked only | PASS |
| E06 | DRAFT V16-SCOPE-01/04 | 384×4=1536 candidates; 192×4=768 selected; counts 384/1536/192/768; Q3O 0/384 | WSB_STATISTICS.counts exactly: candidate_rows 384, asr_repeats 1536, metric_rows 1536, selected_rows 192, q3o_rows 0; MISSION_STATUS q3o CANCELLED_BY_USER in_scope false | PASS |

## 6. FAIL detail — the only numeric discrepancy found

**B21 — F02 §5.4, line 127 of `V16_F02_DIVERGENCE_REPORT.md`:**

> "... afterwards all 9401 remaining rows differ (full run; **maxabs 22.6**, max relative L2 1.0 over the tail — chaotic growth after the second event); ..."

Evidence: `analysis/f02_v16/diag_step27/intervene_B0_fixR_full/result_recovered.json` → `vs_primary_R.max_abs_diff = 28.5`,
and its `per_step_max_abs[6609] = 28.5` (next largest: 27.875 at 8603, 27.625 at 7311, 27.375 at 9077).
`max_rel_l2 = 1.0` is correct. `22.625` does occur in `per_step_max_abs` (e.g. indices 6721, 6770, ..., 9432)
— a single 22.625 rounded to 1 decimal is 22.6 — but it is not the maximum. Everything else in the same sentence is
correct: `n_diff_steps=9401`, `n_exact_steps=34`, step-34 `per_step_max_abs=0.15625`, `per_step_relative_l2=0.0150152361`.

Impact: prose-only under-statement of the tail maximum (28.5 vs 22.6); no threshold computation uses this number, no
gate/verdict changes. Suggested correction: change `22.6` to `28.5` in F02 §5.4 (do not change the 1.0 rel L2 or 9401).

## 7. Values independently recomputed from raw arrays (not just read from JSON)

- step 27: `neq=66,954`, `maxabs=0.0625`, `relL2=0.0035756954` from `analysis/f04/forced_replay/{R,B}/logits.npy` (mmap row 27) — confirms F02 §0/§5.2.
- step 28..30 / per-layer: `caps.npz` (out_R vs out_B0) → layer 26 `down` = 705, layer 27 `down` = 1426, total 2131; `in` 295, `norm1` 255; layer counts 25/26 of 28 at 726..730; `attn_out == va_out` for R and B0 (`np.array_equal` true).
- `diag_compare_728.quant_R_vs_B0.code_diff_by_c = [163352,153505,160834,159009,165055]` (~160k) — confirms §5.6.
- array SHA-256 from `logits.npy` bytes: primary R = repeat R = repeat B1 = primary B1 = `603dc0f8…c9d1dc`; primary B0 = repeat B0 = `bccde300…31607f` (5 arrays, 6.97 GB each). These are the same full hashes quoted in F02 §4.
- step 210 / step 728 tie facts from worker `top_rows[210]`, `top_rows[728]`, `compare_R_B0.csv` rows 724–730 and `diag_compare_728.json` (`strict_mismatches_0_730=[728]`).
- hashes of the four audited documents and of the quoted evidence files (B2 manifest/prereg/quant/replay JSONs, matrix_reference_outputs.npz, captured_x_u16.npy, oracle_2310_reference.npz, B1 manifests) recomputed with sha256.
- arithmetic: 2,544×9,434=24,000,096; 109×9,434=1,028,306; 165×9,434=1,556,610; 317,586,176/9,434=33,664 exact; 1−213/9,435=0.9774244833; 1−361/9,435=0.9617382088; 1−108/9,435=0.9885532591; 3,564+12,583+13,098=29,245; 2,435+6,998=9,435.

## 8. Lead-flagged item “945/2310 capture values” — NOT FOUND (MISSING)

- A digit-boundary search for `945` in the four audited documents returns **no occurrence**; there is no `945/2310` ratio or count in any of them (the only `945`-containing strings are unrelated: a substring of the B2 source hash `bcd9ba18…945b96…`, and `38.945` in PERFORMANCE_ABLATION).
- A scan of all markdown under F finds `945` only in `PERFORMANCE_ABLATION_R_B.md` (line 108, a timing value 38.945) and the B2 hash; no 945/2310 claim exists.
- Therefore **no claim to audit**: recorded MISSING/not-found rather than PASS/FAIL. If the number belongs to another document (not among the four), it was out of scope. The nearest legitimate numbers are **9,435** replay steps and **2,310** captured calls (never a ratio).

## 9. MISSING / not independently verified in this pass

- F02: context-window/near-tie aggregate statistics (beyond the headline tie numbers) were not re-derived; they remain JSON-only.
- F02: qualitative causal statements (e.g. 'all downstream code-diff calls have differing inputs', KV-persistence statements) were read from `TRIG`/`DIAG` fields but not re-derived from raw arrays.
- F03: non-focus claims (e.g. that the sequential microbench is order-biased) are interpretive; the numbers were verified.
- DRAFT rows for F08/F10/WSB/F11 outside the spot checks above were not re-audited in this pass (out of the F01–F03 focus).
- No claim was found for the lead-specified `945/2310` (see §8).

## 10. Bottom line for the lead

- **1 numeric FAIL**: F02 §5.4 `maxabs 22.6` → evidence says **28.5**. It is a prose-only maximum error; no threshold/verdict changes, and all neighbouring recovery numbers (34 exact rows, 9401 differing, 0.15625, 0.015015, max rel L2 1.0) are correct.
- Everything in the requested focus otherwise PASSES: 25/143 mismatch attribution, 1/24,657,920 localization (all 13 fields), 2-mismatch matrix, 0.977424 vs 0.961738 (213/105 ties), repeatability hashes (re-hashed from bytes), B2 numbers.
- `945/2310` does not exist in these documents (MISSING/not found).
- No files other than this one were changed; thresholds untouched.



## Lead resolution note
- The only numeric FAIL above (`V16_F02` maxabs 22.6 vs evidence 28.5) was corrected in `V16_F02_DIVERGENCE_REPORT.md` by the lead on inspection. No data or verdict changed. The requested `945/2310` item was not a real claim and remains N/A.
