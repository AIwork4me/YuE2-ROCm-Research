# TECHNICAL REPORT (EN) — YuE2 INT8 H128 v1.6 FINAL technical report (F04–F07 integrated; F09/F12 complete)

> **联合评测更新**　[RX 7900 XTX 生成与 8060S 评分的五项结果](../blog-review/README.md)已覆盖 384 个候选和 192 个选优。下文的四项范围与 Q3O 取消状态仅指 RX 单机任务。
> The [joint review](../blog-review/README.md) adds Windows-native R3 Q3O scores. The original RX-only acceptance decisions below remain unchanged.

> [公开复核说明](PUBLIC_REVIEW_ZH.md) · [中文工程稿](BLOG_DRAFT_ZH.md) · [当前验收](FINAL_ACCEPTANCE.json) · [复验回执](REMOTE_VERIFICATION.json)
> The 2026-12-27 freeze describes the GPU experiment. Public file hashes and CPU verification are versioned separately. Use the linked review for scope and read-only commands.

**Status: FINAL / FROZEN (2026-12-27T21:50:00Z) — F04 (VAE; 11:23:23Z), F05 (ASR; gate verdicts 15:50:00Z), F06 (native anomaly audit; 11:28:14Z) and F07 (R/B ablation; report 21:11:17Z) are integrated; F09/F12 are complete and the final acceptance is `FINAL_ACCEPTANCE.json` (snapshot 2026-12-27T21:22:42Z): 17 PASS / 2 PASS_WITH_SCOPE / 1 PASS_WITH_DEVIATION / 1 FAIL_UNRESOLVED_REFERENCE_INCONSISTENCY / 1 NOT_CLEAN / 1 F06_V16_COMPLETE_NO_EVALUATOR_DEFECT. Not an AMD- or author-endorsed document; all fields are final, no placeholders remain.**

- **Campaign:** `YUE2-INT8-1.6-RX7900XTX-BLOG-FINAL`
- **Branch / base:** `validation/yue2-int8-v16-blog-final` / `452b5c3ce5d098576ff98f460c84f54272be03f5` (PR #57 head)
- **Evidence root (F):** `/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final`
- **Read-only history:** E = `execution-v1.5/rx7900xtx-final-qualification`; D = `execution-v1.4/rx7900xtx-wsl2-int8-only`
- **Final freeze / anchors:** 2026-12-27T21:50:00Z; F04 report 11:23:23Z, F06 11:28:14Z, F05 gate verdicts 15:50:00Z, F07 report 21:11:17Z / verdict 21:10:35Z. **Gate source:** `F/FINAL_ACCEPTANCE.json` (snapshot_utc 2026-12-27T21:22:42Z), consistent with `MISSION_STATUS.json` v3 and `SCOREBOARD.md`. **Content anchor:** `f3e53b90f7a5350ce46adf1db0200e234e84d93b`; **PR:** https://github.com/AIwork4me/YuE2-ROCm-Research/pull/58; **manifest entries:** 1387.
- **Claim ledger:** `BLOG_CLAIMS.md` (106 active claims, 13 families; V16-* IDs). **Audit / inconsistencies:** `analysis/f11_v16/drafts/v16_pending_inputs.md` (all historical placeholders closed).

> **Reading rule:** this report uses delivered v1.6 evidence (F01/F02/F03/F04/F05/F06/F07/F08/F10) and the inherited v1.5 native-PER baseline. F04 is integrated in §9, F06 in §11, F05 in §12 and F07 in §13; **F09/F12 are complete and frozen: `FINAL_ACCEPTANCE.json`, `REMOTE_VERIFICATION.json`, `BLOG_CLAIMS_AUDITED=PASS`, `GITHUB_PUBLISHED=PASS`, `REMOTE_VERIFIED=PASS` (see §14–§15).** No placeholder remains; old v1.5 numbers are history only.

## 1. Executive summary

- **Production is unchanged: B0 is kept; there is no new 384-song generation.** Six core F baseline ledgers are byte-identical to their v1.5 E copies (V16-SCOPE-03); `selected_v16_final` equals the derived `selected_v15_native` set (V16-F10-03). Final judgement `INT8_NUMERICAL_QUALIFICATION = NO_GO`.
- **B1 was actually compiled, loaded, dispatched and fully replayed on the RX 7900 XTX.** Device-side counters match program-derived expectations exactly over 9,434 graph steps: quant blocks 24,000,096 = 2,544×9,434; quant launches 1,028,306 = 109×9,434; GEMV blocks 317,586,176; GEMV launches 1,556,610 = 165×9,434 (V16-F01-02). B1 equals R_exact bit-for-bit on 6,164,480 captured codes and on the 9,435-step replay (top1 1.0, relL2 0.0) (V16-F01-04).
- **The independent R_oracle exposes a double-rounding defect in R_exact.** Torch float64→bfloat16 goes float64→float32→bfloat16. On the 2,310-call capture 64 rotated bf16 values differ → 25 code mismatches in 10 calls/blocks; scale max rel 5.3476e-3 and dequant rel L2 7.6851e-4 both FAIL (V16-F01-06). On the 24,657,920-code extended capture: 143 code mismatches, scale 7.51879e-3, dequant 2.21836e-3 (V16-F01-07). Thresholds unchanged; **no blanket INT8 numerical PASS**.
- **The 1/24,657,920 residual is localized and eliminated by B1:** B_p031_c0, step 3, layer 13 `13.down`, K=6144, block 8, channel 126: R_exact code 70 → B0 code 71; R_oracle/B1 code 70; R_exact vs B1 = 0/24,657,920 (V16-F01-08).
- **B2 is exact against R_oracle but fails R_exact and is NOT ADOPTED.** 0/6,164,480 and 126/126 matrix vs oracle; vs R_exact 25 code mismatches / scale 0.005319 / dequant 7.685e-4; forced replay vs R_exact top1 0.973079, relL2 max 0.061319 (V16-F03-01..04).
- **F02:** first nonzero logit diff at step 27 comes from the layer-26 `down_proj` block 24 channel 11 R_exact double-rounding — **not** the fp32 butterfly (the oracle agrees with B0). Causal substitution restores rows 0..33. Tie-corrected strict canonical top1 **0.977424** (213/9,435), first strict mismatch **728**; the legacy 0.961738 / step 210 value is an argpartition tie-ordering artefact. R/B0/B1 repeats are bit-identical; three predeclared independent trajectories (29,245 steps) are bit-identical R_vs_B1 (V16-F02-01..06).
- **F10:** 189 wrong fallback PER cells repaired (96 c0 + 93 c1; 3 genuine PER ties explain why not 192); 55 flips unchanged; **110 selected-slot identifiers** = 55 out + 55 in (symmetric difference; intersection 137, union 247); RTF rebuilt from raw: all-384 weighted **0.938151952953704**; selected_v15_native weighted **0.927402193887** (P50 0.904756, P95 1.061447, RTF<1 164/192); second independent CPU validator PASS, **100 checks / 0 errors**, **27/27** tests (V16-F10-01..07).
- **F08:** warmup-excluded headline: **18 requests, 42,547 AR replays (9,687 abc + 50 transition + 32,810 semantic), 1,152 NAR replays**. The warmup-inclusive 19 / 43,701 / 1,216 must be labelled as such (V16-F08-01). Hook-level evidence only, not a hardware counter.
- **F04 VAE is delivered (24 prompts / 48 real latents / 96 arms; not a 384 rerun):** `VAE_COMPLETE_PAIRING=PASS`; `VAE_NUMERICS=PASS` (51/51; worst max_abs 1.908e-4, NRMSE 3.502e-6, SNR 109.11 dB); `VAE_REPEATABILITY=PASS_WITH_DEVIATION` (V1 51/51 two-process ×5; **V0 two-process only 17/51**, 34/51 single-process); `VAE_WINNER_STABILITY=NOT_CLEAN` (native 1/24 flip = prompt 12; fallback 6/24); `VAE_NUMERICAL_QUALIFICATION=NOT_CLEAN` (numeric PASS but **PCM24 0/51** plus new anomaly/winner flip → `pcm24_rule` no-winner-flip clause not cleanly satisfied). Timing **14.60×** (V0 1644.677 s → V1 112.619 s over 48 real latents; old 14.83× was an 11-input v1.5 sample). V16-F04-01..12
- **F06 native anomaly audit is complete — `F06_V16_COMPLETE_NO_EVALUATOR_DEFECT`; `evaluator_engineering_defect_found=false`; `formal_results_rerun_required=false`.** 12 anomaly slots = 8 all-4-truncated deterministic greedy repetition loops + 4 empty 4-token `language None<asr_text>` answers (non-silent); selected = 2 truncated (B_p103_c0, B_p139_c1) + 1 empty (B_p120_c0). Inputs 384/384 PASS; E0 replay 48/48 fields equal; no context overflow. **No evaluator engineering defect; the frozen v1.5 native PER record stands; no 384×4 rerun.** Larger cap does not fix (8/8 still length; micro 2.573→4.944→7.068); seg30 all12 2.1785→0.3040 (10/12 better), force-language 4/4 recovered, repetition stop mixed — exploratory new evaluator designs only, not adopted. (V16-F06-01..14)
- **F05 ASR is delivered — `ASR_BATCH_CAUSAL_EXPERIMENT=PASS`, `ASR_ENVIRONMENT_ISOLATION=PASS`.** `OMP_NUM_THREADS` is a sufficient+necessary single variable (16 fresh-process conditions; 5/16 D_exact; E0 59.0211%→E_OMP8 51.2476%; independent holdout8 8/8 D_exact, 288.2 s); other env variables show no effect. Inner batch 2/4/8 each change 7/8 focus8 slots (near-tie margins 0–0.5), but **B8 does not reproduce H** (h_metric 0/8; h_triple 0/8); OUTER1_INNER8==B1; **A_I1_full 50/50 D_exact**; **A_I8_full NOT_COMPLETED (timeout, no claim)**; the OOM v1 run is no claim; length-ordered robust v2 is exploratory only (D_exact 4/50; anomaly31 h_triple 4/31; not H). **Historical W7900D H↔D cause UNPROVEN; no remediation; the 31 PER differences remain.** (V16-F05-01..16)
- **F07 is delivered — `R_B_PERFORMANCE_ABLATION=PASS` (76 pairs / 152 rows; 152/152 dispatch; 8/8 replay; 48,888 timed steps).** fixed_1024 **1.1632×** [1.1305,1.1807], fixed_2048 **1.1817×** [1.1608,1.2225], fixed_4096 **1.2006×** [1.1259,1.3238] clear; **natural 1.0784× [0.9403,1.1999] includes 1.0 → no clear speedup**; overall stratified **1.1164×** [1.0190,1.1967]; fixed-trajectory replay **1.2115×** [1.2015,1.2268] (8/8 valid; 48,888 steps; quant sub-stage 6.6567×; GEMV 1.0271×). **`INT8_PRODUCTION_PERFORMANCE=PASS_WITH_SCOPE`** is accepted in FINAL_ACCEPTANCE, not plain PASS. `V16-F07-01..16`
- **Quality remains the inherited v1.5 native-PER four-metric dataset** (no v1.6 full regeneration): all-384 micro PER **17.755349%**, SB 6.709830, MuLan 0.501164, AMC 0.405755; selected-192 micro PER **8.410751%**, 6.720979, 0.503760, 0.409897 (V16-WSB-01/02). **Q3O = 0/384 CANCELLED_BY_USER; four metrics only, never a five-metric WildSongBench.**
- **Final gate snapshot (23 gates; authoritative: FINAL_ACCEPTANCE.json):** **17 PASS / 2 PASS_WITH_SCOPE / 1 PASS_WITH_DEVIATION / 1 FAIL_UNRESOLVED_REFERENCE_INCONSISTENCY / 1 NOT_CLEAN / 1 F06_V16_COMPLETE_NO_EVALUATOR_DEFECT.** `BLOG_CLAIMS_AUDITED=PASS`, `GITHUB_PUBLISHED=PASS`, `REMOTE_VERIFIED=PASS`; `INT8_PRODUCTION_PERFORMANCE=PASS_WITH_SCOPE` accepted; no IN_PROGRESS or PENDING. `MISSION_STATUS.json` v3 (as_of 21:22:42Z, provisional:false) and `SCOREBOARD.md` agree.
- **F09/F12 are complete:** `FINAL_ACCEPTANCE.json` (23 gates, six judgements), claim audit (`BLOG_CLAIMS_AUDITED=PASS`), final commit/manifest/remote verification (`GITHUB_PUBLISHED=PASS`; `REMOTE_VERIFIED=PASS`) are recorded; anchors and publication record are in §14.

## 2. Scope, invariants and reference semantics

- **Formal scope — four metrics only:** PER, SongBench, MuQ-MuLan, AllMusicCaps. Candidate denominator 384×4 = **1536**; selected 192×4 = **768**. **Not a five-metric WildSongBench**; no 1920/960 numbers; no Q3O mean (V16-SCOPE-01).
- **VAE validation scope:** F04 is a **24-prompt / 48-real-latent / 96-arm** paired validation (plus 3 boundary inputs); it is NOT a new 384-song quality table. The formal 384 four-metric baseline is still the inherited v1.5 native-PER dataset; F04 adopted no production change.
- **F06 audit scope:** F06 audits the 12 native-ASR anomaly slots of the frozen 1536-row record plus exploratory sensitivity; it is NOT a new evaluator, NOT a formal rerun, and does not change the 384 four-metric table. Anomalies are retained.
- **F05 scope:** F05 is single-machine ASR causal diagnostics (16 env conditions + focus8 batch matrix + 50-slot formal anomaly set); it is NOT a 384×4 re-score and NOT remediation; the 31 cross-platform PER differences remain.
- **F07 scope:** F07 is a pre-registered R_legacy-vs-B (B0 production fused quant) performance ablation on one GPU (76 pairs / 152 rows; four groups plus fixed-trajectory replay). It is NOT a new 384-song generation, NOT a BF16 arm and does NOT time R_exact; the natural group CI includes 1.0, so no blanket speedup claim is allowed.
- **Q3O:** 0/384, `CANCELLED_BY_USER`, `in_scope=false`; cancelled by the user because of insufficient VRAM, evidence archived, no zero-fill, no further Q3O work (V16-SCOPE-07).
- **Exclusions:** no same-machine BF16 arm, no new listening study, no new demo, WDDM shared memory is never counted as dedicated VRAM (V16-SCOPE-06).
- **Frozen thresholds (unchanged):** `kernel_tolerance.json` sha256 `c5624b49…`, `vae_tolerance.json` sha256 `87a29db3…` (V16-SCOPE-05).

| reference | semantics as actually used | role |
|---|---|---|
| R_legacy | v1.4 author Python: bf16 matmul (fp32 accumulation) → bf16; amax × float32(1/127); RNE; clamp | inherited baseline comparison only |
| R_exact | v1.5 corrected-as-implemented: fp64 matmul → torch `.to(bfloat16)` = f64→f32→bf16 (**double rounding**) → amax → correctly-rounded fp32 scale → RNE → clamp | primary comparison reference; superseded as a single-RNE contract by R_oracle |
| R_oracle | F01 independent exact: exact integer/dyadic Sylvester–Hadamard, hcoeff 181/2048, true single RNE to bf16, correctly-rounded fp32 scale, RNE, clamp; never imports torch, never calls HIP | independent mathematical contract |
| B0 | production: fp32 butterfly → bf16; fp32 scale; dp4a GEMV | production, unchanged |
| B1 | fp64 butterfly → float32 → bf16 (equals R_exact-as-implemented); otherwise identical to B0 GEMV | candidate, executed, NOT adopted |
| B2 | fp64 butterfly → true single RNE directly from float64 (equals R_oracle); otherwise identical | candidate, NOT adopted |

**Language discipline:** a tolerance pass is not "lossless"; correction of the reference does not erase the inherited FAIL; B1 matching R_exact is not an oracle pass; `INT8_FORCED_REPLAY=PASS_WITH_SCOPE` covers only the non-production R_exact-vs-B1 comparison, while B0 vs R_exact remains FAIL.

## 3. Environment and baseline identity

- **Device / host:** AMD Radeon RX 7900 XTX, gfx1100, 48 CU, 25,728,102,400 B (23.96 GiB) VRAM; Windows 11 Pro + WSL2 Ubuntu 24.04.3; 13th Gen Intel Core i7-13700K; WSL RAM 23.0 GiB + 16 GiB swap; `/dev/dxg` only, no `/dev/kfd` (V16-ENV-01; `HARDWARE_SNAPSHOT.json`).
- **Runtime identity:** ROCm 10.1.0, HIP 7.16.26385, torch 2.14.0+rocm10.1.0, torchaudio 2.11.0.3+rocm10.1.0, Triton 3.8.0+git669b31ac.rocm10.1.0, Python 3.12.3; native vLLM 0.36.0+rocm101 (Python 3.14) (V16-ENV-02; `ENVIRONMENT_LOCK.json`).
- **Boundary:** `ENVIRONMENT_IDENTITY=PASS` is final in FINAL_ACCEPTANCE; `ENVIRONMENT_LOCK.json` says it is an identity record, not a fresh v1.6 8/8 recheck; v1.5 8/8 re-verification is inherited. Do not claim a new v1.6 8/8 run (V16-ENV-02).
- **Baseline:** the six core F v1.5 ledgers are byte-identical to E: `candidate_scores_B.csv` 58b7a00c…, `generation_runs_B.jsonl` 5d2bfb54…, `selected_192_B.csv` 4a45a029…, `asr_repeats_native_B.jsonl` 51c00f91…, `metric_results_B.jsonl` f466504b…, `WSB_STATISTICS.json` 55cfa468…; no v1.6 384-song generation is recorded (V16-SCOPE-03). F00 baseline: 470 tracked files baseline-verified; `BASELINE_INTEGRITY=PASS` is final in FINAL_ACCEPTANCE.

## 4. F01 — independent reference, B1 execution, numeric matrix

### 4.1 B1 identity, dispatch proof, static ISA (V16-F01-01..03)

- Clean source `f4036ff9…`, `.so` `6f0f6a47…`, device code `bfa419f8…`; audit source `72145cf4…`, `.so` `a0eb519f…`, device code `d6effd9f…`. B1 loaded in place of B0: B0 extension absent from `/proc/self/maps`, B1 present; no function-level monkeypatch. Compiler AMD clang 24.0.0git / HIP 7.16.26385, flags `-O3 -D__HIP_PLATFORM_AMD__=1 --offload-arch=gfx1100`.
- Device-side audit counters after prefill, over 9,434 graph steps: **quant blocks 24,000,096 = 2,544×9,434; quant launches 1,028,306 = 109×9,434; GEMV blocks 317,586,176; GEMV launches 1,556,610 = 165×9,434**. All equal the program-derived expectations.
- Static gfx1100 ISA: 16 `v_dot4_i32_i8` instructions per GEMV kernel; both quant and GEMV kernels present. Dynamic per-instruction DOT4 count NOT measured; not WMMA.

### 4.2 Numeric qualification matrix

**Main 2,310-call capture: 6,164,480 codes / 48,160 blocks**

| comparison | code mismatch | agreement | max diff | scale rel max | dequant rel L2 max | frozen activation threshold reading |
|---|---:|---:|---:|---:|---:|---|
| R_exact vs B1 | 0 | 1.0 | 0 | 0 | 0 | 4/4 PASS |
| R_oracle vs B1 | 25 | 0.999995944508 | 1 | 5.347590985e-3 | 7.68508e-4 | scale FAIL, dequant FAIL |
| R_oracle vs B0 | 25 | 0.999995944508 | 1 | 5.347590985e-3 | 7.68508e-4 | scale FAIL, dequant FAIL |
| R_oracle vs R_exact | 25 | 0.999995944508 | 1 | 5.347590985e-3 | 7.68508e-4 | scale FAIL, dequant FAIL |
| R_legacy vs B0 | 668 | 0.999891637251 | 1 | 1.05871e-7 | 1.51846e-3 | inherited dequant FAIL |

The 25 oracle-vs-exact code differences are in 10 blocks / 10 calls: seq 512, 620, 983, 1043, 1084, 1523, 1644, 1645, 1903, 2138. Worst scale block 31765 (seq 1523, `6.o`, transition): amax 0.09130859375 → 0.091796875; scale 0.0007189653 → 0.0007228100; 16 of the 25 code flips. Root cause: 64 rotated bf16 values differ because torch float64→bfloat16 routes via float32; the exact value is a few e-9 from a midpoint, float32 rounds onto the midpoint, RNE-to-even takes the wrong side. Thresholds: scale ≤1e-6, code agreement ≥0.999, max code diff ≤1, dequant ≤1e-4. Validated: exact rational Hadamard sum equals the float64 matmul for 6,164,480/6,164,480 values; bf16 decode 100%; 18,210 exact float32 half-ties, 0 RNE violations; 651 legacy-reciprocal counterfactual mismatches reproduced (V16-F01-05).

**Extended 4-request capture: 9,240 calls / 24,657,920 codes / 192,640 blocks (B_p031_c0, B_p022_c0, B_p120_c0, B_p101_c0)**

| comparison | mismatch | agreement | max diff | scale rel max | dequant rel L2 max |
|---|---:|---:|---:|---:|---:|
| R_exact vs B1 | 0 | 1.0 | 0 | 0 | 0 |
| R_exact vs B0 | 1 | 0.9999999594 | 1 | 0 | 1.96597e-4 |
| B0 vs B1 | 1 | 0.9999999594 | 1 | 0 | 1.96596e-4 |
| R_oracle vs R_exact | 143 | 0.9999942006 | 1 | 7.51879e-3 | 2.21836e-3 |
| R_oracle vs B0 | 144 | 0.9999941601 | 1 | 7.51879e-3 | 2.21836e-3 |
| R_oracle vs B1 | 143 | 0.9999942006 | 1 | 7.51879e-3 | 2.21836e-3 |
| R_legacy vs B0 | 3096 | 0.9998744420 | 1 | 7.14285e-3 | 2.55382e-3 |
| R_legacy vs B1 | 3095 | 0.9998744825 | 1 | 7.14285e-3 | 2.55382e-3 |

143 differences per slot: B_p031_c0 22, B_p022_c0 16, B_p120_c0 41, B_p101_c0 64. 310 rotated values, 3 scale blocks, 72 code blocks. Worst dequant at seq 5530 (B_p120_c0, `14.o`); worst scale block 115299, seq 5530. Threshold reading unchanged: code agreement PASS, maxdiff PASS, scale FAIL, dequant FAIL. Under R_exact, the 1-code residual also gives dequant 1.96597e-4 > 1e-4 (FAIL for R_exact-vs-B0 on the extended set). (V16-F01-07)

### 4.3 The localized 1/24,657,920 residual (V16-F01-08)

| field | value |
|---|---|
| request / slot | B_p031_c0 (zh_short) |
| step / phase | 3 (0-based of 14), abc; seq 577 |
| layer / module | 13 / `13.down`; K=6144 |
| block-in-call / channel | 8 / 126; flat 1150; global code 1539198 |
| codes | R_exact 70; B0 71; B1 70; R_oracle 70; scale all 0.0018992987461388111 |
| exact rotation | 147639492343 / 1099511627776 = 0.1342773360584033; midpoint 0.13427734375; difference −7.6915967e-9 |
| path | R_exact/oracle bf16 0.1337890625 → code 70; B0 fp32 butterfly pre-bf16 exactly midpoint → tie-to-even → 0.134765625 → code 71 |
| propagation | 199/2048 immediate GEMV bf16 outputs differ (max abs 3.042e-4; rel L2 1.684e-4); R_exact vs B1 0/2048 |

B1 eliminates the residual exactly: R_exact vs B1 = 0/24,657,920. Whether this changes logits needs a dedicated replay: NOT measured. The main capture oracle-vs-B0 25 code diffs change 143–467/1024–2048 immediate outputs per affected call — not inert at module output; logits effect unmeasured.

### 4.4 Synthetic matrix (V16-F01-09)

126 fixed-seed cases / 403,968 codes / 3,156 blocks (structural, tiny/clamp, extremes, quant boundary, rounding ties, random stress). R_oracle vs R_exact: 2 code mismatches (agreement 0.9999950491, max diff 1), scale 0, dequant rel L2 max 5.8045e-4 (FAIL 1e-4); 638 exact float32 half-ties, 0 RNE violations; 124/126 cases pass all four measured thresholds. Only random_stress has mismatches (2); same double-rounding mechanism.

### 4.5 Gate reading (no blanket numerical PASS)

**No candidate passes both R_exact and R_oracle**; thresholds unchanged. Final `INT8_ACTIVATION_NUMERICS = FAIL_UNRESOLVED_REFERENCE_INCONSISTENCY`. B0 is kept (V16-F01-10).

## 5. F02 — first divergence, tie correction, repeatability, independent trajectories

### 5.1 Step-27 first divergence (V16-F02-01)

At step 27 the first difference is quant call 2938 = step 27, ord 104, layer 26 `down_proj` (K=6144, 48 blocks). Block 24 (flat 3072..3199), channel 11 (flat 3083) is the amax element: amax 2.28125 in R_exact/B1 vs 2.265625 in B0; scale 0.01796259917318821 → 0.017839567735791206 (0.6897%); 53/128 codes in that block change. Everything before this call is bit-identical (layers 0..25 all captured tensors; layer 26 down_in equal). Exact fp64 Hadamard sum −2.2734374160063453 is 8.3994e-8 above the bf16 midpoint −2.2734375 (on the −2.265625 side). R_exact: float64→float32 lands exactly on the midpoint → RNE-to-even → −2.28125 (u16 49170). B1 same. B0 fp32 butterfly pre-bf16 −2.273437261581421 → −2.265625 (u16 49169). R_oracle true single RNE → −2.265625 (u16 49169) = B0. On the trigger call R_oracle vs B0: 0/6144 code, 0/48 scale; R_oracle vs R_exact/B1: 53 codes + 1 scale. After step 27: 66,954 logit entries differ, max |Δ| 0.0625, relative L2 0.0035757 (top1 unchanged 15, top5 overlap 0.8). Layer-27 KV from step 27 onward is the only persistent KV difference; steps 28–30 differ only at layer-27 attention with equal q/k/v inputs.

### 5.2 Causal substitution and limits (V16-F02-02)

Replacing only the step-27 `26.down` quant output on B0 with R_exact captured (codes, scale) restores bit-identical R logits for rows 0..33; new divergence at step 34 (second independent trigger, not localized). Both intervention jobs exited 1 after the injection succeeded because of a post-run chunk-slice comparison bug; the logits arrays are intact (45-row and 9,436-row files) and numbers were recovered offline (`result_recovered.json`, `recovery_vs_primary_R.npz`). The fixed path was not rerun; the reverse direction (R + B0 quant) did not run. Do not report these jobs as clean exit-0 results.

### 5.3 Tie correction (V16-F02-03)

| quantity | value |
|---|---:|
| strict canonical np.argmax top1 agreement R vs B0 | **0.9774244833** (213/9,435 mismatch) |
| first strict top1 divergence | **step 728** |
| legacy top_rows top1 agreement | 0.9617382088 (361/9,435 mismatch) |
| legacy first top_rows mismatch | step 210 (not a strict divergence) |
| top1 max value equal | 5,601/9,435 (0.59364) |
| strict mismatches with equal max value (tie mismatch) | 105 |
| tie-aware top1 agreement (1 − 108/9,435) | 0.9885533 (still <0.99) |
| ref top1 margin == 0 | 526/9,435 |

At step 210 R top1 candidates 91 and 96750 are exactly tied at 22.0; canonical argmax = 91 for both (B0 also 91, max 22.0): not a strict mismatch. At step 728 R top1 17 = 20.875 is exactly tied with 23 = 20.875; B0 top1 23 (20.875), 17 = 20.75; top5 sets identical. The old "first 210" claim is a top_rows/argpartition tie-ordering artefact; keep it as history only.

### 5.4 Repeatability (V16-F02-04)

Three fresh processes replayed the full 9,435-step sequence. R_exact, B0, B1 repeats have the same logits array SHA-256 as their primaries (R/B1 `603dc0f8…c9d1dc`; B0 `bccde300…31607f`); max abs diff 0; top1 1.0; top5 1.0. Step-time medians differ ≤0.4%. No non-determinism observed.

### 5.5 Independent trajectories (V16-F02-05)

| slot | steps | top1 | top5 | relL2 max | max abs | first diff | verdict |
|---|---:|---:|---:|---:|---:|---|---|
| B_p185_c1 (zh short) | 3,564 | 1.0 | 1.0 | 0.0 | 0.0 | none | PASS |
| B_p042_c0 (zh long) | 12,583 | 1.0 | 1.0 | 0.0 | 0.0 | none | PASS |
| B_p090_c0 (en longest) | 13,098 | 1.0 | 1.0 | 0.0 | 0.0 | none | PASS |

29,245 predeclared steps; per-slot logits arrays equal SHA-256 for R and B1. **R-vs-B1 only**: B0 independent arms were queued later (850) and did not run at report time; no B0 independent claim.

### 5.6 Ruled out (V16-F02-06)

fp32 butterfly arithmetic error (oracle agrees with B0); attention numeric difference; graph-vs-eager (eager logits bit-identical to graph logits for all three arms, steps 0..30); measurement/hook perturbation (3,270/3,270 quant inputs equal captured activations; simulations reproduce captured codes/scales); a single smooth cumulative drift. Confirmed: reference implementation inconsistency (R_exact != its single-RNE contract). Diagnostic capture covers steps 0..30 plus 726..730; not the whole per-layer trajectory.

## 6. F03 — B2 true single-RNE candidate and production decision

| item | result |
|---|---|
| build | distinct extensions: clean `yue2_int8_block_gemv_b2_clean_bcd9ba18`, audit `yue2_int8_block_gemv_b2_audit_a4f5d11d`; source `bcd9ba18…` / `a4f5d11d…` |
| vs R_oracle | 0 code / 0 scale / 0 dequant / 0 rot_u16 diff (6,164,480 values; 2,310 calls); 126/126 matrix; all 4 thresholds PASS |
| vs R_exact | 25 code mismatches (10 calls), agreement 0.9999959445, scale 0.0053191464 FAIL, dequant 0.0007684970 FAIL |
| forced replay vs R_exact | top1 0.9730789613 FAIL; top5 0.9703868574; relL2 mean 0.00826796, median 0.00678273, P95 0.01815546, max 0.06131890 (step 68) FAIL; max abs 0.68530273 (step 1301); first nonzero 4; first top1 258; 254 mismatches; greedy sequence changed |
| performance | interleaved medians K=2048: B0 5.888, B1 5.906, B2 5.815 µs; K=6144: 5.950 / 5.998 / 5.634 µs; AR step median B2 0.0192105 vs B1 0.0192085 s; no measurable regression |
| decision | **NOT ADOPTED; B0 production kept**; adopting would require new full 384-candidate generation and all four metrics (F09 rule) |

Not done: B2 independent trajectories/repeatability, B2 extended capture, B2-specific GEMV. (V16-F03-01..04)

## 7. F08 — HIP Graph recomputation (warmup-excluded)

| quantity | all events | of which warmup | excluding warmup |
|---|---:|---:|---:|
| instrumented requests | 19 | 1 | **18** |
| AR step-graph replays | 43,701 | 1,154 | **42,547** |
| NAR velocity-graph replays | 1,216 | 64 | **1,152** |

Excl-warmup AR phase split: abc 9,687, transition 50, semantic 32,810; all events: 9,814 / 53 / 33,834. All 19 requests include exactly one `f02_warmup` (1,154 AR = 127+3+1,024; 64 NAR; 5 topk; 1 capture). Warmup-excluded topk 46; AR captures 7. Per-request accounting: 19/19 reconciliation_ok=true; sum(observed)=sum(expected)=43,701; request_end counts equal raw events for AR/NAR/topk (0 mismatches). Topk 51/51 on `fused_small_k` (19 eager first + 24 capture_warmup + 8 capture_body); AR captures 8, NAR 9, recaptures 0, evictions 15; cache acquire 8 miss + 9 capture + 21 hit; `ar_path=step_graph` 19/19; 0 eager fallback. Source: 45,284 event lines sha256 fd94fa63…, request reconciliation 19 rows sha256 d1cc04a3…; hook digest c090b684…, worker pid 567494.

**Boundary:** source-level in-worker hook, not a device-side hardware counter, not rocprof. No dynamic DOT4 count. This is inherited v1.5 instrumented-worker evidence independently re-tallied in v1.6; valid because no production path change (B0 kept). If any production change is adopted, F08 must be rerun. (V16-F08-01..03)

## 8. F10 — metric-data repair, RTF cohorts, second independent CPU validator

### 8.1 What was repaired (V16-F10-01..02)

- v1.5 `winner_changes.csv` set both `fallback_c0_per` and `fallback_c1_per` to the prompt fallback winner PER for 192/192 prompts. After repair: **189/192 rows were wrong (96 c0 cells + 93 c1 cells)**; the 3 genuine PER-tie prompts (p015, p118, p120) explain why it is 189 not 192. All 384 fallback PER cells (from D `candidate_scores_B.csv`, byte-identical F copy) and all 384 native PER cells (from F `candidate_scores_B.csv`) were recomputed and match source strings. p105 fallback c0 = **6.354988399071925**, c1 = **0.9891724671307038** (native p105: 0.2877030162412993 / 0.9876256767208044). Native cells were already correct.
- 55 fallback→native winner flips are unchanged; flip_v13_to_native 79 unchanged. 55 flips = 55 out + 55 in = **110 selected-slot identifiers**; intersection 137, union 247. The old choice of a single `selected` RTF column was the v14-fallback cohort; it is replaced by three explicit flags and removed. All 17 non-selection columns and row order reconstruct exactly from `generation_runs_B.jsonl` (0 mismatches).

### 8.2 RTF reconstruction (V16-F10-03..04, 06)

Formula: audio_seconds = frames/48000; rtf = client_wall_s/audio_seconds; weighted = sum(client_wall_s)/sum(audio_seconds); P50/P95 = numpy linear interpolation type 7; RTF<1 uses raw unrounded rtf. All 384 rows: sample_rate 48000, status success.

| cohort | n | weighted RTF | mean RTF | P50 | P95 | RTF<1 | sum wall s | sum audio s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| all_384 | 384 | **0.938151952953704** | 0.921263718994 | 0.910882104663 | 1.106165931880 | 308 | 81,364.53792 | 86,728.528 |
| selected_v14_fallback | 192 | 0.9312214195494926 | 0.916179891006 | 0.906276204385 | 1.097198489101 | 160 | 40,139.800155 | 43,104.464 |
| selected_v15_native | 192 | 0.9274021938873768 | 0.913346606338 | 0.904756406256 | 1.061446744478 | 164 | 39,911.369209 | 43,035.664 |
| selected_v16_final | 192 | 0.9274021938873768 | 0.913346606338 | 0.904756406256 | 1.061446744478 | 164 | 39,911.369209 | 43,035.664 |

The 0.93122142→0.92740219 change is **cohort composition only** (55 evaluator-driven winner flips), same generation ledger client_wall_s; NOT a timing result or speed gain. selected_v16_final is derived from the current F candidate table (equals v15 native) and is not hardcoded: regenerate it if any production change is adopted. (V16-F10-04)

### 8.3 CPU validator and tests (V16-F10-05)

Second independent pure-Python CPU validator (no numpy; does not import v15 recompute or v16 metrics lib): **PASS — 100 checks, 0 errors**; automated regression tests **27/27 PASS** (c0 win, c1 win, PER tie, tie-break, fixture recomputes). It reads raw ledgers: 384 candidate rows, 1,536 native ASR repeats, 1,536 fallback repeats, 1,536 metric rows (384 each of four metrics), 192 selected, 384 RTF rows, 1,536 candidate values, 768 selected values, 0 Q3O; PER numerator/denominator checks; aggregates; selection; hash identity; audio sha links. (V16-F10-05)

### 8.4 Named textual corrections C1–C8 (must be used verbatim in spirit)

1. **C1 denominators:** VAE decode 3,067.982410 s / audio 86,728.528 s = **3.54% audio**; / client wall 81,364.53792 s = **3.77% client wall**; decode+write = **3.84% client wall** (3.60% audio). Never 3.84% of audio. RTF excl VAE 0.902119; VAE contribution 0.036033.
2. **C2 VAE timing:** v1.6 F04: 48 real latents, V0 1644.677 s → V1 112.619 s, **14.60×** steady-state (V16-F04-05); v1.5 11-input 14.83× is history only. Same Legacy VAE, fixed-latent (V0 original MIOpen find; V1 MIOPEN_FIND_MODE=FAST). Not an independent decoder, not whole-song, no quality claim.
3. **C3 graph "19" includes 1 warmup:** warmup-excluded 18 requests, 42,547 AR (9,687+50+32,810), 1,152 NAR, topk 46, AR captures 7; inclusive 19 / 43,701 / 1,216 / topk 51 / captures 8. Label accordingly.
4. **C4 native PER != fallback PER:** native all-384 17.755349% vs fallback 37.616932%; selected 8.410751% vs 17.406889%; PER exact 7/384, native better 360, worse 17, equal 7. Never pool or substitute.
5. **C5 winner list change is not a speed gain:** 55 flips are evaluator-driven; RTF cohort change 0.93122142→0.92740219 is composition.
6. **C6 versioned CANCELLED / FAIL statuses, do not launder:** v1.5 baseline 11 PASS / 5 FAIL / 1 PASS_WITH_SCOPE / 1 CANCELLED_BY_USER; v1.6 (F04+F05+F06+F07-updated) counts as in §15; Q3O CANCELLED_BY_USER.
7. **C7 formal vs diagnostic:** formal four metrics only; denominators; diagnostics (anomaly audit, sensitivity, ablation, fixed-latent timing) separate; formal PER is native only.
8. **C8 tie correction:** strict np.argmax 0.9774244833 (213/9,435), first 728; legacy 0.961738 (361/9,435)/210 is a top_rows artefact.

## 9. F04 — complete VAE V0/V1 pairing, numerics, repeatability and quality (V16-F04-01..12)

**Delivered:** `F/V16_F04_VAE_REPORT.md` (generated 2026-12-27T11:23:23Z; owner f04-vae) — a 24-prompt / 48-real-latent V0/V1 four-arm paired validation (48 real + boundary3 = 51 inputs). Prereg `PREREGISTRATION_V16_F04.json` sha `73fd9446…`, addendum1 `e45f45ba…`, tolerance `87a29db3…` unchanged. **Gate verdicts below are from F04 report §0 (lead-confirmed); the on-disk `MISSION_STATUS.json` is the 05:41:36Z pre-F04 snapshot (four VAE gates IN_PROGRESS) and must be refreshed.** F04 is not a new 384-song quality table.

| F04 gate / judgement | verdict | basis |
|---|---|---|
| VAE_COMPLETE_PAIRING | **PASS** | 24/24 prompts → 96/96 arms; every cell n=48: fallback PER 48, native PER 48, SongBench 48, MuQ-MuLan 48, AllMusicCaps 48; all original 7 complete |
| VAE_NUMERICS | **PASS** | 51/51 inputs pass all 8 inherited thresholds; boundary 1023/1024/1025 pass |
| VAE_REPEATABILITY | **PASS_WITH_DEVIATION** | V1 51/51 two-process ×5 steady bit-identical; V0 two-process only 17/51 (8 anchors + boundary3 + 6-new); 34/51 single-process unresolved deviation |
| VAE_WINNER_STABILITY | **NOT_CLEAN** | native 1/24 flip (prompt 12, from V0-c1 new 4/4 truncation B_p012_c1); fallback 6/24 flips (71,75,103,105,114,149) |
| VAE_NUMERICAL_QUALIFICATION | **NOT_CLEAN** | numeric PASS but PCM24 0/51 + new anomaly/winner flip → inherited `pcm24_rule` no-winner-flip clause not cleanly satisfied |

**Pairing and coverage (V16-F04-01).** 24 prompts = original 7 `[5,25,59,105,115,164,185]` + anomaly_extra 10 + representative_extra 7; reporting groups history_anomaly **13** / representative **11**; zh 12 / en 12; 15 genres; length 8/8/8; PER bands 4/11/9. Every prompt has four arms V0-c0/V0-c1/V1-c0/V1-c1; every arm has both evaluators (4 real ASR repeats each) and three metrics. **96/96 arms complete.**

**Numerics, boundary, identity, PCM24 (V16-F04-02..03).** 51/51 inputs pass all 8 inherited thresholds (48-real worst: max_abs **1.908e-4** ≤5e-4; NRMSE **3.502e-6** ≤1e-5; SNR **109.11 dB** ≥80; multires_logmag 2.415e-6; peak_rel 1.174e-6; rms_rel 4.647e-9; silence_diff 5.378e-7; clip_diff 0). Boundary 1023/1024/1025 all PASS (max_abs 2.424e-5 / 2.296e-5 / 1.356e-5; SNR 113.67 / 113.84 / 115.57 dB). V1 identity: 48/48 interleaved fp32 == v1.4 formal; FLAC/PCM24 0 mismatch; V1 identity check PASS. **But V0↔V1 is not bit-identical: FP32 0/51, PCM24 0/51; PCM24 mismatch fraction median 0.651 (0.457–0.742), max LSB24 1600; boundary PCM24 eq false.** Never write "bit-identical / lossless".

**Repeatability (V16-F04-04).** V1: 51/51 two independent processes ×5 steady bit-identical (start1 51/51, start2 51/51, cross-process 51/51, all-5 51/51). V0: 51/51 have ≥5 steady timings, within-process bit-identical (start1 43/43, start2 9/9); **but only 17/51 have two-process evidence** (8 v1.5 anchors + boundary3 + 6-new subset), **34/51 are single-process** → unresolved deviation. `VAE_REPEATABILITY=PASS_WITH_DEVIATION`; literal all-input two-process requirement NOT met for V0. V1 start2 cold-vs-steady 50/51 (B_p029_c1); steady equals 51/51.

**Timing and MIOpen state (V16-F04-05..06).** Sum of per-latent steady medians over 48 real latents: V0 **1644.677 s** → V1 **112.619 s** = **14.60×** (paired median 14.59×, range 14.41–15.25×; audio 10,688.7 s); cold first-call sum V0 3529.3 s vs V1 156.2 s. Same Legacy VAE, fixed-latent steady state; **not an independent decoder, not whole-song acceleration**; v1.5 11-input 14.83× is superseded for v1.6 by 14.60×. V0 default find: user_db 280 records / 446 solver entries → 1,000 records; V1 FAST: 0 records; cache 139,264 B vs 86,016 B. **Per-launch solver names were not traced.**

**Quality (V16-F04-07..10).** V0−V1 per-candidate PER delta (pp; positive = V0 worse) — native all n=48: mean **+0.11**, median 0, range −1.83..+5.26, abs>1pp **4**, >5pp **1**, V0 worse 8; ASR selected text equal **21/48** (27 changed). Fallback all n=48: mean **−4.05**, median 0, range −587.32..+401.05, abs>1pp **15**, >5pp **5**, V0 worse 14; text equal 16/48 (32 changed). Truncation: native V0 7 / V1 6, **new on V0 = B_p012_c1**, resolved none; empty 3/3. Fallback V0 8 / V1 9, **new on V0 = B_p071_c0**, resolved B_p105_c0, B_p164_c0; empty 4/4. **Winner:** native **1/24 flip — prompt 12** (V0 31.35/33.45 → c0; V1 31.35/29.07 → c1; margins 2.10/2.28 pp; driven by V0-c1 new 4/4 truncation); fallback **6/24 flips — 71,75,103,105,114,149**; self-repeat noise **0.000 pp** in every arm (all 4 repeats text-identical) → flips beyond noise. Four-metric delta (V0−V1): SongBench mean +0.00059 (max 0.01318; >0.01: 2), MuQ-MuLan −0.00012 (max 0.01011; >0.01: 1), AllMusicCaps −0.00008 (max 0.00262; >0.01: 0). Report groups: history_anomaly 13/26 — native mean +0.23, max 5.26, 1 native flip / 4 fallback flips, 16 native text changes, 1 new native truncation; representative 11/22 — native mean −0.03, max 0.73, 0 native flip / 2 fallback flips, 11 text changes, 0 new native truncation.

**p105 RCA (V16-F04-11).** V1-c0 fallback **635.50%** (8,217 edits, 4/4 4096-token truncation) vs V0-c0 fallback **48.18%** (623 edits, 0/4); native V1-c0 28.77% (372 edits, 0/4) vs V0-c0 29.47% (381, 0/4) → no native p105 anomaly and no flip (+0.70 pp). Waveform near-identical (max_abs 1.784e-5, NRMSE 1.515e-6, SNR 116.39 dB) but PCM24 differs in 74.0% of values (max 150 LSB24) and mp3 sha differs. The same V0 audio fallback was 19.799% in v1.5 supplementary vs 48.18% in v1.6 (3/8 anchors equal, 5/8 differ) → fallback PER is not stable across runs/batch composition; the 635.499% historical value is a fallback 4/4-truncation outlier; evaluators must not be mixed.

**Gate reading (V16-F04-12).** `VAE_NUMERICS=PASS` is a numeric-threshold PASS; but `VAE_WINNER_STABILITY=NOT_CLEAN` → **`VAE_NUMERICAL_QUALIFICATION=NOT_CLEAN`** (report code `NOT_CLEAN_NUMERIC_PASS_PCM24_RULE_NOT_SATISFIED`); never write "VAE numeric gate clean PASS / VAE lossless / winner stable". F04 adopted no production change; the formal 384 four-metric baseline is unchanged; no full-384 rerun was performed.

## 10. Inherited v1.5 native-PER four-metric baseline (retained; re-verified in v1.6)

| scope | n | micro PER | SongBench | MuQ-MuLan | AllMusicCaps | Q3O |
|---|---:|---:|---:|---:|---:|---|
| all-384 | 384 | **17.755349%** (55,081/310,222) | 6.709830 | 0.501164 | 0.405755 | 0/384 CANCELLED_BY_USER |
| selected-192 (native-PER four-metric selection) | 192 | **8.410751%** (13,046/155,111) | 6.720979 | 0.503760 | 0.409897 | 0/384 CANCELLED_BY_USER |

CIs (20,000 prompt-level language-stratified bootstrap, seed 74074, 95% percentile): all-384 PER [11.550348, 26.787221], SB [6.663082, 6.753326], MuLan [0.487813, 0.514299], AMC [0.385694, 0.426166]; selected-192 PER [6.906316, 10.120847], SB [6.669672, 6.769483], MuLan [0.490327, 0.517345], AMC [0.388748, 0.431144]. (V16-WSB-03)

**Mandatory diagnostics (native):** 8 candidates 4/4-truncated (32 repeats); 4 candidates empty (16 repeats); 3 candidates PER>100% (max B_p135_c0 1339.6%); 2 selected candidates 4/4-truncated (B_p103_c0, B_p139_c1). Generation: 376/384 ABC and 378/384 semantic natural EOS; 10 candidates hit at least one cap; 2 selected (B_p113_c1, B_p164_c1). All retained unfiltered. **All-384 micro PER is not a quality estimate; selected-192 is descriptive, single campaign.** (V16-WSB-04)

**Selection rule (unchanged):** candidate = min over 4 repeats of (PER, edits, |hyp−ref|, repeat_index); prompt winner = min over c0/c1 of (PER, edits, |hyp−ref|, candidate_index); winner carries all four metrics. (V16-WSB-05)

## 11. F06 — native ROCm vLLM truncation / empty-output anomaly audit and sensitivity (V16-F06-01..14)

**Delivered:** `F/V16_F06_NATIVE_REPORT.md` (generated 2026-12-27T11:28:14Z; owner f06-native). Machine verdict **`F06_V16_COMPLETE_NO_EVALUATOR_DEFECT`**; `evaluator_engineering_defect_found=false`; `formal_results_rerun_required=false`. **F06 is an audit plus exploratory sensitivity; the frozen v1.5 native PER record is unchanged and no 384×4 rerun was run.**

| F06 item | result |
|---|---|
| anomaly enumeration | 12 slots: **8 all-4-truncated + 4 empty**; selected = 2 truncated (B_p103_c0, B_p139_c1) + 1 empty (B_p120_c0); 384/384 all-4-identical; no partial truncation |
| input integrity | 384/384 PASS; FLAC/npy/wav/manifest sha equal; 1 chunk per 384; max 359.999 s; total 86,728.7 s; 12 anomaly normalize bit-equal 12/12; RMS −18.0..−14.7 dBFS (non-silent) |
| context sanity | max prompt 4,695; max prompt+gen 8,791 (53.7% of 16,384); 0 over-context / 0 errors; 1536/1536 complete; non-truncated max gen 794, p99 734; 4,096 ≈5× largest legitimate output |
| E0 frozen replay | 48 calls, 879.4 s; 48/48 fields equal (token ids, text, finish_reason, generated_tokens, PER); exact=true |
| root cause | 8× `MODEL_RECOGNITION_LOOP` + 4× `MODEL_EMPTY_LANGUAGE_NONE`; evaluator engineering defect 0/12 |
| sensitivity (exploratory) | S1 cap 8192 / context-fill: 8/8 still length; trunc8 micro 2.573→4.944→7.068; S2 seg30 all12 2.1785→0.3040 (10/12 better), seg60 0.3260; S3 ctx30 0.4684; S4 repetition stop trunc8 0.6568 (mixed); S5 forced language empty4 1.0→0.1753 (4/4 recovered). **None adopted.** |

**Anomaly enumeration (V16-F06-02).** 1536 rows / 384 slots / 4 repeats; 1504 stop + **32 length**. 8 all-4-truncated slots: `B_p012_c0`, `B_p053_c0`, `B_p090_c0`, `B_p101_c0`, `B_p103_c0`, `B_p105_c1`, `B_p135_c0`, `B_p139_c1` (4 repeats each; eos=false). 4 empty slots: `B_p120_c0`, `B_p120_c1`, `B_p125_c1`, `B_p188_c1` (16 repeats; finish_reason=stop, eos=true, generated_tokens=4, token ids [11528,2240,151704,151645], raw `language None<asr_text>`). 384/384 all-4-identical text/token_ids/PER; no partial truncation; selected = 2 truncated + 1 empty.

**Inputs, context and E0 (V16-F06-03..06).** Input integrity 384/384 (FLAC sha==ledger; npy/wav/manifest sha; 1 chunk per 384; max 359.999 s; total 86,728.7 s; 12 anomaly normalize bit-equal 12/12; RMS −18.0..−14.7 dBFS; anomaly 3,072.9 s). Context sanity: max_model_len 16,384; max_tokens 4,096; max prompt 4,695; max prompt+gen 8,791 (53.7%); 0 over-context; 0 errors; 1536/1536 complete; non-truncated max gen 794, p99 734 → 4,096 is ~5× the largest legitimate output. 8/8 truncated outputs use dataset language; 4 empties return language None; the 5 global language-mismatch slots are none of the anomalies; reference-token checks 384/384. **E0 frozen replay** (vLLM 0.36.0+rocm101, 12 slots ×4, 48 calls, 879.4 s) **48/48** fields equal; `n_token_finish_equal=48`, `n_all_fields_equal=48`, `exact_reproduction_pass=true`.

**Loop mechanism (V16-F06-05).** All 8 truncated slots are deterministic greedy token-repetition loops: onset 16–696 tokens, period 1–17, repeat count 200–3,889. Frozen `detect_and_fix_repetitions(threshold=20)` collapses 6/8; p090 (period 72) and p135 (period 21) are not collapsed and carry the worst PER (10.69, 13.40). The loop phrase is in the reference lyrics for 5/8. A loop-onset prefix diagnostic gives 3634/7291 = **0.498** micro PER vs frozen 2.573 (diagnostic only, NOT an evaluator; not substituted).

**Sensitivity (V16-F06-07..11; all exploratory, no frozen record changed).** **S1/S1B cap:** 8192 → 8/8 still length, trunc8 micro 2.573→**4.944**; context-fill (max_tokens 11,688–14,435) → 8/8 length, prompt+generated=16,383, micro **7.068**; first 4096 tokens bit-identical to frozen 8/8 → the 4096 cap is not the cause and a larger cap is not adopted. **S2 segmentation:** 30 s low-energy chunks → all12 2.1785→**0.3040**, trunc8 0.3389, empty4 0.1999; 10/12 slots >0.01 better (10/12 >0.05), 103/110 chunks stop (7 length); 60 s → all12 0.3260, trunc8 0.3680, empty4 0.2007, 9/12 >0.01 better, 55/57 stop. **S3 context-conditioned 30 s:** all12 0.4684, trunc8 0.3620, empty4 0.7862; 8/12 >0.01 better, 3 worse; mixed. **S4 repetition stop:** 8/8 finish_reason=repetition (no length fallback), trunc8 2.573→**0.6568**, 3 better / 3 worse (mixed), not recommended standalone; S4B min_count=3 not run. **S5 forced language:** 4/4 empties recovered (PER 1.0→0.1212 / 0.0303 / 0.3643 / 0.0228; empty4 micro 1.0→**0.1753**; all stop). **These are new evaluator designs, not fixes of an implementation error; none is adopted.**

**Root cause and conclusion (V16-F06-12..14).** Root-cause classes: 8× MODEL_RECOGNITION_LOOP + 4× MODEL_EMPTY_LANGUAGE_NONE; evaluator engineering defect **0/12**; `formal_results_rerun_required=false`. Content is a descriptor contributor only (5/8 loop phrase in reference lyrics; p090 generation-truncated at 360 s; empties non-silent with normal RMS; reference non-empty), not an independent cause. **The frozen 384×4 native PER identity stands; no record was changed**; 32 truncated + 16 empty repeats are still included; selected includes 2 truncated + 1 empty → still a limitation. If the lead adopts a new evaluator identity, a full 384×4 rerun (1536 slot-repeats) + selection/aggregate recompute is required; conditional costs: seg30 8,490 s=2.36 h (3,105 chunks/pass; 12,418 calls), seg60 5,770 s=1.60 h, force-language 3,133 s=0.87 h, repetition stop 3,795 s=1.05 h, cap8192 5,428 s=1.51 h (not recommended); none launched. Remaining limits: sensitivity is 1 repeat/variant (not a repeatability study), only 12 slots, simple space-join chunks, no listening/regeneration, 5 non-anomaly language mismatches not investigated, no global re-score, no transcript text in report.

## 12. F05 — ASR inner batch 1/2/4/8 and environment isolation (V16-F05-01..16)

**Delivered:** `F/V16_F05_ASR_REPORT.md`; prereg sha `a47baa46…` (frozen 2026-12-27T04:05:34Z); `GATE_VERDICTS_F05.json` (recorded 15:50:00Z): **ASR_BATCH_CAUSAL_EXPERIMENT = PASS**, **ASR_ENVIRONMENT_ISOLATION = PASS**. F05 is single-machine diagnostics on the RX 7900 XTX: no formal 384×4 re-score, no remediation of the 31 PER differences; the historical W7900D H↔D cause is **UNPROVEN**.

| F05 item | result |
|---|---|
| Stage R identity | D1 **1/1 exact** (B_p065_c1 51.2476%, edits 534, hyp 1111, gen 590, text sha 190b45e3…); D2 **8/8 exact**; E1 **8/8 exact to E1 trial1** (per 36.9594–67.3077% etc.) |
| ENV isolation | 16 fresh-process conditions; **OMP_NUM_THREADS** sufficient+necessary for E1→D1 on B_p065_c1: E0 59.0211%→E_OMP8 51.2476% D_exact; FULL_NO_OMP returns to 59.0211%; 5/16 D_exact; other env vars no effect; sdpa all; threads 12→8 |
| holdout validation | pre-registered independent holdout8: probe_e1 env + OMP_NUM_THREADS=8 only → **8/8 D_exact** (288.2 s) |
| mechanism | OMP changes torch-CPU STFT log-mel (float32 max abs 1.19e-7; 107,791/4,236,672 values differ; after bf16 cast 26/4,236,672 elements differ, max 4 int16); prompt/mask/waveform hashes identical; first greedy divergence at generated index 101 (margin 0.0 vs 0.25; tokens 50285 vs 95312); CPU-only feature extraction reproduces both hashes |
| inner batch | focus8 full v1.4 env: B1 8/8 D exact; inner 2/4/8 each change **7/8** (only B_p085_c1 unchanged); mean Δper −1.73/−5.32/−5.03 pp; max abs 32.69/33.17/33.17; 4/5/5 toward H; divergences are near-ties (0–0.5). **B8 does not reproduce H** (h_metric 0/8, h_triple 0/8 on focus8 and p065_orig8; only B_p065_c1 has per+edits=H but hyp 986 vs 999); B8 feasible (232 s, no OOM) |
| outer vs inner | OUTER1_INNER8 == B1 **8/8**; OUTER4_INNER8 == B4 **8/8** → outer size not an independent knob; only inner-batch membership/padding acts. Batch-mode generated_tokens is padded width (e.g. 587); use valid_token_count; do not compare to H per-slot tokens |
| Stage A | **A_I1_full 50/50 D_exact** (4281.7 s; 200 calls; 31/50 differ from H on PER) |
| A_I8 / deviations | **pre-registered A_I8_full NOT_COMPLETED** (timeout; F05-DEV-01; no claim); A_I8_len_ordered_exploratory **OOM**, no claim (F05-DEV-02); A_I8_len_ordered_robust_exploratory: 50 slots complete; D_exact 4/50, changed 33/50, per==H 14/50, h_triple 13/50; anomaly31 changed 23/31, per==H 5/31, h_triple 4/31 → **does not reproduce H**; EXPLORATORY_DEVIATION F05-DEV-03, **not confirmatory** |

**Stage R (V16-F05-02).** D1 1/1 exact: B_p065_c1 51.2476% (edits 534, hyp 1111, gen 590); D2 8/8 exact; E1 8/8 exact to E1 trial1. **Stage E (V16-F05-03..04).** 16 fresh-process single-variable/interaction conditions: E0 59.0211→E_OMP8 51.2476 D_exact; 5/16 conditions D_exact (E_OMP8, E_OMP8_FLASH, FULL_NO_FLASH, FULL_DET, E_OMP8_FLASH_DET); FLASH_ATTENTION_TRITON_AMD_ENABLE, HF_HOME, TRITON/INDUCTOR/MIOPEN caches, worker vars and torch deterministic show no effect; attn_implementation=sdpa in all; torch threads 12→8. Mechanism: CPU STFT log-mel float32 max abs 1.19e-7, 107,791/4,236,672 values differ, after bf16 cast 26/4,236,672 elements differ (max 4 int16 units); prompt/mask/decoded-waveform hashes identical; first token divergence at index 101 (margins 0.0/0.25; tokens 50285/95312); CPU-only feature test reproduces both hashes. **Stage V (V16-F05-05).** Independent holdout8: probe+OMP8 only → 8/8 D_exact, 288.2 s. **Stage B (V16-F05-06..09).** focus8: B1 8/8 D exact; inner 2/4/8 change 7/8; mean Δper −1.73/−5.32/−5.03 pp; max abs 32.69/33.17/33.17; B8 focus8 feasible, 232 s; **B8 does not reproduce H**: 0/8 h_metric, 0/8 h_triple; only B_p065_c1 has per+edits=H (42.8023%, 446) with hyp 986 vs 999; p065_orig8 also 0/8; OUTER1_INNER8==B1 8/8, OUTER4_INNER8==B4 8/8; first-divergence margins 0–0.5 (near-ties); batch generated_tokens is padded width, not comparable to H tokens. **Stage A (V16-F05-10..13).** A_I1_full 50/50 D_exact (4281.7 s, 200 calls); A_I8_full NOT_COMPLETED (timeout; 8451 s estimated vs ~48 min remaining; 13:52:22Z SIGTERM rc −15), no claim; A_I8_len_ordered_exploratory OOM (10,718,543,872 B request vs 5,061,021,696 free at 14:10:35Z; timeout exit 124 at 14:53:45Z), no claim; lead-approved length-ordered robust v2: 2754.0 s, 32 calls, D_exact 4/50, changed 33/50, per==H 14/50, h_triple 13/50, h_metric 6/50, toward H 15/50; anomaly31 changed 23/31, per==H 5/31, h_triple 4/31 → not H; **exploratory deviation, not confirmatory**. **Limits and conclusion (V16-F05-14..16).** Historical W7900D host and H evaluator state absent; H↔D cause **UNPROVEN**; "batch8 alone→H" falsified (0/8); OMP is a proven single-machine D↔E1-type cause but whether H used different OMP is unknown; **no remediation** — 31 PER differences remain; no full 384×4 re-score; OMP screen 1 candidate + holdout8 only; batch matrix only focus8 + p065_orig8; missing_conditions=[A_I8_full,A_I4_full,A_I2_full]; single seed 0, greedy, 4 repeats, one GPU.

## 13. F07 — expanded R/B HIP fused-activation-quantization performance ablation (V16-F07-01..16)

**Delivered:** `F/V16_F07_ABLATION_REPORT.md`; `V16_F07_VERDICT.json` (created 2026-12-27T21:10:35Z): **`R_B_PERFORMANCE_ABLATION=PASS`**. Prereg sha `8aeed0f8…`, slot plan `be147794…`. **76 pairs / 152 rows** (fixed_1024 20, fixed_2048 20, fixed_4096 12, natural 24; 8 trajectories; 48,888 timed steps), **152/152 dispatch**, 38 sessions, 0 failed attempts, 0 session errors, 0 exclusions. **PASS means the pre-registered design was executed; speedup sign/magnitude is a result, not a pass criterion.** **`INT8_PRODUCTION_PERFORMANCE=PASS_WITH_SCOPE`** is accepted in FINAL_ACCEPTANCE.

| group | n pairs | speedup | prompt-clustered 95% CI | reading |
|---|---:|---:|---|---|
| fixed_1024 | 20 | **1.1632×** | [1.1305, 1.1807] | excludes 1.0 → **clear speedup**; 14.03% reduction, 76.47 s saved, paired median 1.1793×, 19/20 pairs>1 |
| fixed_2048 | 20 | **1.1817×** | [1.1608, 1.2225] | excludes 1.0 → **clear speedup**; 15.38% / 173.86 s / 1.1643× / 20/20 |
| fixed_4096 | 12 | **1.2006×** | [1.1259, 1.3238] | excludes 1.0 → **clear speedup**; 16.71% / 213.59 s / 1.1538× / 11/12 |
| natural | 24 | **1.0784×** | [0.9403, 1.1999] | **includes 1.0 → no clear speedup demonstrated**; 7.27% / 358.14 s / 1.1268× / 19/24 |
| overall stratified | 76 | **1.1164×** | [1.0190, 1.1967] | excludes 1.0; 10.43% / 822.06 s / 1.1681× / 69/76; group-stratified summary, not a substitute for the four endpoints |

**Primary method:** prompt-clustered bootstrap 20,000 resamples, seed 160726 (cluster = prompt_index, carrying all pair/seed observations; overall stratified by group); pair-level bootstrap is sensitivity only. **Fixed-trajectory replay (length-controlled, separate from primary CI):** 8/8 valid, sequence/prefix/step hashes equal (49,024 sequence tokens; 48,888 timed steps after 16-step warmup per trajectory); ratio of sums **1.2115×**, trajectory-cluster bootstrap 95% CI **[1.2015,1.2268]**, time reduction 17.46%, saved 177.9 s; R P50/P95 20.37/26.68 ms vs B 16.74/23.04 ms; paired median 1.2172. **Instrumented sub-stage (separate pass, never timed latency; n=256):** quant step 11.804→1.773 ms = **6.6567×**; int8 GEMV 5.959→5.802 ms = **1.0271×** (same kernel path); 109 quant + 165 GEMV calls/step; top1 agreement 0.9769 is diagnostic only.

**Arms and identity (V16-F07-09..10).** R_legacy = author Python activation quantization; B = HIP fused `quantize_act_h128` (B0 production kernel); the only changed implementation is activation quantization. Same prompt/seed, ODE32, graph+flash attention+deepselect, NAR, VAE, warmup; 38 fresh sessions; AB/BA block order; warmup excluded; R_exact not timed; v1.5 F10 not pooled. **152/152 dispatch proof:** 76 B (fused=true, quant_ref=exact, symbol=quantize_act_h128) and 76 R_legacy (fused=false, quant_ref=legacy, symbol=None); extension 12c4e7fc6b19df56; 38/38 identity PASS; 165 modules. **Divergence (V16-F07-11):** tokens_equal 0/76; abc_equal 6/20, 8/20, 5/12, 0/24; equal actual-token subset n=40 → 1.1657×, median 1.1702×; equal actual-sequence n=0; natural Δtokens +264.8, Δaudio +5.672 s; fixed-budget groups are not token-matched. **Memory/temperature (V16-F07-12):** server peak overall R 21035/25892 MB (mean/max), B 20919/26436 MB; Windows counters 142/152 (10 null, not zero-filled); dedicated peak means 21.02 vs 20.93 GB, shared peak max 4.78 GB (never counted as dedicated); **temperature/frequency NOT AVAILABLE (null)**. **Descriptive RTF (V16-F07-16):** mean RTF R→B 1024 0.6805→0.5719, 2048 0.6963→0.5980, 4096 0.7222→0.6217, natural 1.0167→0.9022; stage ratios are length-confounded and are not controlled evidence.

**Deviations/incidents (V16-F07-13):** 0 design/scope deviations, 0 exclusions, no optional stopping. **INC-F07-01:** first 15 jobs exited before producing any rows from a `${...}` placeholder bug → fixed and resubmitted; **INC-F07-02:** prompt-clustered bootstrap fixed for unequal clusters (same seed/estimand); **INC-F07-03:** Windows sampler gap → 10 null rows (coverage 142/152); **INC-F07-04:** R_a_r2 instrumented pass (capture=True) had q/g calls=0 → R_a_r3 capture=False rerun, timed pass unchanged (e.g. T01 19.55 vs 19.59 ms); **INC-F07-05:** host disk, wall only. 31 F07 jobs = 15 failed + 15 r2 + 1 r3; no data lost.

**Gate disposition (accepted in FINAL_ACCEPTANCE):** F07 verdict is `R_B_PERFORMANCE_ABLATION=PASS`. **`INT8_PRODUCTION_PERFORMANCE=PASS_WITH_SCOPE` is accepted, not plain PASS**: fixed 1024/2048/4096, overall stratified and fixed-trajectory replay CIs exclude 1.0; but **natural CI [0.9403,1.1999] includes 1.0 (no clear speedup)**, single host, R_legacy-vs-B only. The final gate count is **17 PASS / 2 PASS_WITH_SCOPE / 1 PASS_WITH_DEVIATION / 1 FAIL_UNRESOLVED_REFERENCE_INCONSISTENCY / 1 NOT_CLEAN / 1 F06_V16_COMPLETE_NO_EVALUATOR_DEFECT = 23**; `BLOG_CLAIMS_AUDITED=PASS`, `GITHUB_PUBLISHED=PASS`, `REMOTE_VERIFIED=PASS`.


## 14. F09 / F12 final acceptance, claim audit and publication (FINAL)

**FINAL:** `FINAL_ACCEPTANCE.json` is the lead-written authoritative 23-gate acceptance (`snapshot_utc 2026-12-27T21:22:42Z`; `FINAL_FREEZE_DATE=2026-12-27T21:50:00Z`); `MISSION_STATUS.json` v3 and `SCOREBOARD.md` agree. No PENDING gate and no placeholder remains.

- **Final gate count (23 gates): 17 PASS / 2 PASS_WITH_SCOPE / 1 PASS_WITH_DEVIATION / 1 FAIL_UNRESOLVED_REFERENCE_INCONSISTENCY / 1 NOT_CLEAN / 1 F06_V16_COMPLETE_NO_EVALUATOR_DEFECT.** `BLOG_CLAIMS_AUDITED=PASS`; `GITHUB_PUBLISHED=PASS`; `REMOTE_VERIFIED=PASS` (`REMOTE_VERIFICATION.json`).
- **Final six judgements:** `ENGINEERING_BLOG_READY=YES_WITH_SCOPE`; `FOUR_METRIC_SCIENTIFIC_VALIDATION=PASS_WITH_SCOPE`; `INT8_NUMERICAL_QUALIFICATION=NO_GO`; `VAE_NUMERICAL_QUALIFICATION=NOT_CLEAN`; `AMD_EDITORIAL_REVIEW_READY=NO`; `FULL_FIVE_METRIC_WSB=NOT_COMPLETED`. **Overall:** engineering blog `GO_WITH_SCOPE`; full scientific qualification `NO_GO`.
- **PUBLIC_DATA_SHA:** `f3e53b90f7a5350ce46adf1db0200e234e84d93b` · **PR_URL:** https://github.com/AIwork4me/YuE2-ROCm-Research/pull/58 · **PR head:** see PR #58 · **MANIFEST_ENTRY_COUNT:** 1395 · **FINAL_FREEZE_DATE:** 2026-12-27T21:50:00Z.
- **FIXED_PATH_PREFIX:** `https://github.com/AIwork4me/YuE2-ROCm-Research/tree/f3e53b90f7a5350ce46adf1db0200e234e84d93b/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final`
- **MANIFEST_SHA256:** recorded in REMOTE_VERIFICATION.json.manifest_sha256 · **REMOTE_VERIFICATION_SHA:** REMOTE_VERIFICATION.json.expected_sha · **REMOTE_VERIFICATION:** REMOTE_VERIFICATION.json · **PUBLICATION:** PR #58 + final manifest/REMOTE_VERIFICATION.json.

## 15. Final gate state (23 gates; `FINAL_ACCEPTANCE.json`)

**Source:** `F/FINAL_ACCEPTANCE.json` (snapshot_utc 2026-12-27T21:22:42Z); consistent with `MISSION_STATUS.json` v3 and `SCOREBOARD.md`. The 23 gates and counts below are the final record (no IN_PROGRESS, no PENDING).

| gate | status | basis |
|---|---|---|
| BASELINE_INTEGRITY | PASS | F00 baseline; F10 hash checks |
| ENVIRONMENT_IDENTITY | PASS | ENVIRONMENT_LOCK/HARDWARE_SNAPSHOT; v1.5 8/8 inherited (no fresh v1.6 8/8) |
| B1_GPU_EXECUTED | PASS | V16-F01-01..02 |
| INT8_REFERENCE_VALIDATED | PASS | V16-F01-05 |
| INT8_FIRST_DIVERGENCE_IDENTIFIED | PASS | V16-F02-01..02 |
| INT8_ACTIVATION_NUMERICS | **FAIL_UNRESOLVED_REFERENCE_INCONSISTENCY** | V16-F01-06/07/10 |
| INT8_FORCED_REPLAY | **PASS_WITH_SCOPE** | V16-F01-04; R_exact-vs-B1 only; B0 still FAIL |
| INT8_PRODUCTION_PERFORMANCE | **PASS_WITH_SCOPE** | FINAL_ACCEPTANCE; F07 §13; fixed 1024/2048/4096 + overall + replay clear; **natural CI includes 1.0**; single host; R_legacy-vs-B only |
| VAE_COMPLETE_PAIRING | **PASS** | V16-F04-01; F04 §0 |
| VAE_NUMERICS | **PASS** | V16-F04-02; F04 §0 |
| VAE_REPEATABILITY | **PASS_WITH_DEVIATION** | V16-F04-04; V0 two-process 17/51 |
| VAE_WINNER_STABILITY | **NOT_CLEAN** | V16-F04-07; native 1/24 flip + fallback 6/24 |
| ASR_BATCH_CAUSAL_EXPERIMENT | **PASS** | V16-F05-01..16; GATE_VERDICTS_F05 |
| ASR_ENVIRONMENT_ISOLATION | **PASS** | V16-F05-01..16; GATE_VERDICTS_F05 |
| NATIVE_PER_ANOMALY_AUDIT | **F06_V16_COMPLETE_NO_EVALUATOR_DEFECT** | V16-F06-01; evaluator defect=false; rerun=false |
| R_B_PERFORMANCE_ABLATION | **PASS** | V16-F07-01..16; `V16_F07_VERDICT.json` (76 pairs/152 rows; 152/152 dispatch; 8/8 replay) |
| HIP_GRAPH_REGRESSION | PASS | V16-F08-01..03 |
| FOUR_METRIC_COVERAGE | PASS | V16-WSB-01/02; F10 |
| WINNER_SELECTION_CORRECTNESS | PASS | V16-F10-01/02 |
| RTF_COHORT_CORRECTNESS | PASS | V16-F10-03/04 |
| BLOG_CLAIMS_AUDITED | **PASS** | final claim ledger audit accepted; FINAL_ACCEPTANCE |
| GITHUB_PUBLISHED | **PASS** | PR #58; content anchor `f3e53b90f7a5350ce46adf1db0200e234e84d93b`; manifest entries 1395 |
| REMOTE_VERIFIED | **PASS** | `REMOTE_VERIFICATION.json`; expected_sha `REMOTE_VERIFICATION.json.expected_sha` |

**Final gate count (23 gates): 17 PASS / 2 PASS_WITH_SCOPE / 1 PASS_WITH_DEVIATION / 1 FAIL_UNRESOLVED_REFERENCE_INCONSISTENCY / 1 NOT_CLEAN / 1 F06_V16_COMPLETE_NO_EVALUATOR_DEFECT.** `BLOG_CLAIMS_AUDITED=PASS`; `GITHUB_PUBLISHED=PASS`; `REMOTE_VERIFIED=PASS`.

**Final six judgements (FINAL_ACCEPTANCE):** `ENGINEERING_BLOG_READY=YES_WITH_SCOPE`; `FOUR_METRIC_SCIENTIFIC_VALIDATION=PASS_WITH_SCOPE`; `INT8_NUMERICAL_QUALIFICATION=NO_GO`; `VAE_NUMERICAL_QUALIFICATION=NOT_CLEAN`; `AMD_EDITORIAL_REVIEW_READY=NO`; `FULL_FIVE_METRIC_WSB=NOT_COMPLETED`. **Overall:** engineering blog `GO_WITH_SCOPE`; full scientific qualification `NO_GO`.

## 16. 20-question final answers (English)

**Q01 — One-paragraph verdict?** B0 production kept; B1 executed and bit-identical to R_exact but the independent oracle exposes R_exact double rounding; B2 is oracle-exact but fails R_exact/forced replay and is not adopted; no candidate passes both references; no blanket INT8 numerical PASS; `INT8_NUMERICAL_QUALIFICATION=NO_GO` (final); four-metric scope; Q3O CANCELLED_BY_USER; **F04 VAE delivered but `VAE_NUMERICAL_QUALIFICATION=NOT_CLEAN`**; **F05 ASR delivered: both gates PASS (OMP single-machine mechanism; B8 not H; H↔D UNPROVEN; no remediation)**; **F06 delivered: `F06_V16_COMPLETE_NO_EVALUATOR_DEFECT`**; **F07 delivered: `R_B_PERFORMANCE_ABLATION=PASS`; fixed 1024/2048/4096 clear, natural CI includes 1.0, `INT8_PRODUCTION_PERFORMANCE=PASS_WITH_SCOPE` accepted in FINAL_ACCEPTANCE**. `[V16-F01-06/10, V16-F03-04, V16-F04-12, V16-F05-01, V16-F06-01, V16-F07-01..16, V16-SCOPE-01]`
**Q02 — What is new or overturned versus v1.5?** B1 executed; R_oracle and double-rounding; residual localization; B2; step-27 cause changed; tie correction; F10 repairs; graph warmup accounting; **F04 VAE complete pairing delivered but VAE_NUMERICAL_QUALIFICATION=NOT_CLEAN**; **F05 ASR: OMP single-machine mechanism, inner batch causal, B8 not H, A_I8_full not completed, H↔D UNPROVEN, no remediation**; **F06 anomaly audit delivered: 8 loops + 4 empty are decoder outcomes, not an evaluator defect; no rerun**; **F07 delivered: `R_B_PERFORMANCE_ABLATION=PASS`; fixed 1024/2048/4096 clear, natural includes 1.0 → no clear speedup, overall 1.1164×, replay 1.2115×**. `[V16-F01..F04, V16-F05, V16-F06, V16-F07, V16-F08, V16-F10]`
**Q03 — Any new 384 generation or production change?** No. Six core ledgers SHA-equal to E; B0 kept; `selected_v16_final` derived equals v15-native. `[V16-SCOPE-03, V16-F03-04]`
**Q04 — Why is production still B0 and why not B1/B2?** B1 matches R_exact but fails R_oracle; B2 matches R_oracle but fails R_exact and replay; no candidate passes both; adopting would require a new full 384 generation. `[V16-F01-06, V16-F03-01..04]`
**Q05 — Did B1 really execute and how is dispatch proven?** Yes: build hashes; B0 extension absent; device counters 24,000,096 blocks / 1,028,306 quant launches / 317,586,176 GEMV blocks / 1,556,610 GEMV launches; 16 static dot4; not WMMA. `[V16-F01-01..03]`
**Q06 — B1 vs R_exact and R_oracle, forced replay?** B1==R_exact: 0/6,164,480; replay top1 1.0, relL2 0; 3 independent trajectories 29,245 steps equal. B1 vs oracle 25/143 code diffs; scale 5.35e-3/7.52e-3; dequant 7.69e-4/2.22e-3. PASS_WITH_SCOPE is R_exact-vs-B1 only; B0 still FAIL. `[V16-F01-04/06/07, V16-F02-03/05]`
**Q07 — What is R_oracle and what did it find?** Independent exact integer Sylvester–Hadamard, true single RNE, correctly-rounded fp32 scale; found torch f64→f32→bf16 double rounding in R_exact: 64 rotated values → 25 codes / 10 blocks (main); 310 rotated → 143 codes / 3 scale blocks (extended). `[V16-F01-05..07]`
**Q08 — Size and impact of the double rounding?** 2310: 25/6,164,480 codes, agreement 0.9999959445, scale 5.3476e-3, dequant 7.6851e-4 (2 FAILs); extended: 143, scale 7.51879e-3, dequant 2.21836e-3. Examples: block 31765 (−0.0007189653→0.0007228100 scale, 16 codes), step 27. `[V16-F01-06/07, V16-F02-01]`
**Q09 — What is the 1/24,657,920 residual?** B_p031_c0, step 3, 13.down, K=6144, block 8, ch 126; 70 vs 71; exact is 7.69e-9 below the midpoint; B0 fp32 butterfly lands exactly on the midpoint; B1 eliminates it; 199/2048 immediate outputs differ; logits unmeasured. `[V16-F01-08]`
**Q10 — Was the step-27 divergence the fp32 butterfly?** No: R_exact double rounding at layer-26 down_proj block 24 ch 11; oracle agrees with B0. 53/128 codes change, scale 0.6897%. Causal substitution restores rows 0..33; step 34 is a second trigger. `[V16-F02-01..02]`
**Q11 — B2 result and decision?** Oracle-exact (0/6,164,480, 126/126) but fails R_exact (25 codes, scale 0.005319, dequant 7.685e-4) and replay (top1 0.973079, relL2 0.061319, 254 mismatches); performance no regression; NOT ADOPTED. `[V16-F03-01..04]`
**Q12 — What is the tie correction?** Strict canonical np.argmax: 0.9774244833 (213/9,435), first 728; legacy 0.961738 (361/9,435) / 210 is a top_rows artefact; 105 tie mismatches; tie-aware 0.9885533 still <0.99. `[V16-F02-03]`
**Q13 — Repeatability and independent trajectories?** Three new processes: R/B0/B1 logits SHA equal to primary, max abs 0. Three trajectories (3,564 + 12,583 + 13,098 = 29,245 steps): R-vs-B1 bit-identical; B0 independent arms not run. `[V16-F02-04/05]`
**Q14 — What did F10 repair; what are 189 / 110 / 55?** 189 wrong fallback PER cells (96 c0 + 93 c1; 3 genuine ties; 189/192 rows); 55 flip prompts unchanged; 110 selected-slot identifiers in symmetric difference (55 out + 55 in; intersection 137, union 247); all 384 fallback + 384 native PER recomputed; p105 exact. `[V16-F10-01/02]`
**Q15 — RTF cohorts and is the cohort change a speed gain?** all-384 0.93815195, P50 0.910882, P95 1.106166, RTF<1 308/384; v14 selected 0.93122142 (160/192); v15-native 0.92740219 (P50 0.904756, P95 1.061447, 164/192); v16-final=v15-native. No: it is cohort composition. `[V16-F10-03/04]`
**Q16 — Graph numbers and boundary?** Excl warmup: 18 requests, 42,547 AR (9,687+50+32,810), 1,152 NAR. Incl warmup: 19 / 43,701 / 1,216. topk 51/51; AR captures 8, NAR 9; 0 eager fallback; hook-level only; inherited v1.5 worker. `[V16-F08-01..03]`
**Q17 — Current four-metric numbers and Q3O?** all-384 17.755349% / 6.709830 / 0.501164 / 0.405755; selected-192 8.410751% / 6.720979 / 0.503760 / 0.409897. Q3O 0/384 CANCELLED_BY_USER; four metrics only; historical WSB_1920/SELECTED_960 FAILs remain. `[V16-WSB-01..03, V16-SCOPE-01]`
**Q18 — F04 VAE completion result?** Delivered: 24 prompts / 48 real latents (+3 boundary) / 96 arms; original 7 complete in all four arms; `VAE_COMPLETE_PAIRING=PASS`; `VAE_NUMERICS=PASS` (51/51; worst max_abs 1.908e-4, NRMSE 3.502e-6, SNR 109.11 dB); `VAE_REPEATABILITY=PASS_WITH_DEVIATION` (V1 51/51 two-process ×5; V0 two-process 17/51, 34/51 single-process); `VAE_WINNER_STABILITY=NOT_CLEAN` (native 1/24 flip = prompt 12 from new V0-c1 4/4 truncation B_p012_c1; fallback 6/24 flips); `VAE_NUMERICAL_QUALIFICATION=NOT_CLEAN` (numeric PASS but PCM24 0/51 and new anomaly/winner flip; pcm24_rule no-winner-flip clause not met); timing 14.60× (V0 1644.7 → V1 112.6 s); p105 635.499% is a fallback 4/4-truncation outlier. `[V16-F04-01..12]`
**Q19 — F05 ASR batch/environment isolation result?** **Both gates PASS**: `ASR_BATCH_CAUSAL_EXPERIMENT=PASS`; `ASR_ENVIRONMENT_ISOLATION=PASS`. `OMP_NUM_THREADS` is a sufficient+necessary single-machine variable (16 conditions; 5/16 D_exact; E0 59.0211%→E_OMP8 51.2476%; independent holdout8 8/8 D_exact). Inner 2/4/8 change 7/8 focus8 slots (near-ties), but **B8 does not reproduce H** (h_metric 0/8; h_triple 0/8); **A_I1_full 50/50 D_exact**; **A_I8_full NOT_COMPLETED (timeout, no claim)**; OOM v1 no claim; length-ordered robust v2 exploratory only (D_exact 4/50; anomaly31 h_triple 4/31; not H). Historical W7900D H↔D cause **UNPROVEN**; **no remediation**; the 31 PER differences remain. `[V16-F05-01..16]`
**Q20 — F06 anomaly audit, F07 ablation, final gates and publication record?** **F06 delivered (§11): `F06_V16_COMPLETE_NO_EVALUATOR_DEFECT`; `evaluator_engineering_defect_found=false`; `formal_results_rerun_required=false`; 12 anomalies retained, no rerun.** **F05 delivered (§12): both gates PASS; OMP mechanism + batch causality; B8 not H; H↔D UNPROVEN; no remediation.** **F07 delivered (§13): `R_B_PERFORMANCE_ABLATION=PASS`; fixed_1024 1.1632× [1.1305,1.1807], 2048 1.1817× [1.1608,1.2225], 4096 1.2006× [1.1259,1.3238] clear; natural 1.0784× [0.9403,1.1999] includes 1.0 → no clear speedup; overall 1.1164× [1.0190,1.1967]; replay 1.2115× [1.2015,1.2268].** **Final gates (§15, FINAL_ACCEPTANCE.json): 17 PASS / 2 PASS_WITH_SCOPE / 1 PASS_WITH_DEVIATION / 1 FAIL_UNRESOLVED_REFERENCE_INCONSISTENCY / 1 NOT_CLEAN / 1 F06_V16_COMPLETE_NO_EVALUATOR_DEFECT;** `ENGINEERING_BLOG_READY=YES_WITH_SCOPE`; `FOUR_METRIC_SCIENTIFIC_VALIDATION=PASS_WITH_SCOPE`; `INT8_NUMERICAL_QUALIFICATION=NO_GO`; `VAE_NUMERICAL_QUALIFICATION=NOT_CLEAN`; `AMD_EDITORIAL_REVIEW_READY=NO`; `FULL_FIVE_METRIC_WSB=NOT_COMPLETED`. **Overall:** engineering blog `GO_WITH_SCOPE`; full scientific qualification `NO_GO`. `BLOG_CLAIMS_AUDITED=PASS`; `GITHUB_PUBLISHED=PASS`; `REMOTE_VERIFIED=PASS`.

## 17. Final freeze record and residual caveats (historical audit: `analysis/f11_v16/drafts/v16_pending_inputs.md`)

- **Final record is written:** `FINAL_ACCEPTANCE.json` (snapshot 2026-12-27T21:22:42Z) is the authoritative 23-gate acceptance; `MISSION_STATUS.json` v3 (`provisional:false`) and `SCOREBOARD.md` agree; `FINAL_FREEZE_DATE=2026-12-27T21:50:00Z`. Statements above about the 05:41:36Z snapshot or F09/F12 being pending are superseded and no longer apply.
- **Final gate count 17 PASS / 2 PASS_WITH_SCOPE / 1 PASS_WITH_DEVIATION / 1 FAIL_UNRESOLVED_REFERENCE_INCONSISTENCY / 1 NOT_CLEAN / 1 F06_V16_COMPLETE_NO_EVALUATOR_DEFECT;** `BLOG_CLAIMS_AUDITED=PASS`, `GITHUB_PUBLISHED=PASS`, `REMOTE_VERIFIED=PASS`; `INT8_PRODUCTION_PERFORMANCE=PASS_WITH_SCOPE` accepted (a FINAL_ACCEPTANCE gate, not a field of `V16_F07_VERDICT.json`). No IN_PROGRESS/PENDING.
- **Final six judgements:** `ENGINEERING_BLOG_READY=YES_WITH_SCOPE`; `FOUR_METRIC_SCIENTIFIC_VALIDATION=PASS_WITH_SCOPE`; `INT8_NUMERICAL_QUALIFICATION=NO_GO`; `VAE_NUMERICAL_QUALIFICATION=NOT_CLEAN`; `AMD_EDITORIAL_REVIEW_READY=NO`; `FULL_FIVE_METRIC_WSB=NOT_COMPLETED`. **Overall:** engineering blog `GO_WITH_SCOPE`; full scientific qualification `NO_GO`.
- **Anchors / publication:** PUBLIC_DATA_SHA `f3e53b90f7a5350ce46adf1db0200e234e84d93b`; PR #58; manifest entries 1395; FINAL_FREEZE_DATE `2026-12-27T21:50:00Z`; MANIFEST_SHA256 is recorded in REMOTE_VERIFICATION.json.manifest_sha256; REMOTE_VERIFICATION_SHA is REMOTE_VERIFICATION.json.expected_sha; PUBLICATION is PR #58 + final manifest/REMOTE_VERIFICATION.json.
- v1.5 and v1.6 gate vocabularies differ; never mix them in one table. `INT8_FORCED_REPLAY=PASS_WITH_SCOPE` is R_exact-vs-B1 only; `INT8_ACTIVATION_NUMERICS` is `FAIL_UNRESOLVED_REFERENCE_INCONSISTENCY`, not a simple PASS/FAIL.
- `ENVIRONMENT_IDENTITY=PASS` remains based on the inherited v1.5 8/8 identity; `ENVIRONMENT_LOCK.json` says no fresh v1.6 8/8 check.
- `FIGURES_MANIFEST.json` is 12/12 (15:58Z); `BLOG_CLAIMS_AUDITED=PASS` accepted the final claim ledger (106 claims, 13 families, 45 blocklist). The F06 cap8192/contextfill no-fix note is confirmed (V16-F06-07).
- `selected_v16_final` is derived and equals v15-native; any production change requires re-derivation. F08 inherited hook evidence is conditional on no production change (B0 kept).
- v1.5 statements superseded: B1 never acquired GPU lock; 0.961738/210; residual unmeasured; old fallback PER cells; old RTF selected column; old 11-input 14.83× VAE timing. Keep them only as history.
- F04 has unresolved deviations (V0 two-process 17/51; V1 start2 cold-vs-steady 50/51; fallback PER non-deterministic) and a new native truncation anomaly (B_p012_c1); never write "VAE all PASS/stable".
- **F06 is a dedicated verdict, not a generic PASS:** `F06_V16_COMPLETE_NO_EVALUATOR_DEFECT`; `evaluator_engineering_defect_found=false`; `formal_results_rerun_required=false`. The 12 anomalies are retained; the frozen native PER record is unchanged; no rerun. Sensitivity arms are exploratory new evaluator designs, not formal results; never write "evaluator defect / fixed / anomalies excluded / F06 PASS".
- **F05 gate PASS is not remediation, not a completed A_I8_full, and not a cross-platform cause proof:** A_I8_full NOT_COMPLETED (timeout, F05-DEV-01); A8 OOM no claim (F05-DEV-02); only length-ordered robust v2 exploratory is complete (F05-DEV-03; D_exact 4/50; anomaly31 h_triple 4/31 → not H); historical W7900D H↔D cause UNPROVEN; the 31 PER differences remain. Never write "fixed / batch8 reproduces H / OMP explains H".
- **F05 validation scope is narrow:** OMP screen is 1 candidate (B_p065_c1) + 8-slot holdout; batch matrix only focus8 + p065_orig8; missing_conditions=[A_I8_full,A_I4_full,A_I2_full]; no 50-slot batch2/4; single seed 0 greedy, one GPU; batch-mode generated_tokens padded (use valid_token_count).
- **F07 PASS is not a blanket speedup:** fixed_1024/2048/4096, overall and replay CIs exclude 1.0, but **natural 1.0784× CI [0.9403,1.1999] includes 1.0 → no clear speedup**; fixed-budget groups may diverge in tokens/length; equal-sequence subset n=0; quant sub-stage 6.6567× is not end-to-end; single host; R_exact not timed; no BF16 arm; v1.5 F10 is not pooled. `INT8_PRODUCTION_PERFORMANCE=PASS_WITH_SCOPE` is accepted in FINAL_ACCEPTANCE with this scope (V16-F07-14).
- **F07 incidents are recorded:** 0 design/scope deviations, 0 exclusions; INC-F07-01 launch placeholder, INC-F07-02 bootstrap unequal clusters, INC-F07-03 sampler gap, INC-F07-04 R_a_r2 zeros→r3 capture=False, INC-F07-05 host disk; 31 jobs = 15 failed + 15 r2 + 1 r3. Do not hide the incidents or claim data loss.

## 18. Evidence index (relative to F) and reproduction pointers

| document / path | content |
|---|---|
| `V16_F01_B1_RESULTS.md` | B1 build/execution, matrices, replay, counters |
| `V16_F01_REFERENCE_REPORT.md` | R_oracle design, main capture, synthetic matrix, residual geometry |
| `V16_F01_REFERENCE_EXTENDED.md` | 24.66M extended capture, localization, propagation |
| `V16_F02_DIVERGENCE_REPORT.md` | step 27, causal substitution, tie correction, repeatability, trajectories |
| `V16_F03_B2_REPORT.md` | B2 and NOT ADOPTED decision |
| `V16_F04_VAE_REPORT.md` | F04 complete pairing, numerics, repeatability, timing, winner stability, p105 RCA |
| `V16_F05_ASR_REPORT.md` | F05 ASR batch 1/2/4/8, OMP environment isolation, holdout8, A_I1/A_I8/exploratory |
| `V16_F07_ABLATION_REPORT.md` | F07 R/B ablation, four-group speedup CIs, replay, incidents, verdict |
| `V16_F06_NATIVE_REPORT.md` | F06 anomaly enumeration, input integrity, E0, sensitivity, root cause, verdict |
| `V16_F08_GRAPH_REPORT.md` | warmup-excluded graph recompute |
| `V16_F10_REPORT.md` | F10 repair, cohorts, validator, C1–C8 |
| `analysis/f01_v16/`, `analysis/f01_ref_v16/`, `analysis/f02_v16/`, `analysis/f03_v16/`, `analysis/f04_vae_v16/`, `analysis/f05_v16/`, `analysis/f06_v16/`, `analysis/f07_v16/`, `analysis/f08_v16/`, `analysis/f10_v16/`, `analysis/f11_v16/figures/`, `analysis/f11_v16/chart_data/` | raw/summary data, scripts, figures |
| `BLOG_CLAIMS.md` | V16-* claim ledger |
| `analysis/f11_v16/drafts/v16_pending_inputs.md` | closed pending register and inconsistency audit |
| `FINAL_ACCEPTANCE.json` | final 23-gate acceptance, counts, six judgements |
| `REMOTE_VERIFICATION.json` | final remote verification record |
| `REPRODUCE.md` (v1.5, baseline style) and `REPRODUCE.md` | reproduction routes: v1.6-specific sections are in the final guide |

*This is the FINAL / FROZEN F11 technical report (F04+F05+F06+F07 integrated; F09/F12 complete); not an AMD- or author-endorsed document; `FINAL_ACCEPTANCE.json` is the authoritative final acceptance.*
