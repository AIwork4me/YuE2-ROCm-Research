# TECHNICAL REPORT (EN) — YuE2 INT8 H128 v1.6 integrated technical report (F11 DRAFT; pre-F04–F07)

**Status: DRAFT — assembled before F04 (VAE), F05 (ASR), F06 (native anomaly) and F07 (R/B ablation) reports were delivered. Not a snapshot, not final acceptance, not a publication, not an AMD- or author-endorsed document.** F04–F07 fields are explicit `[[PENDING-F0x: ...]]` placeholders and carry no number.

- **Campaign:** `YUE2-INT8-1.6-RX7900XTX-BLOG-FINAL`
- **Branch / base:** `validation/yue2-int8-v16-blog-final` / `452b5c3ce5d098576ff98f460c84f54272be03f5` (PR #57 head)
- **Evidence root (F):** `/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final`
- **Read-only history:** E = `execution-v1.5/rx7900xtx-final-qualification`; D = `execution-v1.4/rx7900xtx-wsl2-int8-only`
- **Draft cutoff:** 2026-12-27 ~06:30Z (14:30 CST). **Provisional gate source:** `F/MISSION_STATUS.json`, `as_of_utc 2026-12-27T05:41:36Z`, `provisional:true`. `F/FINAL_ACCEPTANCE.json` is the v1.5 baseline (`yue2-v15-final-acceptance/1`), not a v1.6 acceptance.
- **Claim ledger:** `v16_blog_claims_draft.md` (V16-* IDs). **Pending list / inconsistencies:** `v16_pending_inputs.md`.

> **Reading rule:** this report only uses completed, reported v1.6 evidence (F01/F02/F03/F08/F10) and the inherited v1.5 native-PER baseline. F04–F07 are not delivered; all their fields are placeholders. Never fill a placeholder from an in-flight log, partial file, inherited v1.5 value, or estimate.

## 1. Executive summary

- **Production is unchanged: B0 is kept; there is no new 384-song generation.** Six core F baseline ledgers are byte-identical to their v1.5 E copies (V16-SCOPE-03); `selected_v16_final` equals the derived `selected_v15_native` set (V16-F10-03). Provisional judgement `INT8_NUMERICAL_QUALIFICATION = NO_GO`.
- **B1 was actually compiled, loaded, dispatched and fully replayed on the RX 7900 XTX.** Device-side counters match program-derived expectations exactly over 9,434 graph steps: quant blocks 24,000,096 = 2,544×9,434; quant launches 1,028,306 = 109×9,434; GEMV blocks 317,586,176; GEMV launches 1,556,610 = 165×9,434 (V16-F01-02). B1 equals R_exact bit-for-bit on 6,164,480 captured codes and on the 9,435-step replay (top1 1.0, relL2 0.0) (V16-F01-04).
- **The independent R_oracle exposes a double-rounding defect in R_exact.** Torch float64→bfloat16 goes float64→float32→bfloat16. On the 2,310-call capture 64 rotated bf16 values differ → 25 code mismatches in 10 calls/blocks; scale max rel 5.3476e-3 and dequant rel L2 7.6851e-4 both FAIL (V16-F01-06). On the 24,657,920-code extended capture: 143 code mismatches, scale 7.51879e-3, dequant 2.21836e-3 (V16-F01-07). Thresholds unchanged; **no blanket INT8 numerical PASS**.
- **The 1/24,657,920 residual is localized and eliminated by B1:** B_p031_c0, step 3, layer 13 `13.down`, K=6144, block 8, channel 126: R_exact code 70 → B0 code 71; R_oracle/B1 code 70; R_exact vs B1 = 0/24,657,920 (V16-F01-08).
- **B2 is exact against R_oracle but fails R_exact and is NOT ADOPTED.** 0/6,164,480 and 126/126 matrix vs oracle; vs R_exact 25 code mismatches / scale 0.005319 / dequant 7.685e-4; forced replay vs R_exact top1 0.973079, relL2 max 0.061319 (V16-F03-01..04).
- **F02:** first nonzero logit diff at step 27 comes from the layer-26 `down_proj` block 24 channel 11 R_exact double-rounding — **not** the fp32 butterfly (the oracle agrees with B0). Causal substitution restores rows 0..33. Tie-corrected strict canonical top1 **0.977424** (213/9,435), first strict mismatch **728**; the legacy 0.961738 / step 210 value is an argpartition tie-ordering artefact. R/B0/B1 repeats are bit-identical; three predeclared independent trajectories (29,245 steps) are bit-identical R_vs_B1 (V16-F02-01..06).
- **F10:** 189 wrong fallback PER cells repaired (96 c0 + 93 c1; 3 genuine PER ties explain why not 192); 55 flips unchanged; **110 selected-slot identifiers** = 55 out + 55 in (symmetric difference; intersection 137, union 247); RTF rebuilt from raw: all-384 weighted **0.938151952953704**; selected_v15_native weighted **0.927402193887** (P50 0.904756, P95 1.061447, RTF<1 164/192); second independent CPU validator PASS, **100 checks / 0 errors**, **27/27** tests (V16-F10-01..07).
- **F08:** warmup-excluded headline: **18 requests, 42,547 AR replays (9,687 abc + 50 transition + 32,810 semantic), 1,152 NAR replays**. The warmup-inclusive 19 / 43,701 / 1,216 must be labelled as such (V16-F08-01). Hook-level evidence only, not a hardware counter.
- **Quality remains the inherited v1.5 native-PER four-metric dataset** (no v1.6 full regeneration): all-384 micro PER **17.755349%**, SB 6.709830, MuLan 0.501164, AMC 0.405755; selected-192 micro PER **8.410751%**, 6.720979, 0.503760, 0.409897 (V16-WSB-01/02). **Q3O = 0/384 CANCELLED_BY_USER; four metrics only, never a five-metric WildSongBench.**
- **Provisional gate snapshot (23 gates):** 9 PASS / 1 PASS_WITH_SCOPE / 1 FAIL_UNRESOLVED_REFERENCE_INCONSISTENCY / 6 IN_PROGRESS / 6 PENDING. No v1.6 FINAL_ACCEPTANCE exists.
- **F04–F07 are not delivered** — see §10 for explicit placeholders; no result is claimed.

## 2. Scope, invariants and reference semantics

- **Formal scope — four metrics only:** PER, SongBench, MuQ-MuLan, AllMusicCaps. Candidate denominator 384×4 = **1536**; selected 192×4 = **768**. **Not a five-metric WildSongBench**; no 1920/960 numbers; no Q3O mean (V16-SCOPE-01).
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
- **Boundary:** `ENVIRONMENT_IDENTITY` is provisionally PASS; `ENVIRONMENT_LOCK.json` says it is an identity record, not a fresh v1.6 8/8 recheck; v1.5 8/8 re-verification is inherited. Do not claim a new v1.6 8/8 run (V16-ENV-02).
- **Baseline:** the six core F v1.5 ledgers are byte-identical to E: `candidate_scores_B.csv` 58b7a00c…, `generation_runs_B.jsonl` 5d2bfb54…, `selected_192_B.csv` 4a45a029…, `asr_repeats_native_B.jsonl` 51c00f91…, `metric_results_B.jsonl` f466504b…, `WSB_STATISTICS.json` 55cfa468…; no v1.6 384-song generation is recorded (V16-SCOPE-03). F00 baseline: 470 tracked files baseline-verified; `BASELINE_INTEGRITY` provisional PASS.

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

**No candidate passes both R_exact and R_oracle**; thresholds unchanged. Provisional `INT8_ACTIVATION_NUMERICS = FAIL_UNRESOLVED_REFERENCE_INCONSISTENCY`. B0 is kept (V16-F01-10).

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
2. **C2 14.83×:** fixed-latent GPU-synchronized steady-state V0→V1 of the same Legacy VAE (V0 original MIOpen find; V1 MIOPEN_FIND_MODE=FAST): 473.47→31.92 s over 11 inputs; starts 14.78×/14.89×. Not an independent decoder, not whole-song, no quality claim.
3. **C3 graph "19" includes 1 warmup:** warmup-excluded 18 requests, 42,547 AR (9,687+50+32,810), 1,152 NAR, topk 46, AR captures 7; inclusive 19 / 43,701 / 1,216 / topk 51 / captures 8. Label accordingly.
4. **C4 native PER != fallback PER:** native all-384 17.755349% vs fallback 37.616932%; selected 8.410751% vs 17.406889%; PER exact 7/384, native better 360, worse 17, equal 7. Never pool or substitute.
5. **C5 winner list change is not a speed gain:** 55 flips are evaluator-driven; RTF cohort change 0.93122142→0.92740219 is composition.
6. **C6 versioned CANCELLED / FAIL statuses, do not launder:** v1.5 baseline 11 PASS / 5 FAIL / 1 PASS_WITH_SCOPE / 1 CANCELLED_BY_USER; v1.6 provisional counts as in §11; Q3O CANCELLED_BY_USER.
7. **C7 formal vs diagnostic:** formal four metrics only; denominators; diagnostics (anomaly audit, sensitivity, ablation, fixed-latent timing) separate; formal PER is native only.
8. **C8 tie correction:** strict np.argmax 0.9774244833 (213/9,435), first 728; legacy 0.961738 (361/9,435)/210 is a top_rows artefact.

## 9. Inherited v1.5 native-PER four-metric baseline (retained; re-verified in v1.6)

| scope | n | micro PER | SongBench | MuQ-MuLan | AllMusicCaps | Q3O |
|---|---:|---:|---:|---:|---:|---|
| all-384 | 384 | **17.755349%** (55,081/310,222) | 6.709830 | 0.501164 | 0.405755 | 0/384 CANCELLED_BY_USER |
| selected-192 (native-PER four-metric selection) | 192 | **8.410751%** (13,046/155,111) | 6.720979 | 0.503760 | 0.409897 | 0/384 CANCELLED_BY_USER |

CIs (20,000 prompt-level language-stratified bootstrap, seed 74074, 95% percentile): all-384 PER [11.550348, 26.787221], SB [6.663082, 6.753326], MuLan [0.487813, 0.514299], AMC [0.385694, 0.426166]; selected-192 PER [6.906316, 10.120847], SB [6.669672, 6.769483], MuLan [0.490327, 0.517345], AMC [0.388748, 0.431144]. (V16-WSB-03)

**Mandatory diagnostics (native):** 8 candidates 4/4-truncated (32 repeats); 4 candidates empty (16 repeats); 3 candidates PER>100% (max B_p135_c0 1339.6%); 2 selected candidates 4/4-truncated (B_p103_c0, B_p139_c1). Generation: 376/384 ABC and 378/384 semantic natural EOS; 10 candidates hit at least one cap; 2 selected (B_p113_c1, B_p164_c1). All retained unfiltered. **All-384 micro PER is not a quality estimate; selected-192 is descriptive, single campaign.** (V16-WSB-04)

**Selection rule (unchanged):** candidate = min over 4 repeats of (PER, edits, |hyp−ref|, repeat_index); prompt winner = min over c0/c1 of (PER, edits, |hyp−ref|, candidate_index); winner carries all four metrics. (V16-WSB-05)

## 10. PENDING INPUTS APPENDIX — F04, F05, F06, F07 (placeholders only; NO numbers)

> **This section has no results and no PASS/FAIL direction.** Every `[[PENDING-F0x: ...]]` must be filled from its delivered report and raw artifacts, with a V16 claim added. Full field list: `v16_pending_inputs.md` §2–§5.

### 10.1 F04 — VAE complete pairing / numerics / repeatability / winner stability — PENDING

- Gates `VAE_COMPLETE_PAIRING`, `VAE_NUMERICS`, `VAE_REPEATABILITY`, `VAE_WINNER_STABILITY` are IN_PROGRESS in MISSION_STATUS; `V16_F04_VAE_REPORT.md` not delivered.
- [ ] `[[PENDING-F04: COMPLETE_PAIRING_COUNTS]]` — original 7 prompts plus extension >=24 prompts / 48 latents, all four arms.
- [ ] `[[PENDING-F04: NUMERIC_THRESHOLDS]]`; `[[PENDING-F04: BOUNDARY_REPEATABILITY]]`; `[[PENDING-F04: PCM24_IDENTITY]]`; `[[PENDING-F04: PAIRED_QUALITY]]`; `[[PENDING-F04: P105_RCA]]`; `[[PENDING-F04: GATES]]`.

### 10.2 F05 — ASR batch 1/2/4/8 causal experiment and environment isolation — PENDING

- Gates `ASR_BATCH_CAUSAL_EXPERIMENT`, `ASR_ENVIRONMENT_ISOLATION` = PENDING; `V16_F05_ASR_REPORT.md` not delivered.
- [ ] `[[PENDING-F05: BATCH_1_2_4_8]]`; `[[PENDING-F05: ENV_ISOLATION]]`; `[[PENDING-F05: GATES]]`. Keep single-machine shown mechanism apart from unproven historical cross-platform cause.

### 10.3 F06 — Native vLLM truncation/empty anomaly audit — PENDING

- Gate `NATIVE_PER_ANOMALY_AUDIT` = IN_PROGRESS; `V16_F06_NATIVE_REPORT.md` not delivered.
- [ ] `[[PENDING-F06: ANOMALY_ENUMERATION]]`; `[[PENDING-F06: FROZEN_REPRO]]`; `[[PENDING-F06: SENSITIVITY]]`; `[[PENDING-F06: FORMAL_IMPACT]]`; `[[PENDING-F06: GATES]]`.

### 10.4 F07 — Expanded R/B HIP fused-quantization ablation — PENDING

- Gate `R_B_PERFORMANCE_ABLATION` = PENDING; `V16_F07_ABLATION_REPORT.md` not delivered.
- [ ] `[[PENDING-F07: SAMPLES]]` (1024 >=20 pairs, 2048 >=20, 4096 >=12, natural >=24 pairs at >=12 prompts, fixed trajectories >=8); `[[PENDING-F07: PRIMARY_RESULT]]`; `[[PENDING-F07: SECONDARY]]`; `[[PENDING-F07: GATES]]`.
- Do not reuse the v1.5 F10 23-pair result as the v1.6 F07 result; separate fixed-budget / equal-token / equal-sequence / fixed-trajectory endpoints.

## 11. Provisional gate state (23 gates; MISSION_STATUS.json as_of_utc 2026-12-27T05:41:36Z)

No v1.6 FINAL_ACCEPTANCE exists. `F/FINAL_ACCEPTANCE.json` is the v1.5 baseline (18 gates, 11 PASS / 5 FAIL / 1 PASS_WITH_SCOPE / 1 CANCELLED_BY_USER) and must not be shown as the v1.6 table.

| gate | provisional | basis at draft cut |
|---|---|---|
| BASELINE_INTEGRITY | PASS | F00 baseline; F10 hash checks |
| ENVIRONMENT_IDENTITY | PASS | ENVIRONMENT_LOCK/HARDWARE_SNAPSHOT; v1.5 8/8 inherited (no fresh v1.6 8/8) |
| B1_GPU_EXECUTED | PASS | V16-F01-01..02 |
| INT8_REFERENCE_VALIDATED | PASS | V16-F01-05 |
| INT8_FIRST_DIVERGENCE_IDENTIFIED | PASS | V16-F02-01..02 |
| INT8_ACTIVATION_NUMERICS | **FAIL_UNRESOLVED_REFERENCE_INCONSISTENCY** | V16-F01-06/07/10 |
| INT8_FORCED_REPLAY | **PASS_WITH_SCOPE** | V16-F01-04; R_exact-vs-B1 only; B0 still FAIL |
| INT8_PRODUCTION_PERFORMANCE | IN_PROGRESS | F01/F03/F07 not complete |
| VAE_COMPLETE_PAIRING | IN_PROGRESS | F04 pending |
| VAE_NUMERICS | IN_PROGRESS | F04 pending |
| VAE_REPEATABILITY | IN_PROGRESS | F04 pending |
| VAE_WINNER_STABILITY | IN_PROGRESS | F04 pending |
| ASR_BATCH_CAUSAL_EXPERIMENT | PENDING | F05 pending |
| ASR_ENVIRONMENT_ISOLATION | PENDING | F05 pending |
| NATIVE_PER_ANOMALY_AUDIT | IN_PROGRESS | F06 pending |
| R_B_PERFORMANCE_ABLATION | PENDING | F07 pending |
| HIP_GRAPH_REGRESSION | PASS | V16-F08-01..03 |
| FOUR_METRIC_COVERAGE | PASS | V16-WSB-01/02; F10 |
| WINNER_SELECTION_CORRECTNESS | PASS | V16-F10-01/02 |
| RTF_COHORT_CORRECTNESS | PASS | V16-F10-03/04 |
| BLOG_CLAIMS_AUDITED | PENDING | this draft is unaudited |
| GITHUB_PUBLISHED | PENDING | F12 |
| REMOTE_VERIFIED | PENDING | F12 |

**Provisional counts: 9 PASS / 1 PASS_WITH_SCOPE / 1 FAIL_UNRESOLVED_REFERENCE_INCONSISTENCY / 6 IN_PROGRESS / 6 PENDING = 23.**

**Provisional judgements:** `ENGINEERING_BLOG_READY=PENDING`; `FOUR_METRIC_SCIENTIFIC_VALIDATION=PASS_WITH_SCOPE`; `INT8_NUMERICAL_QUALIFICATION=NO_GO`; `VAE_NUMERICAL_QUALIFICATION=IN_PROGRESS`; `AMD_EDITORIAL_REVIEW_READY=PENDING`; `FULL_FIVE_METRIC_WSB=NOT_COMPLETED`.

## 12. 20-question answer skeleton (English)

**Q01 — One-paragraph verdict?** B0 production kept; B1 executed and bit-identical to R_exact but the independent oracle exposes R_exact double rounding; B2 is oracle-exact but fails R_exact/forced replay and is not adopted; no candidate passes both references; no blanket INT8 numerical PASS; `INT8_NUMERICAL_QUALIFICATION=NO_GO` (provisional); four-metric scope; Q3O CANCELLED_BY_USER; F04–F07 not delivered. `[V16-F01-06/10, V16-F03-04, V16-SCOPE-01]`
**Q02 — What is new or overturned versus v1.5?** B1 executed; R_oracle and double-rounding; residual localization; B2; step-27 cause changed; tie correction; F10 repairs; graph warmup accounting; F04–F07 still pending. `[V16-F01..F03, V16-F02, V16-F08, V16-F10]`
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
**Q18 — F04 VAE completion result?** `[[PENDING-F04: ...]]` — report not delivered; no result may be written. Four VAE gates IN_PROGRESS.
**Q19 — F05 ASR batch/environment isolation result?** `[[PENDING-F05: ...]]` — report not delivered; two gates PENDING.
**Q20 — F06 anomaly audit, F07 ablation, current gates and publication advice?** F06 `[[PENDING-F06: ...]]` (IN_PROGRESS); F07 `[[PENDING-F07: ...]]` (PENDING). Provisional gates §11: 9 PASS / 1 PASS_WITH_SCOPE / 1 FAIL_UNRESOLVED / 6 IN_PROGRESS / 6 PENDING; `INT8_NUMERICAL_QUALIFICATION=NO_GO`; `FOUR_METRIC_SCIENTIFIC_VALIDATION=PASS_WITH_SCOPE`; `ENGINEERING_BLOG_READY=PENDING`; `AMD_EDITORIAL_REVIEW_READY=PENDING`; `FULL_FIVE_METRIC_WSB=NOT_COMPLETED`. Wait for F04–F07 and the v1.6 FINAL_ACCEPTANCE before final text; this draft is not final acceptance.

## 13. Inconsistencies and hand-off cautions (full list: `v16_pending_inputs.md` §7)

- `F/FINAL_ACCEPTANCE.json` is the v1.5 baseline (18 gates); no v1.6 FINAL_ACCEPTANCE exists; only `MISSION_STATUS.json` (provisional) is quoted.
- F-root v1.5 documents (`FINAL_REPORT_ZH.md`, `TECHNICAL_BRIEF_EN.md`, `BLOG_CLAIMS.md`, ...) are still v1.5 snapshots; this draft does not overwrite them. There is no `TECHNICAL_REPORT_EN.md` in F (baseline name is `TECHNICAL_BRIEF_EN.md`).
- v1.5 and v1.6 gate vocabularies differ; never mix them in one table. `INT8_FORCED_REPLAY=PASS_WITH_SCOPE` is R_exact-vs-B1 only; `INT8_ACTIVATION_NUMERICS` is `FAIL_UNRESOLVED_REFERENCE_INCONSISTENCY`, not a simple PASS/FAIL.
- `ENVIRONMENT_IDENTITY=PASS` is provisional; `ENVIRONMENT_LOCK.json` explicitly says no fresh v1.6 8/8 check.
- Status narrative is stale (figures 2/3/4/12 only; F06 cap8192 note) — use the filesystem and delivered reports.
- `selected_v16_final` is derived and equals v15-native; any production change requires re-derivation. F08 inherited hook evidence is conditional on no production change (B0 kept).
- v1.5 statements superseded: B1 never acquired GPU lock; 0.961738/210; residual unmeasured; old fallback PER cells; old RTF selected column. Keep them only as history.
- F07 must not reuse the v1.5 F10 23-pair result; the expanded v1.6 groups are pending.
- Manifests (`MANIFEST_SHA256.txt`, `PUBLICATION_MANIFEST.json`) are inherited v1.5-path manifests; F12 must rebuild and re-verify. Do not claim a validated v1.6 commit.

## 14. Evidence index (relative to F) and reproduction pointers

| document / path | content |
|---|---|
| `V16_F01_B1_RESULTS.md` | B1 build/execution, matrices, replay, counters |
| `V16_F01_REFERENCE_REPORT.md` | R_oracle design, main capture, synthetic matrix, residual geometry |
| `V16_F01_REFERENCE_EXTENDED.md` | 24.66M extended capture, localization, propagation |
| `V16_F02_DIVERGENCE_REPORT.md` | step 27, causal substitution, tie correction, repeatability, trajectories |
| `V16_F03_B2_REPORT.md` | B2 and NOT ADOPTED decision |
| `V16_F08_GRAPH_REPORT.md` | warmup-excluded graph recompute |
| `V16_F10_REPORT.md` | F10 repair, cohorts, validator, C1–C8 |
| `analysis/f01_v16/`, `analysis/f01_ref_v16/`, `analysis/f02_v16/`, `analysis/f03_v16/`, `analysis/f08_v16/`, `analysis/f10_v16/`, `analysis/f11_v16/figures/`, `analysis/f11_v16/chart_data/` | raw/summary data, scripts, figures |
| `analysis/f11_v16/drafts/v16_blog_claims_draft.md` | V16-* claim ledger |
| `analysis/f11_v16/drafts/v16_pending_inputs.md` | authoritative pending list and inconsistencies |
| `REPRODUCE.md` (v1.5, baseline style) and `v16_reproduce_draft.md` | reproduction routes: v1.6-specific sections are in the draft |

*This is an F11 draft, not final acceptance and not an AMD- or author-endorsed document. F04–F07 and the v1.6 FINAL_ACCEPTANCE are still pending.*
