# V16 F02 — Repeatability, first-divergence localization and independent trajectory validation

- **Campaign:** YUE2-INT8-1.6-RX7900XTX-BLOG-FINAL (MISSION YuE2 INT8 1.6)
- **Task:** shared task-7 — F02 repeatability / first-divergence owner (`f02-divergence`)
- **Write scope:** `F/analysis/f02_v16/diag_step27/**`, `F/analysis/f02_v16/repeat/**`, `F/analysis/f02_v16/indep/**`, this report
- **Prereg:** `F/PREREGISTRATION_V16.json` (f02 section; sha256 `1bdf8909...`), `F/analysis/f02_v16/PREREGISTRATION_V16_F02.json` (sha256 `a210973d...`), frozen before new B1 logits
- **Frozen thresholds (unchanged, not relaxed):** top1_agreement ≥ 0.99 and relative_l2_max ≤ 0.01 over the full fixed sequence; no dropped or shortened steps
- **Hardware:** 1× AMD Radeon RX 7900 XTX (gfx1100), ROCm 10.1, all GPU work via `state-v16/bin/v16q` at priority 950; one job at a time through the queue

## 0. Bottom line

1. **Repeatability is exact.** Three independent new processes replayed the full 9435-step sequence: R_exact vs R_exact, B0 vs B0 and B1 vs B1 are **bit-identical** to the primary runs (same 9435×184704 float32 array SHA-256, max abs diff 0, top1 agreement 1.0, top5 overlap 1.0). No non-determinism was observed; step-time medians are stable within ≤0.4 %.
2. **Step-27 first divergence is localized to one activation-quantization amax event in layer 26 `down_proj`.** At step 27 the input to layer-26 `down_proj` activation quantization is bit-identical between R_exact and B0, but block 24 channel 11 changes the block amax: 2.28125 in R_exact/B1 vs 2.265625 in B0. That changes the block scale (`0.01796259917318821` → `0.017839567735791206`, 0.6897 % relative) and 53/128 int8 codes of that one block. Everything before this call is bit-identical.
3. **The trigger is NOT the fp32 butterfly.** The exact fp64 Hadamard sum is `-2.2734374160063453`, whose nearest bf16 is `-2.265625`. R_exact's torch `float64 → float32 → bfloat16` double rounding first lands exactly on the bf16 midpoint `-2.2734375` and then RNE-to-even picks `-2.28125`. The independent single-RNE oracle (`R_oracle`) picks `-2.265625`, identical to B0 (whose fp32 butterfly pre-bf16 value is `-2.273437261581421`). On the trigger call the oracle is 0/6144 codes different from B0 but 53 codes + 1 scale different from R_exact/B1. B1 inherits the R_exact double-rounding defect.
4. **The step-27 event is causal and propagates to logits.** Step 27: 66,954 entries differ, max |Δ| 0.0625, relative L2 0.0035757. After it, layer 27 hidden state differs and the layer-27 KV entry written at step 27 is the only persistent KV difference: from step 28 onward only layer-27 attention differs while its q/k/v inputs are bit-identical. Causal substitution — replacing only the step-27 `26.down` quant output on B0 with R_exact's captured (codes, scale) — restores bit-identical R logits for rows 0..33 (through step 33), and divergence reappears at **step 34** (a second independent trigger).
5. **Tie correction verified.** Using strict canonical `np.argmax` top1 (prereg wording), R vs B0 top1 agreement is **0.97742448** with first mismatch at **step 728** — and at 728 the reference top1 is an exact tie (17 and 23 both 20.875). The older `top_rows` number 0.96173821 / first 210 is an `argpartition` tie-ordering artefact: at step 210 indices 91 and 96750 are exactly tied at 22.0 in R; `top_rows` picked 96750, B0 picked 91, canonical argmax picks 91 for both. 105 of the 213 strict mismatches are equal-max ties; tie-aware agreement is 0.98855, still < 0.99.
6. **Independent validation trajectories — R_exact vs B1 is bit-identical on all three predeclared sequences.** B_p185_c1 (3564 steps), B_p042_c0 (12583), B_p090_c0 (13098): top1 1.0, top5 1.0, relative L2 max 0.0, max_abs 0.0, no first divergence; per-slot logits array SHA-256 equal for R and B1. The optional supplemental B0 arms were **not measured**: all three `f02_indep_*_B0` jobs exited 2 after 0.06 s because the worker rejects `--arm B0` (valid: A, R, B); unresolved and not rerun (addendum, §6). Required R-vs-B1 validation is complete.

## 1. Inputs, hashes and sequence verification

All four trajectories are read from `state-v14/wsb/candidates/B/<slot>/{abc_tokens.npy,semantic.npy,request.json}`; the forced sequence is
`abc_ids + [ABC_END (151848), MUSIC_START (151851)] + [CODEC_OFFSET (151853) + semantic]`.
`seq_sha256 = sha256(json.dumps(seq))`, `prefix_sha256 = sha256(json.dumps(token_prefixes(SongRequest), tokenizer))`. Both were recomputed independently before use (`indep/trajectory_hashes.json`).

| slot | role | steps | abc | semantic | seq_sha256 | prefix_len | prefix_sha256 | seed |
|---|---|---:|---:|---:|---|---:|---|---:|
| B_p187_c0 | primary | 9435 | 2435 | 6998 | `d2df21db…e4672c71f` | 592 | `a8c732be…a37d74b` | 831188 |
| B_p185_c1 | indep #1 zh short | 3564 | 688 | 2874 | `7eaa4b55…2bc08f2a` | 348 | `d4783dd3…22337243` | 831204 |
| B_p042_c0 | indep #2 zh long | 12583 | 3648 | 8933 | `04324bd8…c0849a4e` | 496 | `91fb4498…9281175` | 831043 |
| B_p090_c0 | indep #3 en longest | 13098 | 4096 | 9000 | `147f2dc3…d7b354` | 709 | `2daa95be…52d5f27` | 831091 |

Full hashes are in `indep/trajectory_hashes.json`. All arms of a slot report identical `sequence_sha256` and `prefix_sha256` in their `worker_result.json`. Prefill and all non-decode math are bf16 (INT8 only replaces AR decode linears); both R/B0 legacy request normalization and the B1 worker's preserved-request path give the same prefix hash (verified).

## 2. Metrics, incl. ties (fixed before looking at new outcomes)

- **strict top1 agreement**: `count(np.argmax(ref_row) == np.argmax(cand_row)) / N`, where `np.argmax` returns the first index of the maximum. This is the prereg `count(argmax logits equal)/N` definition and the primary threshold metric.
- **legacy top_rows top1**: the worker's `argpartition(arr,-5)`→`argsort` ordering. Ties have undefined order there; kept only to reproduce the v1.5 numbers. NOT used for verdicts.
- **tie mismatch**: strict top1 differs but the two top1 maximum values are exactly equal.
- **tie-aware top1 agreement** (descriptive): strict agreement, plus a strict mismatch counts as agreement when both arms' top1 maximum value is identical (the candidate's argmax is inside the reference top1 tie set).
- **top5 overlap**: mean |set(ref top5) ∩ set(cand top5)| / 5 from `top_rows` (same as prior compare).
- **relative L2**: `||cand−ref||_2 / max(||ref||_2,1e-30)` on float32 rows; **max_abs_diff** = max_vocab |cand−ref|; **margin** = largest logit − second-largest logit from the full row (0 for exact top ties).
- relative-L2 P95 uses linear-interpolation numpy percentile. Phases: abc / transition (2) / semantic. Context windows = consecutive 1024-token windows, all reported in the JSON/CSV files.

## 3. Primary trajectory: tie correction (verified from the primary logits, not from top_rows)

Recomputed from `F/analysis/f04/forced_replay/R/logits.npy` and `.../B/logits.npy` (arrays sha256 in `repeat/primary_logits_sha256.json`); `np.argmax` on the full 184704-wide row; full audit in `diag_step27/tie_audit_verify.json` + `strict_top1_R_B0.npz`.

| quantity | value |
|---|---:|
| strict canonical top1 agreement R vs B0 | **0.9774244833068363** (213 / 9435 mismatch) |
| first strict top1 divergence | **728** |
| legacy top_rows top1 agreement | 0.9617382087970323 (361 / 9435 mismatch) |
| legacy first top_rows top1 mismatch | 210 (NOT a strict top1 divergence) |
| top1 max value equal | 5601 / 9435 = 0.5936407 |
| strict mismatches with equal max value (tie mismatch) | 105 |
| strict mismatches with different max value | 108 |
| tie-aware top1 agreement (1 − 108/9435) | 0.9885533 (still < 0.99) |
| top_rows mismatches with equal top1 value | 203 |
| top_rows top1 index ≠ strict argmax (R / B) | 287 / 295 |
| ref top1 margin == 0 (top tie) | 526 / 9435 |

- **Step 210** — R top1 candidates **91 = 22.0** and **96750 = 22.0** are exactly tied. R `top_rows.top1` = 96750 (argpartition tie order), B0 `top_rows.top1` = 91 (B0 has 91=22.0, 96750=21.875). Canonical `np.argmax` = 91 for both; both max values equal 22.0; strict top1 matches. The old 'first mismatch at 210' is not a top1 divergence.
- **Step 728** — R strict top1 = **17** at 20.875, but R also has **23 = 20.875** (exact tie; canonical argmax takes the first index 17). B0 has 23 = 20.875 and 17 = 20.75 → B0 argmax 23. R margin 0.0, B0 margin 0.125; shared top5 sets `{17,23,19,16,21}`. The first strict top1 divergence is therefore a reference top-tie boundary crossing, not a distinct divergence mechanism.
- The lead's `top1_tie_audit.json` v2 now records 105 tie mismatches (the older 210 field was a double count and is superseded).
- At step 27 the top1 is unchanged (15, 19.25) while top5 overlap is 0.8 because tied tail ranks shift.

## 4. A) Repeatability — independent new processes, full 9435 steps

Each repeat is a fresh `python3` process, same inputs/prefix/seed/config as its primary arm: R/B0 via `scripts/forced_replay_worker.py --arm R|B` and B1 via `scripts/f01_forced_replay_worker_b1_v16.py --build-kind audit` (same audit build as the primary B1 run). Directories: `F/analysis/f02_v16/repeat/{R,B0,B1}/`; job scripts `repeat/job_repeat_*.sh`; job logs `state-v16/queue/logs/f02_repeat_*.log`.

| arm | repeat dir | logits array sha256 | = primary sha? | max abs diff | top1 | top5 | first diff | step-median primary → repeat |
|---|---|---|---|---:|---:|---:|---|---|
| R_exact | `repeat/R` | `603dc0f8…c9d1dc` | YES (primary R, same full sha) | 0.0 | 1.0 | 1.0 | none | 0.0269695 → 0.0269445 s |
| B0 | `repeat/B0` | `bccde300…31607f` | YES (primary B0, same full sha) | 0.0 | 1.0 | 1.0 | none | 0.0191125 → 0.0190410 s |
| B1 (audit) | `repeat/B1` | `603dc0f8…c9d1dc` | YES (primary B1_audit, same full sha) | 0.0 | 1.0 | 1.0 | none | 0.0192085 → 0.0191885 s |

R repeat details: `repeat/compare_R_R.json/.csv` (label `R_repeat_vs_primary_R`), logits sha256 `603dc0f8e4d891c6862c245b73308de3e9c35eff39cb8463a4758679b6c9d1dc` identical to primary R; load 8.73 s, prefill 0.6005 s (primary 10.54 s / 0.5859 s); greedy_sequence_sha256 identical. The full `worker_result.json` step-time arrays are in `repeat/R/worker_result.json`.
B0 repeat: same full sha as primary (`bccde300f7cd854d7136f77eefeb5980c44652bd7e2f068d2cdbc07cc131607f`); B0 repeat job wall 216.7 s. B1 repeat: same full sha as primary B1_audit (`603dc0f8…c9d1dc`, which equals primary R and repeat R); job wall 221.4 s; **B1 device-audit counters identical to primary** `[24000096 blocks, 1028306 quant launches, 317586176, 1556610 GEMV launches]` for 9434 steps, and `/proc/self/maps` shows B0 extension absent and B1 extension present (`repeat/repeat_summary.json`). B1 repeat is the audit build (same as primary); the audit counters do not affect math.
All repeat comparisons: `repeat/compare_{R_R,B0_B0,B1_B1}.json/.csv`; aggregate `repeat/repeat_summary.json`; logits arrays sha256 `repeat/primary_logits_sha256.json` + `repeat/*_sha` values in summary. Load times vary 8.7–11.5 s across processes (primary R load 10.54 s) without affecting logits; step medians differ by ≤0.4 % (R 0.09 %, B0 0.37 %, B1 0.10 %).

**Verdict A:** repeatability is exact in all three arms; no non-determinism was observed (see `repeat/repeat_summary.json`).

## 5. B) Step-27 first-divergence source localization

### 5.1 Method and equivalence proof

Diagnostic capture uses the same worker code path with `GraphAR(..., capture=False)` (eager `_decode`, attention backend still `flash`), 30 decode steps after the same 592-token prefill: steps/logits indices 0..30. Captures: full logits, and per layer × step (bf16 raw bits stored as uint16): `in` (layer input; layer0 = embedding), `norm1`, `qproj,kproj,vproj`, `qnorm,knorm`, `qrope,krope` (post-RoPE), `attn_out` (=`va_out` from varlen_attention, all equal), `oproj`, `xmid` (post-attn residual), `norm2`, `gate,up`, `down_in`, `down`, `final_pre`, `final_norm`; and every activation-quantization call (input bf16 bits, int8 codes, float32 scales; 109 calls/step = 3270 calls — matches the B1 audit launch counts).

**Equivalence:** for all three arms (R, B0, B1) the 31 eager logits rows are **bit-identical** to the primary graph-replayed logits (`diag_compare.json: diag_logits_vs_primary`; max abs diff 0.0, first diff step null). Hooks did not perturb values: for 3270/3270 quant calls the recorded quant input equals the corresponding captured activation (`norm1` for qkv, `attn_out` for o, `norm2` for gateup, `down_in` for down). `attn_out == va_out` for all steps/layers. R vs B1 caps: **no differing element in any of the 20 captured quantities**; quant codes/scales also identical (0 diff, 3270 calls).

### 5.2 Earliest difference at step 27

Steps 0–26: no captured tensor differs between R and B0 (all 20 quantities), and no quant code/scale differs. **At step 27, the first difference is a single quant call:**

- quant call index **2938** (0-based over 3270) = step 27, ord **104** = **layer 26 `down_proj`** (K=6144, 48 blocks of 128).
- block **24** (flat 3072…3199), channel **11** (flat 3083) is the amax element; the block's amax differs, so its scale differs and **53/128** codes in block 24 change (all code changes in this call); other 47 blocks 0 diff; this is the first differing call (the later step-27 scale/code diffs are downstream, §5.4).
- Everything before this call is bit-identical: layers 0–25 all captured tensors; layer 26 `in`, `norm1`, `qkv` projections/q-norm/k-norm/RoPE, attention, `o`, `xmid`, `norm2`, `gate`, `up`, `down_in`. `down_in` (the quant input) is bit-identical → the mismatch is inside quantization of `26.down`.
- After it: layer 26 `down` differs (705 elems) → layer 27 `in` (295), `norm1` (255), `qproj` 1317, `qrope` 1242, `attn_out` 1012, `oproj` 1367, `xmid` 606, `norm2` 552, `gate` 4388, `up` 4621, `down_in` 5127, `down` 1426 → logits[27]: 66,954/184,704 entries differ, max |Δ| 0.0625, relative L2 0.0035757 (top1 stays 15=19.25, top5 overlap 0.8).

### 5.3 Exact rounding event (why R_exact and B0 disagree)

At block 24 channel 11 (full block x bits in `trigger_detail.json`, field `x_u16`):

| quantity | value |
|---|---:|
| exact fp64 Hadamard sum | −2.2734374160063453 |
| bf16 midpoint between −2.265625 and −2.28125 | −2.2734375 |
| exact − midpoint | +8.3994e-8 (exact is on the −2.265625 side) |
| R_exact: fp64 → float32 | −2.2734375 (exactly the midpoint) → RNE tie-to-even → bf16 **−2.28125**, u16 49170 |
| B1: fp64 butterfly, pre-bf16 | −2.2734375 → bf16 **−2.28125**, u16 49170 (same as R) |
| B0: fp32 butterfly, pre-bf16 | −2.273437261581421 → bf16 **−2.265625**, u16 49169 |
| R_oracle (true single RNE) | bf16 **−2.265625**, u16 49169 (= B0) |

Consequences: block amax **2.28125** (R/B1) vs **2.265625** (B0/oracle); block scale **0.01796259917318821** vs **0.017839567735791206** (relative difference 0.6897 %); after that 53/128 codes in block 24 differ by ±1 (e.g. ch0 45→46, ch1 −31→−32, ch2 −103→−104; channel 11 code is −127 in all).

**Oracle check on the trigger call (all 48 blocks / 6144 codes):** R_oracle vs R_exact 53 code mismatches + 1 scale mismatch; R_oracle vs B1 53 code mismatches; **R_oracle vs B0: 0 code mismatches, 0 scale mismatches**. So B0 is the mathematically correct (single-RNE) result here; R_exact's implementation is inconsistent with its own single-RNE contract. This repeats the F01 finding (64 rotated bf16 values → 25 code mismatches on the 2310-call capture) and now shows it is the cause of the step-27 trajectory divergence.

**Simulation validation (independent re-implementation):** numpy fp32 butterfly (same 7-stage order), fp64 butterfly, and torch `f64→f32→bf16` all reproduce the captured quantization **exactly** on this call: R 0/6144 code, 0/48 scale; B0 0; B1 0. So the mismatch is not a measurement artefact and is fully accounted for by the rounding path.

### 5.4 Does it propagate to logits? (causal substitution)

Two fresh-process eager runs replayed the trajectory with ONE activation-quantization result substituted at step 27, ord 104 (call 2938): the quantizer's (int8 codes, float32 scale) output is replaced by the other arm's captured values. The injection asserts and logs `x_equal=True` (quant input equals the captured input).

**B0 with R_exact's step-27 quant (removing the trigger)** — 45-step run (`intervene_B0_fixR`) and full 9435-step run (`intervene_B0_fixR_full`):

- logits rows 0..33 are **bit-identical to primary R_exact** (34 rows; maxabs 0.0) — i.e. step-27 (which had maxabs 0.0625 in unmodified B0) and steps 28..33 are restored exactly;
- the first new divergence is at **step 34** (maxabs 0.15625, relative L2 0.015015); afterwards all 9401 remaining rows differ (full run; maxabs 28.5, max relative L2 1.0 over the tail — chaotic growth after the second event);
- so the single step-27 quantization event causally accounts for the divergence from step 27 through step 33. Removing it puts the trajectory back on the R_exact path until a **second independent trigger at step 34** (not further localized). The 9435-step divergence is therefore a sequence of discrete rounding events, not a smooth cumulative drift.
- the reverse direction (R + B0's step-27 quant) was queued in the same job but did not run because the job aborted in its post-comparison stage (below).

**Job note (honest reporting).** Both intervention jobs exited 1 in the post-run comparison, after the injection succeeded and after the logits file was fully written. A chunk-slice bug compared the last partial slice (46 vs 128 rows for the 45-step run; 92 vs 91 for the 9436-row full run) and raised a broadcast ValueError. The logits arrays are intact: `intervene_B0_fixR/logits.npy` (46 rows) and `intervene_B0_fixR_full/logits.npy` (9436 rows = row 0..9435, one extra row beyond primary's 9435; only rows 0..9434 compared). The numbers above were recomputed offline from those arrays and stored in `result_recovered.json` + `recovery_vs_primary_R.npz`; both logs contain `INJECTED at step 27 ord 104 x_equal True`. The script was fixed afterwards (`end = min(st+128, steps+1)`) but the fixed path was not rerun.

Propagation evidence already from the capture: after the trigger, every later code-diff call through step 30 has a changed quant input (only downstream); at steps 28–30 only layer-27 `attn_out` differs **with q/k/v inputs equal**, because the layer-27 KV entry written at step 27 differs (KV hashes: prefill/26 equal all layers; 27,28,30 differ only layer 27). Hence the persistent post-27 difference is KV-cache propagation of the same single event plus its downstream quantization differences, not new independent triggers (observed through step 30).

### 5.5 Alternative explanations (explicitly ruled out)

| hypothesis | evidence |
|---|---|
| fp32 butterfly rounding error | **No** — the deviation is in the reference's f64→f32→bf16 amax; the exact oracle and B0 agree (u16 49169), R/B1 are the odd ones (49170); B0's fp32 butterfly is reproduced exactly by numpy fp32 simulation |
| attention numeric difference | No difference while q/k/v equal; `attn_out == va_out` everywhere; after step 27 only layer-27 attn differs and its q/k/v inputs are equal (KV-induced) |
| graph vs eager | eager logits are bit-identical to graph logits for all 3 arms, 0..30 (maxabs 0) |
| measurement error / hook perturbation | quant input equals captured activation 3270/3270; simulation reproduces captured codes/scales 0 mismatch; R-vs-B1 all caps 0 diff |
| reference inconsistency | **YES** — R_exact implementation (f64→f32→bf16 double rounding) != its single-RNE contract R_oracle; this block is one instance |
| single-layer quant error | **YES** — one call (26.down), one block (24), one channel (11) amax/scale; no earlier difference |
| cumulative error | **No single smooth drift** — no earlier difference before step 27; fixing the one step-27 quant event restores exact R logits through step 33, then a second independent trigger appears at step 34 (§5.4); after 27 all code-diff calls through step 30 have changed inputs |
| KV cache propagation | **YES** — layer 27 KV differs from step 27 onward; steps 28–30 differ only in layer-27 attention with equal q/k/v |

### 5.6 First strict top1 divergence (step 728)

`out728_R` / `out728_B0` replay 725 graph steps (16.76 s), then capture logits 726..730 with the eager tail; diag logits are **bit-identical to primary for all rows 0..730** in both arms (`diag_compare_728.json`). Strict mismatches in 0..730 are exactly `[728]`.

- **At step 728:** R strict top1 = **17** (20.875); R also has **23 = 20.875** → exact top tie, R margin 0.0. B0 top1 = **23** (20.875) with 17 = 20.75 → B0 margin 0.125. Top5 sets are the same `{17,23,19,16,21}`; max abs diff 0.125, relative L2 0.004378. Neighbouring 724–727 and 729–730 all match strict top1 (margins 7.375, 3.375, 1.875, 0.25, 1.0, 1.0).
- At 728 the state is already broadly diverged (captured 726..730: differences in 25–26/28 layers, ~160k quant code diffs per step); so 728 is **not a new divergence source** — it is the first time the already-diverged state crosses a top-1 tie boundary. 110 of the 213 strict top1 mismatches in the full trajectory have reference margin 0 (526/9435 steps have a reference top tie).
- Tie-aware top1 agreement (1 − 108/9435) = **0.988553**, still < 0.99 → both the strict and a tie-aware gate fail for R vs B0.

## 6. C) Independent validation trajectories (predeclared)

Predeclared in `PREREGISTRATION_V16_F02.json`: **B_p185_c1** (zh short, 3564 steps), **B_p042_c0** (zh long, 12583), **B_p090_c0** (en longest, 13098). Each slot was replayed as a fresh-process full forced sequence for **R_exact** and **B1 (audit build)**, same worker code/inputs; sequence+prefix hashes verified for every run against `indep/trajectory_hashes.json` (all `seq_sha_ok`/`prefix_ok` true; step counts exactly 3564 / 12583 / 13098 — no shortening or dropped steps).

| slot (lang) | steps | top1 | top5 | relL2 mean/median/P95/max | maxabs | first nz | first top1 | ref margin mean/median (zero) | verdict | logits sha256 R = B1 |
|---|---:|---:|---:|---|---:|---|---|---|---|---|---|
| B_p185_c1 (zh short) | 3564 | 1.0 | 1.0 | 0 / 0 / 0 / 0 | 0.0 | none | none | 1.8038 / 0.625 (210) | **PASS** | `62a3211c…` |
| B_p042_c0 (zh long) | 12583 | 1.0 | 1.0 | 0 / 0 / 0 / 0 | 0.0 | none | none | 2.4397 / 0.750 (652) | **PASS** | `bb1b9c86…` |
| B_p090_c0 (en longest) | 13098 | 1.0 | 1.0 | 0 / 0 / 0 / 0 | 0.0 | none | none | 2.5850 / 1.000 (572) | **PASS** | `653a1ff6…` |

All three: strict top1 = top_rows legacy top1 = 1.0; top5 overlap mean 1.0; relative L2 (mean, median, P95, max) all 0.0; max_abs_diff_max 0.0; no first nonzero logit diff, no first top1 divergence; tie-aware agreement 1.0 (no tie mismatches, top1 max value equal at every step); every phase (abc/transition/semantic) exact; greedy_sequence_sha256 equal. R and B1 logits arrays have identical SHA-256 per slot. Full per-step data: `indep/<slot>/compare_R_B1.{json,csv}`; hashes `indep/<slot>/logits_sha256.json`; aggregate `indep/indep_summary.json`.

Step-time medians R → B1: B_p185_c1 0.022948 → 0.015221 s; B_p042_c0 0.029043 → 0.021028 s; B_p090_c0 0.029424 → 0.021657 s (per-step wall around `g.step` inside the worker; load excluded; B1 audit build).

**Verdict C:** 29,245 predeclared independent steps, **R_exact vs B1 bit-identical everywhere → PASS** (top1 1.0 ≥ 0.99; relative L2 max 0.0 ≤ 0.01). The optional supplemental B0 arms were **not measured**: the three `f02_indep_*_B0` jobs exited 2 after 0.065 s because `forced_replay_worker.py` rejects `--arm B0` (valid choices A, R, B) and were not rerun (addendum below). Independent-validation conclusions of this task are therefore R-vs-B1 only, as directed by the lead; B0 independent comparisons remain unresolved.

## 7. Verdicts, scope and remaining uncertainty

- **Prereg thresholds unchanged** (top1 ≥ 0.99, relative L2 max ≤ 0.01). Primary R_exact vs B0: **FAIL** (0.977424 / 0.059733). Primary R_exact vs B1: **PASS, bit-identical** (1.0 / 0.0; equal array sha). B0 vs B1 therefore equals R vs B0. Independent R_exact vs B1: PASS bit-identical on all three slots.
- **Root cause of the R/B0 divergence is a reference-implementation defect, not the fp32 butterfly:** R_exact's torch `float64 → bfloat16` cast goes through float32 (double rounding). At step 27 layer-26 `down_proj` block 24 channel 11 the exact Hadamard sum is `-2.2734374160063453`, only `8.4e-8` from the bf16 midpoint `-2.2734375`. R_exact (and B1, which replicates it) first round to exactly that midpoint in float32 then RNE-to-even to `-2.28125`; the single-RNE oracle and B0 get `-2.265625` (B0's fp32 butterfly pre-bf16 is `-2.273437261581421`). The scale changes 0.6897 % and 53/128 codes in the block change. On the trigger call R_oracle == B0 exactly (0/6144) and differs from R/B1 in 53 codes + 1 scale.
- **Consequence for the qualification reading:** B1 is bit-identical to the *implemented* R_exact but not to the mathematical single-RNE contract at this event. Thus B1's PASS is a match-to-R_exact-implementation result; whether B1 would pass an R_oracle-referenced threshold over the full trajectory is **unmeasured** (F01 measured only the 2310-call capture: 25 code mismatches / 64 rot values). Do not describe B1 as numerically exact in an oracle sense.
- **Not localized / not measured:** the second independent trigger at step 34 (found after fixing step 27) was not localized further; the reverse intervention (R + B0's step-27 quant) did not run; B0 independent arms not measured (invalid-arm launch: exit 2 in 0.06 s; unresolved, not rerun); only steps 0..30 (+726..730) have per-layer captures; the full intervention comparison job exited 1 after the injection (chunk-slice bug) and its numbers were recovered offline from intact logits (see §5.4); a clean-build B1 timing repeat was not run (all B1 runs are the audit build).
- **What was excluded:** fp32 butterfly arithmetic error; attention operator numeric difference (attn_out == va_out; differences only where inputs/KV differ); graph-vs-eager numeric difference (eager logits bit-identical to graph logits); measurement/hook perturbation (quant inputs equal captured activations 3270/3270; simulations reproduce captured outputs); a single smooth cumulative drift (fixing one event restores 7 steps, new step-34 event; later code-diff calls are all downstream).

## 8. Evidence index (F = `…/execution-v1.6/rx7900xtx-blog-final`)

| path | content |
|---|---|
| `analysis/f02_v16/diag_step27/diag_compare.json` | diag==primary equality; caps & quant R/B0/B1 comparisons; first diff details |
| `analysis/f02_v16/diag_step27/trigger_detail.json` | 53 differing channels in block 24 (x bits, exact, R/B0/B1/oracle values, scales) |
| `analysis/f02_v16/diag_step27/trigger_summary.json` | consolidated step-27 trigger numbers |
| `analysis/f02_v16/diag_step27/out_{R,B0,B1}/{meta.json,caps.npz,quant.npz,logits.npy}` | 30-step eager captures: 20 tensors×28 layers×31 steps, 3270 quant calls, logits 0..30 |
| `analysis/f02_v16/diag_step27/diag_capture_arm.py`, `job_capture.sh` | capture code + job (v16q `f02_diag_step27_capture`, exit 0, 66 s) |
| `analysis/f02_v16/diag_step27/strict_top1_R_B0.npz` | per-step strict argmax indices & max values for R/B0 |
| `analysis/f02_v16/diag_step27/tie_audit_verify.json` | independent tie-audit numbers (§3) |
| `analysis/f02_v16/diag_step27/{out728_R,out728_B0}`, `diag_compare_728.json` | 725-graph-prefix + 5-eager-step capture around step 728; equality to primary; top1/tie facts |
| `analysis/f02_v16/diag_step27/intervene_B0_fixR/` (logits 46 rows, `result_recovered.json`) | short causal substitution (0..45) |
| `analysis/f02_v16/diag_step27/intervene_B0_fixR_full/` (logits 9436 rows, `result_recovered.json`, `recovery_vs_primary_R.npz`) | full 9435-step causal substitution |
| `analysis/f02_v16/diag_step27/diag_intervention.py`, `job_intervention.sh`, `job_intervention_full.sh` | intervention code/jobs |
| `analysis/f02_v16/repeat/repeat_summary.json` + `compare_{R_R,B0_B0,B1_B1}.{json,csv}` | repeatability results (§4) |
| `analysis/f02_v16/repeat/{R,B0,B1}/worker_result.json`, `logits.npy` | repeat worker metadata + full logits |
| `analysis/f02_v16/repeat/primary_logits_sha256.json` | array SHA-256 of the four primary logs |
| `analysis/f02_v16/indep/trajectory_hashes.json` | expected sequence/prefix hashes + lengths for all 4 slots |
| `analysis/f02_v16/indep/<slot>/{R,B1}/{worker_result.json,logits.npy}`, `compare_R_B1.{json,csv}`, `logits_sha256.json` | independent trajectory runs and comparisons |
| `analysis/f02_v16/indep/indep_summary.json` | aggregate independent validation (§6) |
| `state-v16/queue/logs/f02_*.log` | v16q job logs (all F02 jobs at priority 950) |
| lead-owned: `analysis/f02_v16/compare_*.{json,csv}`, `top1_tie_audit.json` (v2) | primary comparisons and tie audit (read-only, not modified by F02) |

### Run notes

- GPU jobs (v16q, priority 950): `f02_diag_step27_capture` (66 s), `f02_repeat_R` (292 s), `f02_repeat_B0` (217 s), `f02_repeat_B1` (221 s), `f02_indep_B_p185_c1_R` (111 s), `f02_indep_B_p185_c1_B1`, `f02_indep_B_p042_c0_R` (418 s), `f02_indep_B_p042_c0_B1`, `f02_indep_B_p090_c0_R` (437 s), `f02_indep_B_p090_c0_B1`, `f02_diag_728_capture` (73 s), `f02_diag_intervention` (exit 1: compare-slice bug after successful injection), `f02_diag_intervention_full` (exit 1 same bug after successful injection); the three optional `f02_indep_*_B0` jobs exited 2 in 0.064-0.065 s at 11:19:59Z (invalid `--arm B0`; see addendum). All queue logs in `state-v16/queue/logs/`.
- All CPU analysis scripts and JSON/CSV producers are in `analysis/f02_v16/{diag_step27,repeat,indep}/`.
- No lead-owned compare JSON/CSV or E/D file was modified. The only files written outside `analysis/f02_v16/{diag_step27,repeat,indep}/` is this report.

## Addendum — 2026-12-27T11:21Z — optional B0 independent arms NOT MEASURED (invalid-arm launch)

After the main report, the three optional supplemental `f02_indep_*_B0` jobs (priority 850, queued by the lead) were launched and all exited **2 after ~0.065 s** with:
`forced_replay_worker.py: error: argument --arm: invalid choice: 'B0' (choose from 'A', 'R', 'B')`.
The worker's B0 arm is named `B`; the wrapper passed `B0`. Jobs finished 2026-12-27T11:19:59Z: `state-v16/queue/done/f02_indep_B_p185_c1_B0.json`, `..._B_p042_c0_B0.json`, `..._B_p090_c0_B0.json`; logs `state-v16/queue/logs/f02_indep_*_B0.log`. No logits or `worker_result.json` were produced.

These optional B0 independent arms are therefore **NOT MEASURED / unresolved** and were **not rerun** (per lead instruction). The required independent validation — R_exact vs B1 on B_p185_c1, B_p042_c0, B_p090_c0 (29,245 steps) — is complete and unchanged: bit-identical (top1 1.0, top5 1.0, relative L2 max 0.0, max_abs 0.0, no first divergence; per-slot logits SHA-256 equal). The summary field `indep_B0_status` in `analysis/f02_v16/diag_step27/v16_f02_summary.json` (and `B0_supplemental_status` in `indep/indep_summary.json`) was updated accordingly.
