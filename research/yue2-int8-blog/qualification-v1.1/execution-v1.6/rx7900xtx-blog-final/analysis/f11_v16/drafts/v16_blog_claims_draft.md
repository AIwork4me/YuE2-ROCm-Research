# BLOG_CLAIMS — v1.6 public claim ledger (F11 DRAFT, pre-F04–F07)

**Status: DRAFT — not a snapshot, not a final audit, not a final acceptance.** Assembles the completed v1.6 evidence (F01/F02/F03/F08/F10/F11 figures) plus the inherited v1.5 native-PER baseline. F04 (VAE), F05 (ASR), F06 (native anomaly), F07 (R/B ablation), F09/F12 are **not delivered**; those rows are explicitly `PENDING` placeholders and carry no number.

- **Campaign:** `YUE2-INT8-1.6-RX7900XTX-BLOG-FINAL`
- **Branch / base:** `validation/yue2-int8-v16-blog-final` / `452b5c3ce5d098576ff98f460c84f54272be03f5` (PR #57 head)
- **Evidence root (F):** `/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final`
- **Baseline (E):** `execution-v1.5/rx7900xtx-final-qualification`; **history (D):** `execution-v1.4/rx7900xtx-wsl2-int8-only` (read only)
- **Provisional gate source:** `F/MISSION_STATUS.json` (`schema yue2-v16-mission-status/2`, `as_of_utc 2026-12-27T05:41:36Z`, `provisional: true`). No v1.6 FINAL_ACCEPTANCE exists; `F/FINAL_ACCEPTANCE.json` is the v1.5 baseline (`yue2-v15-final-acceptance/1`).
- **Draft cutoff:** 2026-12-27 ~06:30Z (14:30 CST); live queue state is not a result.
- **Companion files:** `v16_final_report_zh_draft.md`, `v16_technical_report_en_draft.md`, `v16_reproduce_draft.md`, `v16_limitations_draft.md`, `v16_author_review_draft.md`, `v16_pending_inputs.md` (the authoritative pending-input list).

## 0. Status vocabulary and usage rule

| status | meaning | may enter a public claim? |
|---|---|---|
| **VERIFIED** | directly recomputed from raw records/source in this campaign; no unresolved scope caveat beyond the stated wording | yes — exact stated wording |
| **VERIFIED_WITH_SCOPE** | supported only inside the stated scope; the qualifier must travel with the number | yes — only with its scope qualifier |
| **PROVISIONAL** | gate/status reading from `MISSION_STATUS.json` as of 05:41:36Z, not a final acceptance | state as provisional only |
| **PENDING** | F04/F05/F06/F07 or final F09/F12 evidence not delivered at draft cut | **no** — placeholder only, never a number |
| **FAILED** | tested against a frozen threshold and missed | no affirmative claim; disclose as negative finding |
| **CANCELLED_BY_USER** | Q3O: user cancelled the workstream (insufficient VRAM), 0/384, no zero-fill, no further work | no affirmative claim; disclose scope cancellation |
| **SUPERSEDED** | a v1.5 sentence replaced by v1.6 evidence (kept only for history) | no — use the superseding V16 claim |

Rules: a tolerance pass is not "lossless"; a replay count is not a runtime label; a corrected reference result does not erase the inherited FAIL; an oracle-exact candidate is not production; **no candidate passes both reference semantics and no blanket INT8 numerical PASS is declared**; four metrics only (never five-metric WildSongBench); Q3O is `CANCELLED_BY_USER` / `in_scope=false` / 0/384. Every number in a final blog sentence must carry a claim ID from §1; a number without an ID is a documentation bug. Rows marked `PENDING` must stay `[[PENDING-...]]` until the named report exists.

## 1. Claim ledger (v1.6)

### 1.1 Campaign scope, provenance, invariants

| ID | claim (public wording) | status | n | source → recompute | scope / caveat |
|---|---|---|---:|---|---|
| V16-SCOPE-01 | v1.6 scope is four formal metrics only — PER, SongBench, MuQ-MuLan, AllMusicCaps; candidate denominator 384×4=1536, selected 192×4=768; Q3O=0/384 `CANCELLED_BY_USER`, `in_scope=false`. | VERIFIED (scope definition) | 384 / 192 | `PREREGISTRATION_V16.json::scope`; `MISSION_STATUS.json::q3o`; `WSB_STATISTICS.json::counts` | never say "five-metric WildSongBench", 1920/960, or any Q3O mean |
| V16-SCOPE-02 | Campaign identity: `YUE2-INT8-1.6-RX7900XTX-BLOG-FINAL`; branch `validation/yue2-int8-v16-blog-final`; base `452b5c3ce5d098576ff98f460c84f54272be03f5`; one RX 7900 XTX, one WSL2 host, one ROCm 10.1.0 stack. | VERIFIED | 1 campaign | `MISSION.md`; `PREREGISTRATION_V16.json`; `HARDWARE_SNAPSHOT.json` | single-machine, single-campaign; no cross-GPU replication |
| V16-SCOPE-03 | The six core F v1.6 baseline ledgers are byte-identical to their v1.5 E copies: `candidate_scores_B.csv` (58b7a00c…), `generation_runs_B.jsonl` (5d2bfb54…), `selected_192_B.csv` (4a45a029…), `asr_repeats_native_B.jsonl` (51c00f91…), `metric_results_B.jsonl` (f466504b…), `WSB_STATISTICS.json` (55cfa468…). No v1.6 full-song generation is recorded; the 384 B0 candidates, native-PER four-metric values and RTF rows are inherited and re-verified. | VERIFIED_WITH_SCOPE | 6 files sha256; 384 candidates | F↔E sha256 equality check at draft time; `V16_F10_REPORT.md` §1 | NOT a new v1.6 generation; no B1/B2 384-song outputs; no quality attribution to B1/B2 |
| V16-SCOPE-04 | Coverage: 384 candidate rows (192 prompts ×2 candidates; 94 zh / 98 en), 1,536 native ASR repeats, 1,536 candidate metric values, 192 selected, 768 selected metric values, 0 Q3O rows. | VERIFIED | 384 / 1536 / 192 / 768 | `WSB_STATISTICS.json::counts`; `analysis/f10_v16/INDEPENDENT_RECOMPUTE_V16.json` | coverage only; does not assert completeness of 5 metrics |
| V16-SCOPE-05 | v1.6 inherits the frozen thresholds verbatim: `kernel_tolerance.json` sha256 c5624b49… and `vae_tolerance.json` sha256 87a29db3…; none relaxed. | VERIFIED | 2 threshold files | `PREREGISTRATION_V16.json::inheritance`; `ENVIRONMENT_LOCK.json::thresholds` | any changed threshold would void the comparison; none was changed |
| V16-SCOPE-06 | No same-machine BF16 arm, no new listening study, no new demo, no WMDD shared memory counted as dedicated VRAM. | VERIFIED_WITH_SCOPE | — | `PREREGISTRATION_V16.json`; `MISSION.md` | no INT8-vs-BF16 speed, quality or non-inferiority claim |
| V16-SCOPE-07 | Q3O remains `CANCELLED_BY_USER` (user decision due to insufficient VRAM; evidence archived, no zero-fill, no further Q3O work). | CANCELLED_BY_USER | 0/384 | `MISSION_STATUS.json::q3o`; v1.5 `FINAL_ACCEPTANCE.json::user_cancellation` | retain historical status; do not call Q3O pending or a future deliverable |

### 1.2 Environment and baseline integrity

| ID | claim (public wording) | status | n | source → recompute | scope / caveat |
|---|---|---|---:|---|---|
| V16-ENV-01 | Device: AMD Radeon RX 7900 XTX, gfx1100, 48 CU, 25,728,102,400 B (23.96 GiB) VRAM; Windows 11 Pro + WSL2 Ubuntu 24.04; `/dev/dxg` only, no `/dev/kfd`. | VERIFIED | 1 device | `HARDWARE_SNAPSHOT.json` | hardware snapshot at 2026-12-27T03:59:05Z |
| V16-ENV-02 | Runtime identity: ROCm 10.1.0, HIP 7.16.26385, torch 2.14.0+rocm10.1.0, torchaudio 2.11.0.3+rocm10.1.0, Triton 3.8.0+git669b31ac.rocm10.1.0, Python 3.12.3; native vLLM 0.36.0+rocm101 (Python 3.14). | VERIFIED | 1 lock | `ENVIRONMENT_LOCK.json` | `ENVIRONMENT_LOCK` says it is an identity record, not a fresh v1.6 8/8 check; v1.5 8/8 recheck is inherited. Do not claim a new v1.6 8/8 run |
| V16-ENV-03 | F00 baseline integrity: v1.6 baseline copy of E plus the frozen F00 artifacts; stage-0 `BASELINE_INTEGRITY` provisional PASS. | PROVISIONAL | — | `MISSION_STATUS.json`; `BASELINE_MANIFEST.json`; `RECOVERY_CHECKPOINT.json` | final F09/F12 audit still required |

### 1.3 F01 — B1 execution, independent R_oracle, reference discrepancy

| ID | claim (public wording) | status | n | source → recompute | scope / caveat |
|---|---|---|---:|---|---|
| V16-F01-01 | B1 was actually compiled, loaded, dispatched and replayed on the RX 7900 XTX (gfx1100): clean source f4036ff9…, `.so` 6f0f6a47…, device code bfa419f8…; audit build 72145cf4… / a0eb519f… / d6effd9f…; B0 extension absent from `/proc/self/maps`; B1 extension loaded; no monkeypatch. | VERIFIED | 1 build ×2 variants | `V16_F01_B1_RESULTS.md` §1; `analysis/f01_v16/B1_BUILD_MANIFEST.json`; `B1_ISA_VERIFICATION.json` | only B1 was tested; not adopted |
| V16-F01-02 | Device-side execution counters over 9,434 graph steps after prefill: quant blocks 24,000,096 = 2,544×9,434; quant launches 1,028,306 = 109×9,434; GEMV blocks 317,586,176; GEMV launches 1,556,610 = 165×9,434. All match program-derived expectations exactly. | VERIFIED | 9,434 steps; 1,028,306 quant launches; 1,556,610 GEMV launches | `V16_F01_B1_RESULTS.md` §1; `analysis/f01_v16/forced_replay/B1_audit/worker_result.json` | device audit counters prove actual B1 dispatch; not hardware performance counters |
| V16-F01-03 | Static gfx1100 ISA: 16 `v_dot4_i32_i8` instructions per GEMV kernel; both quant and GEMV kernels present. Dynamic per-instruction DOT4 count NOT measured; not WMMA. | VERIFIED | 16 static instructions | `V16_F01_B1_RESULTS.md` §1; `B1_ISA_VERIFICATION.json` | static only; no WMMA claim |
| V16-F01-04 | B1 equals R_exact-as-implemented on all 6,164,480 captured codes (2,310 calls): 0 mismatches, agreement 1.0, scale diff 0, dequant rel L2 0; 165/165 modules GEMV same-quant exact 1.0; 126-case synthetic matrix 403,968/403,968 codes equal; full 9,435-step forced replay top1 1.0, top5 1.0, relative L2 0, max abs 0, no divergence. | VERIFIED | 6,164,480 codes; 403,968 codes; 9,435 steps | `V16_F01_B1_RESULTS.md` §2–5; `B1_QUANT_VERIFY.json`, `B1_GEMV_VERIFY.json`, `B1_SYNTHETIC_MATRIX_VERIFY.json` | match is to R_exact **as implemented**, which is not the single-RNE oracle contract; not an oracle PASS |
| V16-F01-05 | Independent R_oracle (exact integer Sylvester–Hadamard, exact dyadic arithmetic, true single RNE, correctly-rounded fp32 scale) was validated: float64 Hadamard sum equals exact rational sum on 6,164,480/6,164,480 values; bf16 decode 100%; 18,210 exact float32 half-ties with 0 RNE violations; 651 legacy-reciprocal counterfactual mismatches reproduced. | VERIFIED | 6,164,480 values; 48,160 blocks | `V16_F01_REFERENCE_REPORT.md` §3; `analysis/f01_ref_v16/r_oracle.py`, `selftest_oracle.py` | CPU-only; never calls HIP/torch; independent implementation |
| V16-F01-06 | R_oracle vs R_exact-as-implemented on the 2,310-call capture: 64 rotated bf16 values differ → 25 code mismatches (agreement 0.9999959445, max diff 1) in 10 calls / 10 blocks; 1 scale block; scale max rel 5.3476e-3 (FAIL ≤1e-6); dequant rel L2 max 7.6851e-4 (FAIL ≤1e-4). R_oracle vs B0 and B1 are the same 25 codes (B1 == B0 on this capture). | FAILED (scale, dequant) | 25 / 6,164,480 codes | `V16_F01_REFERENCE_REPORT.md` §4; `analysis/f01_ref_v16/results/oracle_vs_exact_2310_full_summary.json` | root cause: torch float64→float32→bfloat16 double rounding in R_exact; thresholds unchanged |
| V16-F01-07 | Extended 4-request capture (9,240 calls; 24,657,920 codes; 192,640 blocks): R_oracle vs R_exact 143 code diffs (agreement 0.9999942006, max diff 1), 310 rotated values, 3 scale blocks, scale max rel 7.51879e-3, dequant rel L2 max 2.21836e-3; R_oracle vs B0 144; R_oracle vs B1 143; R_exact vs B1 0; R_exact vs B0 1. | FAILED (scale, dequant) | 143 / 24,657,920 codes | `V16_F01_REFERENCE_EXTENDED.md` §2, §4; `analysis/f01_ref_v16/results/extended_capture_results.json` | same double-rounding class; not a new independent failure mode |
| V16-F01-08 | The v1.5 1/24,657,920 residual is localized: B_p031_c0 zh_short, step 3 (abc), seq 577, layer 13, module 13.down, K=6144, block-in-call 8, channel 126, flat 1150 (global 1,539,198); R_exact code 70 → B0 code 71; R_oracle and B1 code 70. B1 eliminates the residual: R_exact vs B1 = 0/24,657,920. The trigger is the fp32 butterfly landing exactly on a bf16 midpoint (exact 0.1342773360584033 is 7.69e-9 below 0.13427734375). Immediate GEMV effect: 199/2048 outputs differ (max abs 3.042e-4, rel L2 1.684e-4). | VERIFIED | 1 of 24,657,920 codes | `V16_F01_REFERENCE_EXTENDED.md` §3, §5 | propagation measured to immediate module output only; whether logits change = not measured |
| V16-F01-09 | 126-case synthetic matrix (403,968 codes / 3,156 blocks): R_oracle vs R_exact 2 code mismatches (agreement 0.9999950491, max diff 1), scale 0, dequant rel L2 max 5.8045e-4 (FAIL); 638 exact float32 half-ties, 0 RNE violations; 124/126 cases pass all four measured thresholds. | FAILED (dequant) | 126 cases; 403,968 codes | `V16_F01_REFERENCE_REPORT.md` §5.2; `matrix_summary.json`, `matrix_mismatch_details.json` | random_stress only; same double-rounding mechanism |
| V16-F01-10 | **No blanket INT8 numerical qualification PASS**: no candidate passes both R_exact and R_oracle; thresholds unchanged; provisional gate `INT8_ACTIVATION_NUMERICS=FAIL_UNRESOLVED_REFERENCE_INCONSISTENCY`. B0 production retained. | FAILED (gate) | — | `MISSION_STATUS.json`; V16-F01-06/07; V16-F03-02 | must never write "numerics PASS", "lossless", "non-inferior" |

### 1.4 F02 — first divergence, tie correction, repeatability, independent trajectories

| ID | claim (public wording) | status | n | source → recompute | scope / caveat |
|---|---|---|---:|---|---|
| V16-F02-01 | First nonzero logit difference R_exact vs B0 is at step 27 and localized to layer-26 `down_proj` quant call 2938 (step 27, ord 104): block 24 channel 11 amax 2.28125 (R/B1) vs 2.265625 (B0/oracle); scale 0.01796259917318821 → 0.017839567735791206 (0.6897% rel); 53/128 codes in that block change; exact Hadamard sum −2.2734374160063453 is 8.4e-8 above the bf16 midpoint −2.2734375; R_exact double-rounds to −2.28125 while B0/oracle get −2.265625. The trigger is NOT the fp32 butterfly. | VERIFIED | step 27; 1 call / 1 block / 53 codes | `V16_F02_DIVERGENCE_REPORT.md` §5.2–5.3; `analysis/f02_v16/diag_step27/trigger_detail.json` | one capture; simulation reproduces captured codes/scales exactly |
| V16-F02-02 | Causal substitution: replacing only the step-27 `26.down` quant output on B0 with R_exact values restores bit-identical R logits for rows 0..33; a second independent trigger appears at step 34. Both intervention jobs exited 1 after a successful injection because of a post-run chunk-slice comparison bug; logits arrays are intact and numbers were recovered offline (`result_recovered.json`). | VERIFIED_WITH_SCOPE | rows 0..33 restored; 9,435-step recovery | `V16_F02_DIVERGENCE_REPORT.md` §5.4; `intervene_B0_fixR_full/result_recovered.json` | injection succeeded before exit 1; fixed path was not rerun; reverse direction not run; trigger 34 not localized |
| V16-F02-03 | Tie correction (strict canonical `np.argmax`): R_exact vs B0 top1 agreement 0.9774244833 (213/9,435 mismatches), first strict mismatch at step 728; legacy `top_rows`/argpartition value 0.9617382088 (361 mismatches, "first 210") is a tie-ordering artefact. 105 strict mismatches have equal max values; tie-aware agreement 0.9885533 (still <0.99); top1 max value equal 5,601/9,435. At step 210 both strict argmax = 91 (22.0 tie with 96750). | VERIFIED | 9,435 steps; 213 strict mismatches; 105 tie mismatches | `V16_F02_DIVERGENCE_REPORT.md` §3, §5.6; `analysis/f02_v16/diag_step27/tie_audit_verify.json` | strict numbers are the gate reading; 210/0.961738 only as historical top_rows value |
| V16-F02-04 | Repeatability is exact: independent new processes for R_exact, B0 and B1 reproduce their primary full-9435-step logits arrays bit-identically (same SHA-256; max abs diff 0; top1 1.0; top5 1.0); step-time medians differ ≤0.4%. Array SHA: R and B1 `603dc0f8…c9d1dc`, B0 `bccde300…31607f`. | VERIFIED | 3 arms ×9,435 steps | `V16_F02_DIVERGENCE_REPORT.md` §4; `analysis/f02_v16/repeat/repeat_summary.json` | exact for this one sequence/config; not a claim about all seeds |
| V16-F02-05 | Independent validation trajectories (predeclared): B_p185_c1 3,564 steps, B_p042_c0 12,583, B_p090_c0 13,098 = 29,245 steps; R_exact vs B1 top1 1.0, top5 1.0, relative L2 max 0.0, max abs 0.0, no divergence; logits array SHA-256 equal per slot. | VERIFIED (R vs B1 only) | 29,245 steps; 3 slots | `V16_F02_DIVERGENCE_REPORT.md` §6; `analysis/f02_v16/indep/indep_summary.json` | B0 independent arms were queued later (priority 850) and were NOT part of this report; no B0 independent claim |
| V16-F02-06 | Alternative explanations explicitly ruled out: fp32 butterfly arithmetic error (oracle agrees with B0); attention numeric difference; graph-vs-eager difference (eager logits bit-identical to graph logits for all 3 arms, steps 0..30); measurement/hook perturbation; single smooth cumulative drift. Reference inconsistency (R_exact implementation vs its single-RNE contract) is confirmed. | VERIFIED | 20 captured tensors ×28 layers ×31 steps; 3,270 quant calls | `V16_F02_DIVERGENCE_REPORT.md` §5.5; `diag_compare.json` | diag capture scope steps 0..30 plus 726..730; not the full per-layer trajectory |

### 1.5 F03 — B2 single-RNE candidate and production decision

| ID | claim (public wording) | status | n | source → recompute | scope / caveat |
|---|---|---|---:|---|---|
| V16-F03-01 | B2 (true single-RNE float64→bfloat16 quantization, distinct extension) is exact against R_oracle: 0 code mismatches / 0 scale diff / 0 dequant diff / 0 rotated-bf16 diff on 6,164,480 captured values (2,310 calls), 0 code diff on the 126-case synthetic matrix (403,968 codes), all four activation thresholds PASS. | VERIFIED (vs R_oracle) | 6,164,480 codes; 403,968 codes | `V16_F03_B2_REPORT.md` §3–4; `analysis/f03_v16/B2_QUANT_VERIFY.json` | ONLY against R_oracle; fails R_exact; not adopted |
| V16-F03-02 | B2 FAILS R_exact: 25 code mismatches / 10 calls, scale max rel 0.0053191464, dequant rel L2 max 0.0007684970 (same discrepancy set as R_oracle vs R_exact). B2 9,435-step forced replay vs R_exact FAILS: top1 0.9730789613, relative L2 max 0.06131890, first nonzero diff step 4, first top1 mismatch step 258, 254 mismatches, greedy sequence changed. | FAILED | 25 codes; 9,435 steps | `V16_F03_B2_REPORT.md` §3, §5; `B2_REPLAY_VS_REXACT.json` | no B2 independent trajectories/repeatability; no B2 extended capture (both not done) |
| V16-F03-03 | B2 performance: no measurable regression. Interleaved CUDA-event medians K=2048 B0 5.888 / B1 5.906 / B2 5.815 µs; K=6144 B0 5.950 / B1 5.998 / B2 5.634 µs; AR step median B2 0.0192105 s vs B1 0.0192085 s; launch-overhead dominated. | VERIFIED_WITH_SCOPE | 45 rounds ×100-launch batches; 2 K | `V16_F03_B2_REPORT.md` §6; `B2_MICROBENCH_INTERLEAVED.json` | microbenchmark only; no end-to-end 384-song B2 timing |
| V16-F03-04 | **Decision: NOT ADOPTED; B0 production kept.** No candidate passes both reference semantics; adopting B2 would require a new full 384-candidate generation plus all four metrics (F09 rule). | VERIFIED (decision) | — | `V16_F03_B2_REPORT.md` §7; `MISSION_STATUS.json::notes` | recommendation, not an F09 production change |

### 1.6 F08 — HIP Graph accounting (warmup-excluded headline)

| ID | claim (public wording) | status | n | source → recompute | scope / caveat |
|---|---|---|---:|---|---|
| V16-F08-01 | Warmup-excluded graph headline: **18 requests, 42,547 AR replays** (9,687 abc + 50 transition + 32,810 semantic), **1,152 NAR velocity replays**. Warmup-inclusive (label as such): 19 requests, 43,701 AR, 1,216 NAR. The 19-request instrumented set includes exactly one `f02_warmup` request (1,154 AR, 64 NAR, 5 topk, 1 capture). | VERIFIED (inherited hook-level evidence, independently recomputed) | 18 vs 19 requests; 42,547 vs 43,701 AR; 1,152 vs 1,216 NAR | `V16_F08_GRAPH_REPORT.md`; `analysis/f08_v16/GRAPH_RECOMPUTE_V16.json` | never present warmup-inclusive 19/43,701/1,216 as formal requests |
| V16-F08-02 | Per-request accounting: 19/19 rows reconciliation_ok=true; sum(observed)=sum(expected)=43,701 AR; request_end counts equal raw events for AR/NAR/topk (0 mismatches); topk 51/51 on `fused_small_k`; AR captures 8, NAR 9, recaptures 0, evictions 15; cache acquire 8 miss +9 capture +21 hit; `ar_path=step_graph` 19/19; 0 eager fallback. | VERIFIED | 19 requests; 45,284 events | `V16_F08_GRAPH_REPORT.md`; `GRAPH_REPLAY_EVENTS.jsonl` sha256 fd94fa63… | hook-level counts, not hardware/kernel traces |
| V16-F08-03 | The graph evidence is a source-level in-worker hook (digest c090b684…, worker pid 567494), not a device-side hardware counter or rocprof trace; no dynamic per-instruction DOT4 count; the inherited v1.5 instrumented worker is applicable only because no production path change was adopted (B0 kept). | VERIFIED_WITH_SCOPE | 1 hook digest | `V16_F08_GRAPH_REPORT.md` §Limits | if a production change is adopted, §F08 must be rerun; static ISA only |

### 1.7 F10 — metric-data repair, RTF cohorts, second independent CPU validator

| ID | claim (public wording) | status | n | source → recompute | scope / caveat |
|---|---|---|---:|---|---|
| V16-F10-01 | `winner_changes.csv` REPAIRED at the generating-script level: 189/192 prompt rows had wrong fallback PER cells (96 c0 cells + 93 c1 cells); 3 genuine fallback PER ties explain why 189 not 192. All 384 fallback PER cells (from `D/candidate_scores_B.csv`, byte-identical copy in F) and all 384 native PER cells (from F `candidate_scores_B.csv`) now equal source strings. | VERIFIED | 192 rows; 384+384 cells; 189 changed | `V16_F10_REPORT.md` §2–3; `analysis/f10_v16/winner_changes_field_diff.csv` | only the two fallback PER columns changed; winners/flips were already correct and re-derived |
| V16-F10-02 | 55 fallback→native winner flips unchanged (0 added/removed/reassigned); 55 flips = 55 out + 55 in = **110 selected-slot identifiers** (symmetric difference); intersection 137, union 247. p105 check: fallback c0 = 6.354988399071925, c1 = 0.9891724671307038 (exact). | VERIFIED | 55 flips; 110 slot ids; 192 rows | `V16_F10_REPORT.md` §3; `winner_flips_v16.csv`; `winner_changes_repair_audit.json` | do not say "110 flips"; 110 is the symmetric-difference slot-id count |
| V16-F10-03 | `RTF_FULL_384.csv` rebuilt from raw `generation_runs_B.jsonl`: all-384 weighted RTF **0.938151952953704** (matches target 0.93815195), mean 0.921263719, P50 0.910882105, P95 1.106165932, RTF<1 308/384. Cohorts: v14-fallback selected n=192 weighted **0.9312214195494926**, RTF<1 160/192; v15-native selected n=192 weighted **0.9274021938873768**, P50 0.904756406, P95 1.061446744, RTF<1 164/192; v16-final = v15-native (derived, not hardcoded). | VERIFIED | 384 rows; 4 cohorts | `V16_F10_REPORT.md` §4; `analysis/f10_v16/RTF_COHORTS.json`; `scripts/v16_f10_rtf_recompute.py` | all-384 is a census of the inherited generation ledger; not a new timing run |
| V16-F10-04 | The 0.93122142→0.92740219 weighted-RTF change is a **cohort composition change** caused by 55 evaluator-driven winner flips; it is NOT a timing measurement or speed gain (same `client_wall_s` generation ledger). | VERIFIED | 55 flips | `V16_F10_REPORT.md` §4, C5 | never present as speed-up |
| V16-F10-05 | Second independent pure-Python CPU validator: **PASS — 100 checks, 0 errors**; automated regression tests **27/27 PASS**; includes c0 win, c1 win, PER tie, tie-break and fixture recomputes. | VERIFIED | 100 checks; 27 tests | `analysis/f10_v16/INDEPENDENT_RECOMPUTE_V16.json`; `tests/test_v16_f10_metrics.py` | CPU-only; no GPU evidence |
| V16-F10-06 | RTF formula (unchanged): audio_seconds=frames/48000; rtf=client_wall_s/audio_seconds; weighted=sum(client_wall_s)/sum(audio_seconds); P50/P95 = numpy linear interpolation (type 7); RTF<1 from raw unrounded rtf. 3 explicit cohort flags replace the ambiguous v1.5 `selected` column (removed); 20 columns total, row order preserved. | VERIFIED | 384 rows; 20 columns | `V16_F10_REPORT.md` §4; `RTF_FULL_384.csv` | offline request-to-response RTF, not streaming/TTFA |
| V16-F10-07 | v1.5 named textual corrections (C1–C8) are required with every downstream use: VAE denominators (decode 3.54% audio / 3.77% client wall / decode+write 3.84% client wall, not 3.84% audio); 14.83× is same-VAE fixed-latent steady-state, not an independent decoder; graph 19 includes 1 warmup; native PER ≠ fallback PER; winner list change ≠ speed gain; historical FAIL/CANCELLED statuses retained; formal vs diagnostic separation; tie correction. | VERIFIED (text corrections) | — | `V16_F10_REPORT.md` §7; `analysis/f10_v16/CORRECTIONS_V16.json` | use the denominator with the number |

### 1.8 Inherited v1.5 native-PER four-metric baseline (retained in v1.6; NOT re-generated)

| ID | claim (public wording) | status | n | source → recompute | scope / caveat |
|---|---|---|---:|---|---|
| V16-WSB-01 | All-384 (n=384, native-vLLM PER): micro PER **17.755349%** (55,081/310,222); mean SongBench **6.709830**; mean MuQ-MuLan **0.501164**; mean AllMusicCaps **0.405755**; Q3O null/0. | VERIFIED (inherited v1.5 dataset; v1.6 recompute) | n=384 | `WSB_STATISTICS.json::aggregates.all_384`; `candidate_scores_B.csv`; `metric_results_B.jsonl`; `V16_F10_REPORT.md` §5 | all-384 PER includes retained truncation loops (max 1339.6%); not a quality estimate |
| V16-WSB-02 | Selected-192 (n=192, native-PER four-metric selection): micro PER **8.410751%** (13,046/155,111); mean SongBench **6.720979**; mean MuQ-MuLan **0.503760**; mean AllMusicCaps **0.409897**; Q3O null/0. | VERIFIED (inherited v1.5 dataset; v1.6 recompute) | n=192 | `WSB_STATISTICS.json::aggregates.selected_192`; `selected_192_B.csv` | descriptive, one campaign; four-metric selection only; no BF16 comparison |
| V16-WSB-03 | Bootstrap 20,000 resamples, prompt unit, language-stratified, seed 74074, two-sided 95% percentile CI: all-384 PER [11.550348, 26.787221], SB [6.663082, 6.753326], MuLan [0.487813, 0.514299], AMC [0.385694, 0.426166]; selected-192 PER [6.906316, 10.120847], SB [6.669672, 6.769483], MuLan [0.490327, 0.517345], AMC [0.388748, 0.431144]. | VERIFIED | 20,000 resamples | `WSB_BOOTSTRAP_CI.csv`; `bootstrap_rows.json` | interval for this dataset only; not a significance test |
| V16-WSB-04 | Dataset diagnostics (native): 8 candidates 4/4-truncated (32 repeats), 4 candidates empty (16 repeats), 3 candidates PER>100% (max B_p135_c0 1339.6%), 2 selected candidates 4/4-truncated (B_p103_c0, B_p139_c1); generation: 376/384 ABC and 378/384 semantic natural EOS, 10 candidates hit at least one cap, 2 selected (B_p113_c1, B_p164_c1); all retained unfiltered. | VERIFIED | 384 candidates | `WSB_STATISTICS.json::diagnostics`; `V15-WSB-01..09` (v1.5 baseline) | never say "all 384 EOS/EOS"; anomalies are formal data |
| V16-WSB-05 | Selection rule (unchanged): candidate = min over 4 repeats of (PER, edits, abs(hyp−ref), repeat_index); prompt winner = min over c0/c1 of (PER, edits, abs(hyp−ref), candidate_index); 55 flips vs fallback; 79 vs v1.3; the winner carries all four metrics. | VERIFIED | 384 candidates; 192 winners | `PREREGISTRATION_V16.json` f09.selection; `candidate_scores_B.csv`; `V16_F10_REPORT.md` | four-metric selection only (Q3O missing) |
| V16-WSB-06 | v1.6 four-metric coverage/correctness gates `FOUR_METRIC_COVERAGE`, `WINNER_SELECTION_CORRECTNESS`, `RTF_COHORT_CORRECTNESS` = provisional PASS. | PROVISIONAL | — | `MISSION_STATUS.json` | provisional; F09/F12 audit pending |

### 1.9 F11 figures (draft state)

| ID | claim (public wording) | status | n | source → recompute | scope / caveat |
|---|---|---|---:|---|---|
| V16-F11-01 | 12 F11 figures are required by `PREREGISTRATION_V16.json::f11`; at draft cut **9 exist** (9 PNG/SVG pairs: fig01–fig08 plus fig12, with their chart_data CSV families and 2 plot scripts) and **3 are pending** (fig09–fig11). | PROVISIONAL (draft state) | 9 of 12 figures | `analysis/f11_v16/figures/FIGURES_MANIFEST.json`; `analysis/f11_v16/chart_data/README_*.md` | do not claim 12/12; do not invent fig09–fig11 |
| V16-F11-02 | Figure data sources: fig01–08/12 are derived only from frozen F01/F02/F03/F08/F10 files and the v1.5 native-PER ledger; chart_data READMEs state denominators, n and caveats; a placeholder for figure panels 9–11 remains in the pending list. | VERIFIED | 9 figure families | `analysis/f11_v16/figures/FIGURES_MANIFEST.json` | no new GPU measurement in the figure set |

### 1.10 Pending inputs — NO claim, NO number (must stay placeholders)

| ID | what must be filled | expected source | status |
|---|---|---|---|
| V16-PEND-F04 | Complete VAE pairing/numerics/repeatability/winner stability; gates `VAE_COMPLETE_PAIRING`, `VAE_NUMERICS`, `VAE_REPEATABILITY`, `VAE_WINNER_STABILITY`. | `V16_F04_VAE_REPORT.md` (expected) + `analysis/f04_vae_v16/**` | PENDING |
| V16-PEND-F05 | ASR batch 1/2/4/8 causal experiment + environment isolation; gates `ASR_BATCH_CAUSAL_EXPERIMENT`, `ASR_ENVIRONMENT_ISOLATION`. | `V16_F05_ASR_REPORT.md` (expected) + `analysis/f05_v16/**` | PENDING |
| V16-PEND-F06 | Native vLLM truncation/empty anomaly audit + sensitivity; gate `NATIVE_PER_ANOMALY_AUDIT`. | `V16_F06_NATIVE_REPORT.md` (expected) + `analysis/f06_v16/**` | PENDING |
| V16-PEND-F07 | Expanded R/B HIP fused-quantization ablation; gate `R_B_PERFORMANCE_ABLATION`. | `V16_F07_ABLATION_REPORT.md` (expected) + `analysis/f07_v16/**` | PENDING |
| V16-PEND-F09 | Final gate snapshot, gate counts, final judgements, 12/12 figures, claim audit. | F09 deliverable / `FINAL_ACCEPTANCE` v1.6 (expected) | PENDING |
| V16-PEND-F12 | Publication commit, clean-clone/remote verification. | `REMOTE_VERIFICATION.json` v1.6 (expected), F12 record | PENDING |

Exact fill fields are enumerated in `v16_pending_inputs.md`. No placeholder may be replaced by an estimate, an in-flight log line, or an inherited v1.5 number.

## 2. Claims that MUST NOT be used (v1.6 hard blocklist)

1. **"INT8 numerics PASS / all thresholds pass / lossless / no quality loss / non-inferior to BF16"** — no blanket PASS: `INT8_ACTIVATION_NUMERICS=FAIL_UNRESOLVED_REFERENCE_INCONSISTENCY`; thresholds unchanged (V16-F01-06/07/10).
2. **"B1 or B2 was adopted / B1 is production / production changed"** — B0 production kept; B1/B2 NOT ADOPTED (V16-F03-04).
3. **"B1 is numerically exact / B1 matches the oracle"** — B1 is bit-identical to R_exact-as-implemented but FAILS R_oracle (25 codes, scale 5.3476e-3, dequant 7.6851e-4 on 2310 capture) (V16-F01-04/06).
4. **"B2 passed / B2 is production / B2 fixes the model"** — B2 is exact vs R_oracle but fails R_exact and forced replay vs R_exact; not adopted (V16-F03-01..04).
5. **"The forced replay passed"** without naming the pair — R_exact vs B1 is 1.0/0.0 (bit-identical), B0 vs R_exact remains FAIL 0.977424/0.059733, B2 vs R_exact FAIL 0.973079/0.061319. `INT8_FORCED_REPLAY=PASS_WITH_SCOPE` applies only to R-vs-B1, a non-production candidate.
6. **"R_exact is the single-RNE reference"** — R_exact-as-implemented double-rounds via float32; R_oracle is the independent single-RNE contract; they disagree on 25/6.16M and 143/24.66M codes (V16-F01-05..07).
7. **"The step-27 divergence was caused by the fp32 butterfly"** — 22 is not 27: the step-27 trigger is R_exact double rounding; oracle agrees with B0 at that block (V16-F02-01).
8. **"First top1 divergence is step 210 / top1 0.961738" as current** — those are legacy `top_rows`/argpartition tie-order values; strict canonical `np.argmax` gives first step 728, agreement 0.977424 (213/9,435) (V16-F02-03).
9. **"19 requests / 43,701 AR replays / 1,216 NAR as the headline"** — includes exactly 1 warmup; warmup-excluded headline is 18 / 42,547 AR / 1,152 NAR (V16-F08-01).
10. **"Graph counts are hardware/kernel counters"** — source-level in-worker hook only; no rocprof, no dynamic DOT4 count (V16-F08-03).
11. **"VAE decode is 3.84% of audio"** — 3.54% of audio, 3.77% of client wall; decode+write is 3.84% of client wall (3.60% of audio) (V16-F10-07 C1).
12. **"14.83× independent decoder"** — same Legacy VAE implementation fixed-latent steady-state V0→V1; not an independent decoder, not whole-song/end-to-end, no quality claim (V16-F10-07 C2).
13. **"The RTF cohort change is a speed gain"** — 0.93122142→0.92740219 is evaluator-driven cohort composition; same client_wall_s ledger (V16-F10-04).
14. **"Native PER = fallback PER / evaluator equivalence / quality gain"** or **"vLLM 0.19.1"** — native is vLLM 0.36.0+rocm101; transcripts differ (text exact 4/384; native better 360, worse 17, equal 7); new independent PER protocol (v1.5 baseline).
15. **"Five-metric WildSongBench / 1920 / 960 / any Q3O mean"** — four-metric only; Q3O 0/384 CANCELLED_BY_USER; 1536/1920 and 768/960 FAIL in the v1.5 baseline; do not call Q3O pending.
16. **"All 384 ended EOS/EOS"** — 376/384 ABC, 378/384 semantic; 10 candidates hit a cap; retained unfiltered (V16-WSB-04).
17. **"Pure 24 GB residency" / "WDDM shared is dedicated VRAM"** — 157/384 `peak_memory_mb` > 24,576 MiB (v1.5 baseline); shared spill reported; not a clean 24 GB residency claim.
18. **"INT8 DOT4 is WMMA"** — 16 static `v_dot4_i32_i8` instructions; no WMMA claim; no dynamic DOT4 count (V16-F01-03).
19. **"AMD-endorsed / author-approved / upstream merged"** — review draft only, no endorsement; licences CC BY-NC 4.0 weights; no legal sign-off.
20. **Any number for F04/F05/F06/F07 (VAE completion, ASR batch/env, native anomaly, R/B ablation)** — not delivered at draft cut; placeholders only. Do not convert in-flight logs or partial files into claims.
21. **Conflating F10 counts** — "189" = 189 wrong fallback PER cells on 189/192 rows (96 c0 + 93 c1), NOT 189 flips; "55" = flip prompts; "110" = selected-slot identifiers in symmetric difference (55 out + 55 in), NOT 110 flips (V16-F10-01/02).
22. **"VAE / F06 fixes / F07 results are unchanged"** — no such conclusion is allowed before those reports exist; the only statements allowed are the inherited v1.5 baseline and the v1.6 provisional gate statuses.

## 3. Named textual corrections carried from F10 (required wording)

| ID | wrong wording to kill | correct wording (use this) |
|---|---|---|
| C1 | "VAE decode is 3.84% of audio" | decode 3,067.982410 s / audio 86,728.528 s = **3.54% of audio**; / client wall 81,364.53792 s = **3.77% of client wall**; decode+write 3,124.608480 s = **3.84% of client wall** (3.60% of audio). RTF excl VAE 0.902119; VAE contribution 0.036033. |
| C2 | "14.83× independent decoder" | fixed-latent, GPU-synchronized steady-state V0→V1 timing of the SAME Legacy VAE FP32 implementation (V0 original MIOpen find; V1 MIOPEN_FIND_MODE=FAST): V0 473.47 s → V1 31.92 s over 11 inputs; starts 14.78×/14.89×; combined 14.83×. Not 384 rerun; not whole-song; no quality claim. |
| C3 | "19 requests, 43,701 AR, 1,216 NAR" (as formal) | includes 1 warmup; warmup-excluded **18 requests, 42,547 AR (9,687+50+32,810), 1,152 NAR, topk 46, AR captures 7**; warmup-inclusive label as such. |
| C4 | "native PER = fallback PER" | native-vllm 0.36.0+rocm101 evaluator vs v1.4 transformers fallback: all-384 micro PER 17.755349% vs 37.616932%; selected-192 8.410751% vs 17.406889%; PER exact 7/384; native better 360, worse 17, equal 7. Never pool or substitute. |
| C5 | "winner list change = speed gain" | 55 fallback→native winner flips are evaluator-driven; RTF cohort change 0.93122142→0.92740219 is composition; client_wall_s unchanged. |
| C6 | "all green / statuses laundered" | v1.5 baseline has 11 PASS / 1 PASS_WITH_SCOPE / 5 FAIL / 1 CANCELLED_BY_USER (18 gates); v1.6 provisional has 9 PASS / 1 PASS_WITH_SCOPE / 1 FAIL_UNRESOLVED_REFERENCE_INCONSISTENCY / 6 IN_PROGRESS / 6 PENDING (23 gates); do not erase inherited FAILs; Q3O=CANCELLED_BY_USER. |
| C7 | "formal = diagnostic" | formal = four metrics PER, SongBench, MuQ-MuLan, AllMusicCaps; denominators 384×4=1536 and 192×4=768. Diagnostics (anomaly audit, sensitivity, ablation, fixed-latent VAE timing) are separate. Formal PER is native only; fallback is a historical reference. |
| C8 | "first top1 divergence 210 / 0.961738" | strict canonical np.argmax: 0.9774244833 (213/9,435), first 728. Retain 0.961738 (361/9,435)/210 only as historical `top_rows` value. |

## 4. v1.5 statements now superseded by v1.6 evidence

| v1.5 statement | v1.6 disposition |
|---|---|
| V15-NUM-07: "B1 fp64-butterfly candidate was attempted but never acquired the GPU lock; no B1 number exists" | **SUPERSEDED.** B1 built, executed, 9,435-step replay bit-identical to R_exact; device counters prove dispatch (V16-F01-01..04). |
| V15-NUM-02/04: "corrected reference passes; forced replay FAIL 0.961738 / step 210" | **PARTIALLY SUPERSEDED.** Corrected-reference match was to a double-rounding implementation; R_oracle exposes it (V16-F01-06). Strict tie-corrected top1 0.977424 / step 728; B0 still FAIL (V16-F02-03). |
| V15-NUM-03: "extended 1/24,657,920 detail unmeasured" | **SUPERSEDED.** Localized (B_p031_c0, 13.down, block 8, ch 126) and B1 eliminates it (V16-F01-08). |
| v1.5 `winner_changes.csv` fallback PER cells and single `selected` RTF column | **SUPERSEDED by F10 repair** (V16-F10-01..04); do not quote old numbers. |
| v1.5 gate names `INT8_NUMERICS_PASS`, `FORCED_REPLAY_PASS`, `VAE_NUMERICS_PASS`, etc. (18 gates) | **REPLACED** in the 23-gate v1.6 scheme (`INT8_ACTIVATION_NUMERICS`, `INT8_FORCED_REPLAY`, `VAE_NUMERICS`, ...). Use v1.6 names only when reading `MISSION_STATUS.json`. |
| v1.5 snapshot documents at F root (`FINAL_REPORT_ZH.md`, `TECHNICAL_BRIEF_EN.md`, `BLOG_CLAIMS.md`, ...) | **Still v1.5 content**, kept as baseline style only. Do not cite them as v1.6 evidence. |

## 5. Wording checklist for the final blog files

- Every numeric sentence references a V16 claim ID; unresolved fields stay `[[PENDING-F0x: ...]]` until the matching report exists.
- Headline disclosure order: four-metric scope and Q3O CANCELLED_BY_USER; B0 production kept; no candidate passes both refs; no blanket INT8 numerical PASS; B1 = R_exact bit-identical but fails oracle; B2 oracle-exact but fails R_exact and not adopted; strict tie correction; warmup-excluded graph numbers; F10 data repair; pending F04–F07.
- Do not use inherited v1.5 numbers as if they were new v1.6 measurements; label them `inherited v1.5 native-PER dataset, re-verified in v1.6` when used.
- No sentence may claim AMD or YuE2-author endorsement; the draft is a joint-review candidate, not a publication.

*End of v1.6 claim ledger draft. This file is part of the F11 draft set and must be re-issued after F04–F07/F09/F12 are delivered.*
