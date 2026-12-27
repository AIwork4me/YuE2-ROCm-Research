# V16 F11 — PENDING INPUTS and draft-cut inconsistencies (authoritative list)

**Draft cut:** 2026-12-27 ~21:11Z (2026-12-28 05:11 CST; F04 11:23:23Z, F06 11:28:14Z, F05 verdicts 15:50:00Z, F07 report 21:11:17Z / verdict 21:10:35Z, all integrated). **Status: DRAFT — F04, F05, F06 and F07 delivered and integrated; evidence workstreams complete; F09/F12 lead-pending.**
**Campaign:** `YUE2-INT8-1.6-RX7900XTX-BLOG-FINAL` · **Branch:** `validation/yue2-int8-v16-blog-final` · **Base:** `452b5c3ce5d098576ff98f460c84f54272be03f5`
**Evidence root (F):** `/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final`
**Gate sources:** F04 verdicts from `V16_F04_VAE_REPORT.md` §0; F06 verdict from `F06_V16_VERDICT.json`; F05 gates from `GATE_VERDICTS_F05.json`; F07 gate from `V16_F07_VERDICT.json` (all lead-confirmed); others from `F/MISSION_STATUS.json` (`as_of_utc 2026-12-27T05:41:36Z`, `provisional:true`), which is still a pre-F04/F05/F06/F07 snapshot. No v1.6 FINAL_ACCEPTANCE exists yet. `INT8_PRODUCTION_PERFORMANCE=PASS_WITH_SCOPE` is a draft recommendation pending lead/F09.

This file is the single list of fields that must be filled before the F11 draft set (11 markdown files) becomes the final F11 deliverables. It also records the inconsistencies found at the draft cut. **No pending number in this file is a result.** F04, F05, F06 and F07 are delivered; their former placeholders are recorded as filled in §2–§5; only F09/F12/lead-owned final steps remain pending.

## 0. Placeholder convention (must stay greppable until filled)

- In the drafts, unresolved final fields are written as `[[PENDING-F09/F12: <field>]]`. **All F04/F05/F06/F07 placeholders are filled and retired (see §2–§5); no PENDING-F04/F05/F06/F07 placeholder token remains.**
- A placeholder is a hole, not a number: do not fill it from a partial in-flight file, a log line, an inherited v1.5 value, or an estimate.
- After a report exists, replace the placeholder with the exact number + claim ID (V16-... in `v16_blog_claims_draft.md`) + n + source path/section. Then re-issue this list with the filled values and a hash manifest.
- F04 (V16-F04-01..12), F05 (V16-F05-01..16), F06 (V16-F06-01..14) and F07 (V16-F07-01..16) are delivered and quoted only per their report verdicts. Only F09/F12 remain pending.

## 1. Master placeholder → source map (pending only; F04/F05/F06/F07 rows retired)

| placeholder | exact field needed | read from (expected report) | also require |
|---|---|---|---|
| `[[PENDING-F09/F12: FINAL_ACCEPTANCE]]` | v1.6 gate_status for all 23 gate names, gate counts, final judgements, figure count (12/12), claim audit result | F09/F12 final files in F (expected `FINAL_ACCEPTANCE.json` v1.6) | replace the v1.5 baseline; do not quote it as v1.6 |
| `[[PENDING-F09/F12: PUBLICATION]]` | final commit SHA, manifest hash, PR URL, remote verification counts | F12 record / `REMOTE_VERIFICATION.json` | clean-clone verification after F09/F12 finalization |


### 1.1 F09/F12 companion-doc subfields (draft register — all unresolved)

The three F11 companion drafts (`v16_blog_evidence_freeze_draft.md`, `v16_evidence_index_draft.md`, `v16_release_candidate_draft.md`) use these finer fields. They are **not** new gates; they roll up to `[[PENDING-F09/F12: FINAL_ACCEPTANCE]]` and `[[PENDING-F09/F12: PUBLICATION]]`, and must be filled together from F09/F12 or the lead freeze record. None is a result.

| placeholder | exact field needed | source / validation |
|---|---|---|
| `[[PENDING-F09/F12: FINAL_COMMIT_SHA]]` | final content anchor commit SHA | final git commit / F12 record; clean worktree; clean clone at this SHA |
| `[[PENDING-F09/F12: PR_HEAD_SHA]]` | final PR head SHA | PR record; no force push |
| `[[PENDING-F09/F12: PR_URL]]` | final PR URL | PR record; stacked on branch from PR #57 |
| `[[PENDING-F09/F12: MANIFEST_SHA256]]` | rebuilt manifest digest | `MANIFEST_SHA256.txt` / `PUBLICATION_MANIFEST.json` |
| `[[PENDING-F09/F12: MANIFEST_ENTRY_COUNT]]` | manifest entry count | manifest record; exclusions disclosed |
| `[[PENDING-F09/F12: FIXED_PATH_PREFIX]]` | fixed GitHub blob URL prefix at final commit | final anchor; every evidence link resolves and SHA-256 matches |
| `[[PENDING-F09/F12: REMOTE_VERIFICATION]]` | remote verification receipt | F12 `REMOTE_VERIFICATION.json` |
| `[[PENDING-F09/F12: REMOTE_VERIFICATION_SHA]]` | SHA verified by receipt | remote verification record |
| `[[PENDING-F09/F12: FINAL_FREEZE_DATE]]` | UTC freeze timestamp | lead freeze record; only after all §2 criteria |

## 2. F04 — COMPLETED (2026-12-27T11:23:23Z; all F04 placeholders filled)

**State change:** `F/V16_F04_VAE_REPORT.md` delivered; F04 integrated into all six drafts. **No PENDING-F04 placeholder remains.** Sources: report; `analysis/f04_vae_v16/V16_F04_SUMMARY.json`; `F04_SHA256SUMS.txt`; `VAE_NUMERICS_V16.json`, `VAE_REPEATABILITY_V16.json`, `VAE_TIMING_SUMMARY_V16.json`, `VAE_BOUNDARY_TESTS_V16.json`, `V1_IDENTITY_CHECK.json`, `V16_F04_QUALITY_ANALYSIS.json`; prereg 73fd9446…; addendum1 e45f45ba…; tolerance 87a29db3… (unchanged).

**Gates after F04 (report §0; lead-confirmed):** VAE_COMPLETE_PAIRING **PASS**; VAE_NUMERICS **PASS**; VAE_REPEATABILITY **PASS_WITH_DEVIATION** (V0 two-process 17/51); VAE_WINNER_STABILITY **NOT_CLEAN**; VAE_NUMERICAL_QUALIFICATION **NOT_CLEAN** (numeric PASS but PCM24 0/51 + new anomaly/winner flip; report code `NOT_CLEAN_NUMERIC_PASS_PCM24_RULE_NOT_SATISFIED`).

| former placeholder | filled value (claim) |
|---|---|
| COMPLETE_PAIRING_COUNTS | 24 prompts ×2 candidates ×2 variants = 96/96 arms; 48 real + 3 boundary = 51 inputs; every cell n=48; original 7 complete; reporting groups history_anomaly 13 / representative 11; zh 12 / en 12; 15 genres; length 8/8/8 (V16-F04-01) |
| NUMERIC_THRESHOLDS | 51/51 pass all 8: worst max_abs 1.908e-4, NRMSE 3.502e-6, SNR 109.11 dB, multires 2.415e-6, peak 1.174e-6, rms 4.647e-9, silence 5.378e-7, clip 0; boundary 1023/1024/1025 pass (V16-F04-02) |
| BOUNDARY_REPEATABILITY | boundary all pass, PCM24 eq false (3/3); V1 51/51 two-process ×5 steady; V0 two-process 17/51 only → 34/51 single-process; V1 identity 48/48 (V16-F04-03/04) |
| PCM24_IDENTITY | FP32 bit-equal 0/51; PCM24 bit-equal 0/51; mismatch fraction median 0.651 (0.457–0.742), max LSB24 1600; V1 identity 48/48; FLAC/PCM24 0 mismatch for V1 (V16-F04-03) |
| PAIRED_QUALITY | native mean Δ +0.11 pp, max 5.26, 1/24 flip prompt 12; fallback mean Δ −4.05, 6/24 flips; text changes 27/32; new trunc B_p012_c1 (native), B_p071_c0 (fallback); 4-metric deltas tiny; self noise 0.000 pp (V16-F04-07..10) |
| P105_RCA | V1-c0 fallback 635.50% (4/4 trunc) vs V0 48.18% (0/4); native 28.77% vs 29.47% no flip; fallback PER unstable (19.799 vs 48.18 on same audio) (V16-F04-11) |
| GATES | VAE_COMPLETE_PAIRING PASS; VAE_NUMERICS PASS; VAE_REPEATABILITY PASS_WITH_DEVIATION; VAE_WINNER_STABILITY NOT_CLEAN; VAE_NUMERICAL_QUALIFICATION NOT_CLEAN (V16-F04-12) |
| FORMAL_IMPACT | F04 is a paired validation of 24 prompts; no production change adopted; formal 384 four-metric baseline is unchanged (inherited v1.5 native-PER); no global rerun is demanded by F04 itself |

**Numeric PASS is not a clean VAE qualification** (PCM24 rule not cleanly satisfied). Full F04 claims: `v16_blog_claims_draft.md` §1.6; foreground report text: ZH §3.6 / EN §9. Missing F04-derived evidence: a second V0 process over the remaining 34/51 latents (estimated ~75–90 min; not run), WDDM re-sample (not re-measured), actual per-launch convolution solver names (not traced).

## 3. F05 — COMPLETED (gate verdicts recorded 2026-12-27T15:50:00Z; all F05 placeholders filled)

**State change:** `F/V16_F05_ASR_REPORT.md` delivered; F05 integrated into all six drafts. **ASR_BATCH_CAUSAL_EXPERIMENT = PASS; ASR_ENVIRONMENT_ISOLATION = PASS** (`GATE_VERDICTS_F05.json`, recorded 15:50:00Z). Prereg sha `a47baa46…`, frozen 2026-12-27T04:05:34Z. **No PENDING-F05 placeholder remains.** Sources: report; `analysis/f05_v16/ANALYSIS_SUMMARY.json`; `GATE_VERDICTS_F05.json`; `DEVIATIONS_V16_F05.json`; `stageA8_exploratory_summary.json`; `VALIDATION_DECISION.json`; `tables/*`.

| former placeholder | filled value (claim) |
|---|---|
| BATCH_1_2_4_8 | All inner 1/2/4/8 ran in full v1.4 worker env, no OOM. B1 focus8 8/8 D exact; inner 2/4/8 each change **7/8** slots vs B1 (B_p085_c1 unchanged), mean Δper −1.73/−5.32/−5.03 pp, max abs Δ 32.69/33.17/33.17 pp, 4/5/5 toward H; divergences are near-ties (margins 0–0.5). B8 does NOT reproduce H: h_metric 0/8, h_triple 0/8 on focus8 and p065_orig8; only p065_c1 per+edits=H but hyp 986 vs 999. OUTER1_INNER8==B1 8/8; OUTER4_INNER8==B4 8/8; batch-mode generated_tokens padded (use valid_token_count). (V16-F05-06..09) |
| ENV_ISOLATION | 16 fresh-process single-variable/interaction conditions; **OMP_NUM_THREADS** is sufficient+necessary on B_p065_c1: E0 59.0211% → E_OMP8 51.2476% D_exact; FULL_NO_OMP back to 59.0211%; 5/16 conditions D_exact; FLASH/HF/TRITON/INDUCTOR/MIOPEN/cache/worker/deterministic have no effect; sdpa all; torch threads 12→8; independent holdout8 8/8 D_exact (288.2 s); CPU STFT log-mel mechanism (V16-F05-03..05) |
| GATES | `ASR_BATCH_CAUSAL_EXPERIMENT = PASS`; `ASR_ENVIRONMENT_ISOLATION = PASS` (V16-F05-01) |
| A_I1_full / A_I8_full | A_I1_full COMPLETE **50/50 D_exact** (4281.7 s); pre-registered A_I8_full **NOT_COMPLETED** (timeout; F05-DEV-01) — no claim; A_I8_len_ordered_exploratory **OOM**, no claim (F05-DEV-02); A_I8_len_ordered_robust_exploratory: 50 slots, D_exact 4/50, changed 33/50, anomaly31 h_triple 4/31 → does NOT reproduce H, **EXPLORATORY_DEVIATION** F05-DEV-03 (V16-F05-10..13) |
| limits | Historical W7900D H↔D cause **UNPROVEN**; **no remediation**; OMP screen 1 candidate + holdout8; missing A_I2/A_I4/A_I8 full; no 50-slot batch2/4; single seed/GPU (V16-F05-14..16) |

**Held-out facts:** 31 cross-platform PER differences remain; frozen values unchanged; no full 384×4 re-score; F05 diagnostic only. **A_I8_full is NOT_COMPLETED (timeout), and the robust length-ordered inner8 run is exploratory only (not confirmatory; does NOT reproduce H).** Full F05 claims: `v16_blog_claims_draft.md` §1.8; foreground: ZH §3.8 / EN §12.

## 4. F06 — COMPLETED (2026-12-27T11:28:14Z; all F06 placeholders filled)

**State change:** `F/V16_F06_NATIVE_REPORT.md` delivered; F06 integrated. Machine verdict **`F06_V16_COMPLETE_NO_EVALUATOR_DEFECT`**; `evaluator_engineering_defect_found=false`; `formal_results_rerun_required=false`. **No PENDING-F06 placeholder remains.** Sources: report; `analysis/f06_v16/F06_V16_VERDICT.json`; `F06_V16_FINDINGS.json`; `anomaly_enumeration.json`; `F06_V16_SENSITIVITY_SUMMARY.csv`; `ROOT_CAUSE_MATRIX.csv`; `FROZEN_INPUT_AUDIT.json`; `REPRODUCTION_FROZEN.json`; `SENSITIVITY_*.json`.

| former placeholder | filled value (claim) |
|---|---|
| ANOMALY_ENUMERATION | 8 all-4-truncated slots + 4 empty slots; 32 length / 16 stop repeats; selected 2 truncated (B_p103_c0, B_p139_c1) + 1 empty (B_p120_c0); 384/384 all-4-identical; no partial truncation (V16-F06-02) |
| FROZEN_REPRO | E0 frozen replay 48/48 fields equal (token ids, text, finish_reason, generated_tokens, PER), wall 879.4 s, exact=true (V16-F06-06); inputs 384/384 PASS (V16-F06-03); context sanity (V16-F06-04); loop analysis (V16-F06-05) |
| SENSITIVITY | S1 cap8192 / contextfill: 8/8 still length; trunc8 micro 2.573→4.944→7.068 (V16-F06-07). Seg30 all12 2.1785→0.3040 (10/12 better; 103/110 chunks stop), seg60 0.3260 (V16-F06-08); ctx30 0.4684 (V16-F06-09); S4 repetition-stop trunc8 0.6568 mixed (V16-F06-10); S5 force-language empty4 1.0→0.1753, 4/4 recovered (V16-F06-11). None applied. |
| FORMAL_IMPACT | evaluator engineering defect 0/12; `formal_results_rerun_required=false`; frozen 384×4 native PER record stands; no new evaluator identity; conditional full-rerun costs only (V16-F06-12..13); no rerun performed. |
| GATES | `NATIVE_PER_ANOMALY_AUDIT` = **`F06_V16_COMPLETE_NO_EVALUATOR_DEFECT`**; root causes 8 MODEL_RECOGNITION_LOOP + 4 MODEL_EMPTY_LANGUAGE_NONE; anomalies retained; no cherry-pick (V16-F06-01, V16-F06-12) |

**Held-out facts:** 32 truncated + 16 empty repeats remain in the frozen native PER record; selected cohort includes 2 truncated + 1 empty; the aggregate is not a quality estimate. Sensitivity is exploratory; new evaluator designs require full 384×4 rerun (est. seg30 2.36 h, seg60 1.60 h, force-language 0.87 h, repetition stop 1.05 h, cap8192 1.51 h; none launched; V16-F06-13). F06 claims: `v16_blog_claims_draft.md` §1.7; foreground: ZH §3.7 / EN §11.

## 5. F07 — COMPLETED (report 2026-12-27T21:11:17Z; all F07 placeholders filled)

**State change:** `F/V16_F07_ABLATION_REPORT.md` delivered; `V16_F07_VERDICT.json` created 21:10:35Z; **`R_B_PERFORMANCE_ABLATION = PASS`**. Prereg sha `8aeed0f8…`, slot plan `be147794…`. **No PENDING-F07 placeholder remains.** **Recommended (draft; lead/F09 confirm): `INT8_PRODUCTION_PERFORMANCE = PASS_WITH_SCOPE`** — not plain PASS (natural CI includes 1.0; single host; R_legacy-vs-B only). Sources: report; `V16_F07_VERDICT.json`; `V16_F07_CI.json`; `V16_F07_REPLAY.json`; `V16_F07_DEVIATIONS_AND_INCIDENTS.json`; `V16_F07_PAIRS.csv`; `V16_F07_RAW.jsonl`.

| former placeholder | filled value (claim) |
|---|---|
| SAMPLES | 76 pairs / 152 rows: fixed_1024 20, fixed_2048 20, fixed_4096 12 (each ≥8 prompts; actual 10), natural 24 at 12 prompts; 8 trajectories; 48,888 timed replay steps; 38 sessions; 0 failed attempts, 0 session errors, 0 exclusions. (V16-F07-01) |
| PRIMARY_RESULT | fixed_1024 **1.1632×** CI [1.1305,1.1807] clear; fixed_2048 **1.1817×** [1.1608,1.2225] clear; fixed_4096 **1.2006×** [1.1259,1.3238] clear; **natural 1.0784× [0.9403,1.1999] includes 1.0 → no clear speedup**; overall stratified 1.1164× [1.0190,1.1967] (69/76). Prompt-clustered bootstrap 20k seed 160726; 14.03/15.38/16.71/7.27/10.43% reduction; 76.47/173.86/213.59/358.14/822.06 s saved; medians 1.1793/1.1643/1.1538/1.1268/1.1681. (V16-F07-02..06) |
| SECONDARY | replay 8/8 valid, 48,888 steps: **1.2115×** CI [1.2015,1.2268], 17.46% / 177.9 s; R P50/P95 20.37/26.68 ms vs B 16.74/23.04; instrumented quant 11.804→1.773 ms (6.6567×), GEMV 5.959→5.802 ms (1.0271×); equal-token subset n=40 1.1657×; equal-sequence n=0; tokens_equal 0/76; dispatch 152/152; memory/temp; descriptive RTF. (V16-F07-07..12,16) |
| GATES / deviations | `R_B_PERFORMANCE_ABLATION=PASS`; 0 design/scope deviations, 0 exclusions, no optional stopping; incidents INC-F07-01..05 recorded (launch placeholders; bootstrap cluster fix; sampler gap; R_a_r2 zeros→r3; host disk), 31 jobs=15 failed+15 r2+1 r3. (V16-F07-01/13) |

**Held-out facts:** 152/152 dispatch; 8/8 replay hashes equal; natural CI includes 1.0 → no clear natural-length speedup; quant sub-stage 6.6567× is not end-to-end; fixed-budget groups may diverge in tokens/length; single host; R_exact not timed; no BF16 arm; v1.5 F10 not pooled. **No production change; F09/F12 still pending.** Full F07 claims: `v16_blog_claims_draft.md` §1.9; foreground: ZH §3.9 / EN §13.

## 6. F09 / F12 / F11 finalization still missing (no evidence workstream pending)

- [ ] v1.6 `FINAL_ACCEPTANCE.json` with all 23 gate names, gate counts and six judgements; current F `FINAL_ACCEPTANCE.json` is v1.5 (`schema yue2-v15-final-acceptance/1`, 18 gates, gate_counts 11 PASS / 5 FAIL / 1 PASS_WITH_SCOPE / 1 CANCELLED_BY_USER).
- [ ] Final gate counts after F04/F05/F06/F07 (using draft recommendation `INT8_PRODUCTION_PERFORMANCE=PASS_WITH_SCOPE`): **14 PASS / 2 PASS_WITH_SCOPE / 1 PASS_WITH_DEVIATION / 1 FAIL_UNRESOLVED_REFERENCE_INCONSISTENCY / 1 NOT_CLEAN / 1 F06_V16_COMPLETE_NO_EVALUATOR_DEFECT / 0 IN_PROGRESS / 3 PENDING = 23**. `MISSION_STATUS.json` is still pre-F04/F05/F06/F07 (9 PASS / 1 PASS_WITH_SCOPE / 1 FAIL_UNRESOLVED_REFERENCE_INCONSISTENCY / 6 IN_PROGRESS / 6 PENDING).
- [ ] Six final judgements (unchanged by F07; F09 final): `ENGINEERING_BLOG_READY` (now PENDING), `FOUR_METRIC_SCIENTIFIC_VALIDATION` (now PASS_WITH_SCOPE), `INT8_NUMERICAL_QUALIFICATION` (now NO_GO), `VAE_NUMERICAL_QUALIFICATION` (**NOT_CLEAN**, F04), `AMD_EDITORIAL_REVIEW_READY` (PENDING), `FULL_FIVE_METRIC_WSB` (NOT_COMPLETED).
- [ ] Lead/F09 confirm **`INT8_PRODUCTION_PERFORMANCE=PASS_WITH_SCOPE`** (draft recommendation, not a verdict JSON field): fixed 1024/2048/4096 + overall + replay clear, natural CI includes 1.0; do not write plain PASS / all green; use V16-F07-14. Counts above include it.
- [x] Figures **12/12** delivered: `FIGURES_MANIFEST.json` updated 2026-12-27T15:58:18Z (12 PNG/SVG pairs, 86 files, 58 chart_data, 3 plot scripts); V16-F11-01/02 updated. Claim audit gate remains PENDING.
- [ ] `V16_F11` claim ledger audit (`BLOG_CLAIMS_AUDITED` PENDING); the v1.6 summaries say AUDITED=PASS only if lead accepts; final top-level docs replacement (via lead). F04/F05/F06/F07 reports + drafts need lead/F09 propagation and a refreshed MISSION_STATUS.
- [ ] F12: final commit SHA, manifest SHA, PR URL, clean-clone/remote verification, `GITHUB_PUBLISHED`, `REMOTE_VERIFIED`; currently PENDING. Do not claim a validated commit.
- [ ] Possibly add a same-source v1.6 environment re-check note if `ENVIRONMENT_IDENTITY` is to be more than inherited (see inconsistency I-05).

## 7. Inconsistencies found at the draft cut (honest list)

| # | finding | impact / needed resolution |
|---|---|---|
| I-01 | **`F/FINAL_ACCEPTANCE.json` is the v1.5 baseline**, not v1.6: `schema yue2-v15-final-acceptance/1`, `snapshot_utc 2026-12-27T02:58:51Z`, 18 v1.5 gate names, `gate_counts` = 11 PASS / 5 FAIL / 1 PASS_WITH_SCOPE / 1 CANCELLED_BY_USER. No v1.6 FINAL_ACCEPTANCE exists. | All v1.6 statements in these drafts cite `MISSION_STATUS.json` (provisional) and say so; F09/lead must produce the v1.6 file. Do not use old FINAL_ACCEPTANCE gate verdicts as current. |
| I-02 | **Top-level documents in F are still v1.5 snapshots** (mtime ~11:00–11:03Z): `FINAL_REPORT_ZH.md`, `TECHNICAL_BRIEF_EN.md`, `BLOG_CLAIMS.md`, `REPRODUCE.md`, `LIMITATIONS.md`, `AUTHOR_REVIEW.md`, `EVIDENCE_INDEX.md`. | These drafts live in `analysis/f11_v16/drafts/` only; lead must replace top-level docs at final freeze. Do not cite them as v1.6 evidence. There is no `TECHNICAL_REPORT_EN.md`; the v1.5 style document is `TECHNICAL_BRIEF_EN.md`. |
| I-03 | **Gate vocabulary changed** between v1.5 (18 names: `INT8_NUMERICS_PASS`, `FORCED_REPLAY_PASS`, `VAE_NUMERICS_PASS`, ...) and v1.6 (23 names: `INT8_ACTIVATION_NUMERICS`, `INT8_FORCED_REPLAY`, `VAE_NUMERICS`, ...). Both appear in the tree (old docs vs new MISSION_STATUS). | Use only v1.6 names with v1.6 statuses; keep v1.5 baseline gate counts separately labelled. Never mix them in one table. |
| I-04 | **`INT8_FORCED_REPLAY = PASS_WITH_SCOPE` can be misread as a B0 pass.** R_exact vs B1 = 1.0/0.0 (bit-identical); B0 vs R_exact remains 0.977424 / 0.059733 FAIL; B2 vs R_exact 0.973079 / 0.061319 FAIL. | In every text, write the pair: `PASS_WITH_SCOPE` applies to R_exact-vs-B1 only (non-production B1); B0 production fails the unchanged threshold. |
| I-05 | **`ENVIRONMENT_IDENTITY = PASS` (provisional) vs `ENVIRONMENT_LOCK.json` notes** "this lock is an identity record, not yet a fresh 8/8 environment recheck in v1.6". | State: v1.6 environment identity is inherited from v1.5 8/8 re-verification plus v1.6 snapshot/lock; no fresh v1.6 8/8 claim. F09 should confirm the gate basis. |
| I-06 | **Stale narrative in `MISSION_STATUS.json` / `RECOVERY_CHECKPOINT.json`:** completed text mentions "F11 figures2/3/4/12" while filesystem has **12/12 figures** (`FIGURES_MANIFEST.json` 15:58:18Z; 86 files); MISSION_STATUS still says F04/F05/F06 in progress and has no F07 result; RECOVERY_CHECKPOINT (16:57Z) still says F07 RUNNING. The F06 cap8192 note is confirmed (V16-F06-07). | Use figures manifest (12/12), delivered reports for F06/F07; lead to refresh status text. |
| I-07 | **v1.5 claims superseded by v1.6 evidence:** V15-NUM-07 ("B1 never acquired GPU lock, no B1 number"), V15-NUM-04 tie numbers (0.961738 / step 210), V15-NUM-03 (extended residual unmeasured), old `winner_changes` fallback cells and old RTF `selected` column. | Replace with V16-F01/F02/F10 claims. Keep old values only as explicitly labelled history. |
| I-08 | **F10 `selected_v16_final` equals `selected_v15_native`** because no production change was accepted; it is derived from the current F candidate table, not hardcoded. | If any F07/F09 production change were adopted, the RTF cohort column must be re-derived; as of this cut B0 is production. |
| I-09 | **F08 graph evidence is inherited v1.5 instrumented-worker evidence** (recomputed in v1.6), and its report says to rerun if F03/B2 or VAE production changes are adopted. | Valid because B0 production kept; F04 is a VAE audit with no production adoption; retains hook-level-only scope. |
| I-10 | **F10 report says `MANIFEST_SHA256.txt` / `PUBLICATION_MANIFEST.json` are inherited v1.5-path manifests**, not rebuilt for the new v1.6 files; `F10` says old hashes `b3aaf4…` / `88fe4a…` are superseded. | Manifest/claim-audit gate is PENDING; F12 must rebuild manifests and re-verify. Do not claim a remote-verified v1.6 commit. |
| I-11 | **`MISSION_STATUS.json` is still the 05:41:36Z pre-F04/F05/F06/F07 snapshot** (VAE gates and NATIVE_PER_ANOMALY_AUDIT IN_PROGRESS; ASR gates and R_B_PERFORMANCE_ABLATION PENDING; no F07 result), although F04 11:23Z, F06 11:28Z, F05 verdicts 15:50Z and F07 21:10Z were delivered; `SCOREBOARD.md` / `RECOVERY_CHECKPOINT.json` are likewise stale. | These drafts use F04 report §0, F06 verdict, GATE_VERDICTS_F05 and V16_F07_VERDICT for those gates and state the mixed source; lead must refresh state files and F09 must write the v1.6 FINAL_ACCEPTANCE. Do not cite old IN_PROGRESS/PENDING as current. |
| I-16 | **F04/F05/F06/F07-updated gate counts are not yet in any machine-readable gate status file.** F04 report §0 sets VAE_COMPLETE_PAIRING PASS, VAE_NUMERICS PASS, VAE_REPEATABILITY PASS_WITH_DEVIATION, VAE_WINNER_STABILITY NOT_CLEAN, VAE_NUMERICAL_QUALIFICATION NOT_CLEAN. F06 sets NATIVE_PER_ANOMALY_AUDIT = F06_V16_COMPLETE_NO_EVALUATOR_DEFECT. F05 sets ASR_BATCH_CAUSAL_EXPERIMENT PASS and ASR_ENVIRONMENT_ISOLATION PASS. F07 sets R_B_PERFORMANCE_ABLATION PASS and (draft recommendation) INT8_PRODUCTION_PERFORMANCE PASS_WITH_SCOPE. Counts: baseline 9 PASS / 1 PASS_WITH_SCOPE / 1 FAIL_UNRESOLVED_REFERENCE_INCONSISTENCY / 6 IN_PROGRESS / 6 PENDING → after F04: 11 PASS / 1 PASS_WITH_SCOPE / 1 PASS_WITH_DEVIATION / 1 FAIL_UNRESOLVED_REFERENCE_INCONSISTENCY / 1 NOT_CLEAN / 2 IN_PROGRESS / 6 PENDING → after F06/F05: **13 PASS / 1 PASS_WITH_SCOPE / 1 PASS_WITH_DEVIATION / 1 FAIL_UNRESOLVED_REFERENCE_INCONSISTENCY / 1 NOT_CLEAN / 1 F06_V16_COMPLETE_NO_EVALUATOR_DEFECT / 1 IN_PROGRESS / 4 PENDING** → after F07 (using recommendation): **14 PASS / 2 PASS_WITH_SCOPE / 1 PASS_WITH_DEVIATION / 1 FAIL_UNRESOLVED_REFERENCE_INCONSISTENCY / 1 NOT_CLEAN / 1 F06_V16_COMPLETE_NO_EVALUATOR_DEFECT / 0 IN_PROGRESS / 3 PENDING = 23**. | Lead/F09 must write the v1.6 FINAL_ACCEPTANCE; the drafts carry the updated count with source notes and the `INT8_PRODUCTION_PERFORMANCE` recommendation flagged as lead-confirm. |
| I-18 | **F06 has a dedicated machine verdict, not a generic PASS.** Use `F06_V16_COMPLETE_NO_EVALUATOR_DEFECT` for `NATIVE_PER_ANOMALY_AUDIT`; `evaluator_engineering_defect_found=false`; `formal_results_rerun_required=false`. | Do not write "F06 PASS / evaluator defect / rerun required". Do not hide that the anomalies remain. |
| I-19 | **F06 sensitivity arms are exploratory new evaluator designs, not a new formal record.** No 384×4 rerun was launched; frozen native PER values unchanged; anomalies retained (32 truncated + 16 empty repeats); new evaluator identities are conditional on full rerun + selection/web-derived re-aggregation. | Do not quote sensitivity micro PER as current; do not mix in a formal table. |
| I-20 | **F05 PASS is not remediation, not a completed pre-registered A_I8_full, and not a cross-platform cause proof.** A_I8_full was NOT_COMPLETED (timeout; F05-DEV-01); the A8 OOM run is no claim (F05-DEV-02); only the length-ordered robust v2 exploratory run is complete (F05-DEV-03; D_exact 4/50; anomaly31 h_triple 4/31 → not H); historical W7900D H↔D cause UNPROVEN; 31 PER differences remain. | Write these limits every time the F05 PASS is cited; never say "R/B fixed", "batch8 reproduces H", or "OMP explains H". |
| I-21 | **F05 validation scope is narrow:** OMP screen is one candidate (B_p065_c1) + pre-registered holdout8 (8/8 D exact); batch matrix is focus8 plus B8 p065_orig8; missing_conditions = A_I8_full, A_I4_full, A_I2_full; no 50-slot batch2/4; one GPU; single seed 0 greedy; generated_tokens batch semantics (use valid_token_count). | Do not generalise beyond tested scope; see V16-F05-16. |
| I-22 | **`INT8_PRODUCTION_PERFORMANCE` is a draft recommendation, not a machine gate verdict.** We recommend PASS_WITH_SCOPE from F07: fixed 1024/2048/4096, overall and replay exclude 1.0, but natural CI [0.9403,1.1999] includes 1.0; single host; R_legacy-vs-B only. `V16_F07_VERDICT.json` only carries R_B_PERFORMANCE_ABLATION=PASS; no gate JSON has this gate status. | Lead/F09 must confirm; write its scope every time; never call all-green; the 14 PASS / 2 PASS_WITH_SCOPE count assumes this recommendation. |
| I-23 | **F07 PASS is not a blanket speedup and does not change production.** fixed 1024/2048/4096 clear, natural inconclusive; fixed-budget groups may diverge in tokens/length; quant sub-stage 6.6567× is not end-to-end; equal-sequence n=0; incidents INC-F07-01..05 are documented with 0 exclusions. | Use V16-F07-05/06/14/15; no `all faster` or generalised production speedup claim. |
| I-17 | **v1.5 VAE numbers are superseded for v1.6:** 11 inputs / 44 pairs, 14.83×, PCM24 0/11, p105 supplementary flip → F04: 51 inputs, 24 prompts / 96 arms, 14.60×, PCM24 0/51, native winner flip prompt 12 + 6 fallback flips. | Use V16-F04-01..12 for v1.6; keep v1.5 values as history only. `VAE_NUMERICS_PASS=FAIL` from v1.5 is not the same as F04 `VAE_NUMERICS=PASS` (new gate reading). |
| I-12 | **v1.5 `FINAL_ACCEPTANCE.json` does not include v1.6 gate names/judgements** (`FOUR_METRIC_SCIENTIFIC_VALIDATION`, `INT8_NUMERICAL_QUALIFICATION`, `VAE_NUMERICAL_QUALIFICATION`, `AMD_EDITORIAL_REVIEW_READY`, `FULL_FIVE_METRIC_WSB` only exist in v1.6 `MISSION_STATUS.json`). | New v1.6 acceptance must define them; our draft quotes the provisional values and marks them PENDING where applicable. |
| I-13 | **Some old v1.5 docs quote the old `VAE decode 3.8%` / mismatched denominators**, the old top-1 numbers and the old "B1 not run" text; no auto-refresh exists. | C1–C8 corrections (`V16_F10_REPORT.md` §7, `CORRECTIONS_V16.json`) apply to every downstream text; this draft uses the corrected wording. |
| I-14 | **F07 is delivered** using the expanded preregistered groups (>=20×1024, >=20×2048, >=12×4096, >=24 natural, >=8 trajectories; actual 20/20/12/24/8) — 76 pairs / 152 rows, all new v1.6 data. | Use V16-F07-01..16; do not quote the v1.5 F10 23-pair numbers as v1.6; v1.5 F10 is not pooled. |
| I-15 | **F04–F07 are all delivered (§2–§5); no evidence-workstream gap remains.** | Resolved; only F09/F12/lead-owned final steps remain. |

## 8. Draft manifest and status (for lead hand-off)

Draft set (all under `F/analysis/f11_v16/drafts/`):

| file | content | state |
|---|---|---|
| `v16_final_report_zh_draft.md` | Chinese integrated draft + 20-question answer skeleton | DRAFT, F04+F05+F06+F07 integrated; F09/F12 pending |
| `v16_technical_report_en_draft.md` | English technical report draft | DRAFT, F04+F05+F06+F07 integrated; F09/F12 pending |
| `v16_blog_claims_draft.md` | v1.6 claim ledger (V16-*), F04/F05/F06/F07 claims, blocklist, corrections | DRAFT |
| `v16_reproduce_draft.md` | reproduction guide for completed v1.6 evidence incl. F04/F05/F06/F07 | DRAFT |
| `v16_limitations_draft.md` | limitations and reader objections incl. F04/F05/F06/F07 limits | DRAFT |
| `v16_author_review_draft.md` | contribution boundary / permits / open questions to authors & AMD | DRAFT, F04+F05+F06+F07 integrated |
| `v16_pending_inputs.md` | this file — authoritative pending list + inconsistencies | DRAFT |
| `v16_blog_evidence_freeze_draft.md` | pre-freeze claim/evidence scope, claim counts/statuses, anchor placeholders, prohibition list | DRAFT, NOT FROZEN |
| `v16_evidence_index_draft.md` | claim family → report → raw data → recompute → fixed-path placeholder; F00–F12 status | DRAFT |
| `v16_release_candidate_draft.md` | RC checklist, manifest/remote verification/PR placeholders, blockers | DRAFT, NOT_READY_FOR_RC |

No top-level file, no E/D file and no lead-owned file was modified. All work is CPU-only (no GPU used).

*End of pending inputs / inconsistency list (F04+F05+F06+F07-integrated draft cut, with F11 companion drafts). Re-issue after F09/F12 delivery.*
