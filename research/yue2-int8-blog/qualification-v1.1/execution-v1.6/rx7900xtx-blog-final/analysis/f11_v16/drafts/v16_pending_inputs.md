# V16 F11 — PENDING INPUTS and draft-cut inconsistencies (authoritative list)

**Draft cut:** 2026-12-27 ~11:45Z (19:45 CST; F04 report generated 11:23:23Z, F06 report 11:28:14Z, both integrated). **Status: DRAFT — F04 and F06 delivered and integrated; F05/F07 reports not delivered at this cut.**
**Campaign:** `YUE2-INT8-1.6-RX7900XTX-BLOG-FINAL` · **Branch:** `validation/yue2-int8-v16-blog-final` · **Base:** `452b5c3ce5d098576ff98f460c84f54272be03f5`
**Evidence root (F):** `/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final`
**Gate sources:** F04 verdicts from `V16_F04_VAE_REPORT.md` §0 and F06 verdict from `V16_F06_NATIVE_REPORT.md` §0 / `F06_V16_VERDICT.json` (lead-confirmed); others from `F/MISSION_STATUS.json` (`as_of_utc 2026-12-27T05:41:36Z`, `provisional:true`), which is still a pre-F04/F06 snapshot. No v1.6 FINAL_ACCEPTANCE exists yet.

This file is the single list of fields that must be filled before the six F11 drafts become the final F11 deliverables. It also records the inconsistencies found at the draft cut. **No pending number in this file is a result.** F04 and F06 are delivered and their former placeholders are recorded as filled in §2 and §4; F05/F07 remain pending.

## 0. Placeholder convention (must stay greppable until filled)

- In the six drafts, unresolved F05/F07 fields are written as `[[PENDING-F05: <field>]]`, `[[PENDING-F07: <field>]]` or `[[PENDING-F09/F12: <field>]]`. **All F04/F06 placeholders are filled and retired (see §2, §4); no PENDING-F04/F06 placeholder token remains.**
- A placeholder is a hole, not a number: do not fill it from a partial in-flight file, a log line, an inherited v1.5 value, or an estimate.
- After a report exists, replace the placeholder with the exact number + claim ID (V16-... in `v16_blog_claims_draft.md`) + n + source path/section. Then re-issue this list with the filled values and a hash manifest.
- F05/F07 are explicitly excluded from every current claim; no review sentence may imply they passed or failed until the report states it. F04 (V16-F04-01..12) and F06 (V16-F06-01..14) are delivered and quoted only per their report verdicts.

## 1. Master placeholder → source map (pending only; F04/F06 rows retired)

| placeholder | exact field needed | read from (expected report) | also require |
|---|---|---|---|
| `[[PENDING-F05: BATCH_1_2_4_8]]` | actual batch outcomes for 1/2/4/8 (which ran; exact error/OOM if 8 fails), sample counts, batch-effect sizes, hashes (no transcript text) | `V16_F05_ASR_REPORT.md` (expected) §batch | prereg; independent process; outer vs inner batch separated |
| `[[PENDING-F05: ENV_ISOLATION]]` | env-variable matrix results, single-variable effects and interactions, minimal condition that stably reproduces D1/D2/E1, independent validation | same report §env isolation | distinguish shown single-machine mechanism vs unproven historical cross-platform cause |
| `[[PENDING-F05: GATES]]` | `ASR_BATCH_CAUSAL_EXPERIMENT`, `ASR_ENVIRONMENT_ISOLATION` verdicts; whether D1/D2/E1 reproduced | same report; final gate snapshot | no root-cause claim not shown |
| `[[PENDING-F07: SAMPLES]]` | sample counts by group: 1024 >=20 pairs, 2048 >=20, 4096 >=12, natural >=24 pairs at >=12 prompts, fixed trajectories >=8; distinct prompts, zh/en mix | `V16_F07_ABLATION_REPORT.md` (expected) §design/coverage | all actually run, not inherited; report exclusions |
| `[[PENDING-F07: PRIMARY_RESULT]]` | ratio-of-sums, paired median ratio, time reduction, saved seconds, 20,000-resample 95% CI (prompt-clustered / stratified where needed) per group | same report §results | report point estimates + CI; no p-hacking; separate endpoints |
| `[[PENDING-F07: SECONDARY]]` | stage ratios (ABC/Semantic/AR/NAR/VAE), mean token/audio lengths, fixed-trajectory replay results, any inconclusive group | same report §stage/lengths/trajectories | fixed-budget vs equal-token vs equal-sequence vs fixed-trajectory separated |
| `[[PENDING-F07: GATES]]` | `R_B_PERFORMANCE_ABLATION` verdict; whether it changes production decision | same report; final gate snapshot | B0 production decision remains independent |
| `[[PENDING-F09/F12: FINAL_ACCEPTANCE]]` | v1.6 gate_status for all 23 gate names, gate counts, final judgements, figure count (12/12), claim audit result | F09/F12 final files in F (expected `FINAL_ACCEPTANCE.json` v1.6) | replace the v1.5 baseline; do not quote it as v1.6 |
| `[[PENDING-F09/F12: PUBLICATION]]` | final commit SHA, manifest hash, PR URL, remote verification counts | F12 record / `REMOTE_VERIFICATION.json` | clean-clone verification after F05/F07 updates |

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

## 3. F05 — ASR batch and environment isolation: exact numbers to fill

**Why pending:** at draft cut F05 had preregistration and stage/spec files only; no `V16_F05_ASR_REPORT.md`; queue still has stage jobs pending. Partial `analysis/f05_v16/**` is not a result.

- [ ] Reproduce D1/D2 and E1: exact match counts vs v1.5 record (D1, D2 = 8/8? E1 = 7/8 differ?) and what was newly confirmed in v1.6.
- [ ] WSB_ROCM_ASR_BATCH 1/2/4/8: which batch sizes actually ran; exact error/OOM for any that failed (e.g. 8); per-run n; effect sizes on PER/transcripts; batch membership/padding/attention mask/decoding order.
- [ ] Extend to the formal anomaly set: 31 PER-different cross-platform candidates (must include B_p075_c0/c1, B_p114_c0/c1, B_p085_c1, B_p065_c1, B_p105_c0/c1), controls and truncation/empty/normal; counts and results.
- [ ] Per-run hashes: FLAC, PCM24, MP3, decoded waveform, ASR feature, tokenized prompt; first-token divergence, top1/top2 margin, EOS, truncation, generated token count, transcript hash/length (no raw text), edits, PER.
- [ ] Environment isolation: OMP_NUM_THREADS, FLASH_ATTENTION_TRITON_AMD_ENABLE, HF_HOME, TRITON_CACHE_DIR, TORCHINDUCTOR_CACHE_DIR, MIOPEN_USER_DB_PATH, attention backend, torch deterministic, versions — per run independent process and env identity; single variables + interactions; minimal condition; validation on an independent sample; what is shown mechanism vs unproven cause.
- [ ] Verdicts: `ASR_BATCH_CAUSAL_EXPERIMENT`, `ASR_ENVIRONMENT_ISOLATION`; prereg path; no root-cause claim beyond evidence.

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

## 5. F07 — Expanded R/B HIP fused-quantization ablation: exact numbers to fill

**Why pending:** at draft cut F07 had only prereg/plan (`PREREGISTRATION_V16_F07.json`, `slot_plan.json`, `prompt_catalog.json`, `trajectories.json`); no results. `R_B_PERFORMANCE_ABLATION` is PENDING in MISSION_STATUS.

- [ ] Sample counts by group: 1024 fixed budget >=20 pairs; 2048 >=20; 4096 >=12; natural >=24 pairs at >=12 prompts; fixed-trajectory replays >=8 independent real trajectories. Distinct prompts and zh/en mix; report actual counts and exclusions.
- [ ] Primary: per group ratio-of-sums (R/B), paired median ratio, time reduction %, saved seconds, 20,000 bootstrap resamples 95% CI (prompt-clustered/stratified as predeclared); R_legacy baseline vs B HIP fused; R_exact separate digit only.
- [ ] Secondary: stage ratios (ABC / Semantic / AR / NAR / VAE), mean token/audio lengths, equal-token / equal-sequence / fixed-trajectory endpoints separately; warmup excluded per predeclared rule; dispatch proof per row; GPU memory dedicated/shared correct; any inconclusive group.
- [ ] Fixed-trajectory: >=8 independent real trajectories, same token sequence (verify token/prefix hashes, step counts), kernel latency / quant latency / INT8 GEMV latency / AR step latency P50/P95 and total replay time; instrumentation separate.
- [ ] Verdict `R_B_PERFORMANCE_ABLATION`; does not change B0 production decision.

## 6. F09 / F11 / F12 inputs still missing

- [ ] v1.6 `FINAL_ACCEPTANCE.json` with all 23 gate names, gate counts and six judgements; current F `FINAL_ACCEPTANCE.json` is v1.5 (`schema yue2-v15-final-acceptance/1`, 18 gates, gate_counts 11 PASS / 5 FAIL / 1 PASS_WITH_SCOPE / 1 CANCELLED_BY_USER).
- [ ] Final gate counts computed after F04/F06. Current (F04+F06-updated) count: **11 PASS / 1 PASS_WITH_SCOPE / 1 PASS_WITH_DEVIATION / 1 FAIL_UNRESOLVED_REFERENCE_INCONSISTENCY / 1 NOT_CLEAN / 1 F06_V16_COMPLETE_NO_EVALUATOR_DEFECT / 1 IN_PROGRESS / 6 PENDING = 23**. `MISSION_STATUS.json` is still pre-F04/F06 (9 PASS / 1 PASS_WITH_SCOPE / 1 FAIL_UNRESOLVED_REFERENCE_INCONSISTENCY / 6 IN_PROGRESS / 6 PENDING).
- [ ] Six final judgements: `ENGINEERING_BLOG_READY` (now PENDING), `FOUR_METRIC_SCIENTIFIC_VALIDATION` (now PASS_WITH_SCOPE), `INT8_NUMERICAL_QUALIFICATION` (now NO_GO), `VAE_NUMERICAL_QUALIFICATION` (**NOT_CLEAN**, F04), `AMD_EDITORIAL_REVIEW_READY` (PENDING), `FULL_FIVE_METRIC_WSB` (NOT_COMPLETED).
- [ ] Figures 9–11 (missing at draft cut; 9 of 12 present: fig01–fig08 + fig12). 12-figure manifest + CSV + plot scripts complete.
- [ ] `V16_F11` claim ledger audit (`BLOG_CLAIMS_AUDITED` PENDING); final top-level docs replacement (v1.6 versions must overwrite the v1.5 copies only via lead). F04/F06 reports + drafts still need lead/F09 propagation (and a refreshed MISSION_STATUS).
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
| I-06 | **Stale narrative in `MISSION_STATUS.json` / `RECOVERY_CHECKPOINT.json`:** completed text mentions "F11 figures2/3/4/12" (round 1 only) while the filesystem now has 9 figures (fig01–08 + fig12); the earlier "F06 cap8192/contextfill no fix" note is now confirmed by the delivered F06 report (V16-F06-07; cap does not fix); MISSION_STATUS still says F04/F06 in progress. | Use the figures manifest for figure count and the F06 report for F06; flag for lead to refresh status text. |
| I-07 | **v1.5 claims superseded by v1.6 evidence:** V15-NUM-07 ("B1 never acquired GPU lock, no B1 number"), V15-NUM-04 tie numbers (0.961738 / step 210), V15-NUM-03 (extended residual unmeasured), old `winner_changes` fallback cells and old RTF `selected` column. | Replace with V16-F01/F02/F10 claims. Keep old values only as explicitly labelled history. |
| I-08 | **F10 `selected_v16_final` equals `selected_v15_native`** because no production change was accepted; it is derived from the current F candidate table, not hardcoded. | If any F05/F07/F09 production change were adopted, the RTF cohort column must be re-derived; as of this cut B0 is production. |
| I-09 | **F08 graph evidence is inherited v1.5 instrumented-worker evidence** (recomputed in v1.6), and its report says to rerun if F03/B2 or VAE production changes are adopted. | Valid because B0 production kept; F04 is a VAE audit with no production adoption; retains hook-level-only scope. |
| I-10 | **F10 report says `MANIFEST_SHA256.txt` / `PUBLICATION_MANIFEST.json` are inherited v1.5-path manifests**, not rebuilt for the new v1.6 files; `F10` says old hashes `b3aaf4…` / `88fe4a…` are superseded. | Manifest/claim-audit gate is PENDING; F12 must rebuild manifests and re-verify. Do not claim a remote-verified v1.6 commit. |
| I-11 | **`MISSION_STATUS.json` is still the 05:41:36Z pre-F04/F06 snapshot** (VAE four gates IN_PROGRESS; NATIVE_PER_ANOMALY_AUDIT IN_PROGRESS; headline says F04 in progress) even though F04 delivered 11:23Z and F06 11:28Z; `SCOREBOARD.md` / `RECOVERY_CHECKPOINT.json` are likewise stale. | These drafts use F04 report §0 and F06 verdict for those gates and state the mixed source; lead must refresh MISSION_STATUS/SCOREBOARD/RECOVERY_CHECKPOINT and F09 must write the v1.6 FINAL_ACCEPTANCE. Do not cite old IN_PROGRESS as current. |
| I-16 | **F04/F06 updated gate counts are not yet in any machine-readable gate status file.** F04 report §0 produces VAE_COMPLETE_PAIRING PASS; VAE_NUMERICS PASS; VAE_REPEATABILITY PASS_WITH_DEVIATION; VAE_WINNER_STABILITY NOT_CLEAN; VAE_NUMERICAL_QUALIFICATION NOT_CLEAN. F06 verdict sets NATIVE_PER_ANOMALY_AUDIT = F06_V16_COMPLETE_NO_EVALUATOR_DEFECT. Counts move from 9 PASS / 1 PASS_WITH_SCOPE / 1 FAIL_UNRESOLVED_REFERENCE_INCONSISTENCY / 6 IN_PROGRESS / 6 PENDING (05:41:36Z) → after F04: 11 PASS / 1 PASS_WITH_SCOPE / 1 PASS_WITH_DEVIATION / 1 FAIL_UNRESOLVED_REFERENCE_INCONSISTENCY / 1 NOT_CLEAN / 2 IN_PROGRESS / 6 PENDING → after F06: **11 PASS / 1 PASS_WITH_SCOPE / 1 PASS_WITH_DEVIATION / 1 FAIL_UNRESOLVED_REFERENCE_INCONSISTENCY / 1 NOT_CLEAN / 1 F06_V16_COMPLETE_NO_EVALUATOR_DEFECT / 1 IN_PROGRESS / 6 PENDING = 23**. | Lead/F09 must write the new snapshot; the drafts carry the updated count with the source note. |
| I-18 | **F06 has a dedicated machine verdict, not a generic PASS.** Use `F06_V16_COMPLETE_NO_EVALUATOR_DEFECT` for `NATIVE_PER_ANOMALY_AUDIT`; `evaluator_engineering_defect_found=false`; `formal_results_rerun_required=false`. | Do not write "F06 PASS / evaluator defect / rerun required". Do not hide that the anomalies remain. |
| I-19 | **F06 sensitivity arms are exploratory new evaluator designs, not a new formal record.** No 384×4 rerun was launched; frozen native PER values unchanged; anomalies retained (32 truncated + 16 empty repeats); new evaluator identities are conditional on full rerun + selection/web-derived re-aggregation. | Do not quote sensitivity micro PER as current; do not mix in a formal table. |
| I-17 | **v1.5 VAE numbers are superseded for v1.6:** 11 inputs / 44 pairs, 14.83×, PCM24 0/11, p105 supplementary flip → F04: 51 inputs, 24 prompts / 96 arms, 14.60×, PCM24 0/51, native winner flip prompt 12 + 6 fallback flips. | Use V16-F04-01..12 for v1.6; keep v1.5 values as history only. `VAE_NUMERICS_PASS=FAIL` from v1.5 is not the same as F04 `VAE_NUMERICS=PASS` (new gate reading). |
| I-12 | **v1.5 `FINAL_ACCEPTANCE.json` does not include v1.6 gate names/judgements** (`FOUR_METRIC_SCIENTIFIC_VALIDATION`, `INT8_NUMERICAL_QUALIFICATION`, `VAE_NUMERICAL_QUALIFICATION`, `AMD_EDITORIAL_REVIEW_READY`, `FULL_FIVE_METRIC_WSB` only exist in v1.6 `MISSION_STATUS.json`). | New v1.6 acceptance must define them; our draft quotes the provisional values and marks them PENDING where applicable. |
| I-13 | **Some old v1.5 docs quote the old `VAE decode 3.8%` / mismatched denominators**, the old top-1 numbers and the old "B1 not run" text; no auto-refresh exists. | C1–C8 corrections (`V16_F10_REPORT.md` §7, `CORRECTIONS_V16.json`) apply to every downstream text; this draft uses the corrected wording. |
| I-14 | **The F07 `CURRENT_ABLATION` baseline is v1.5**, not a v1.6 F07 result; the v1.6 `R_B_PERFORMANCE_ABLATION` must use the expanded pre-registered groups (>=20×1024, >=20×2048, >=12×4096, >=24 natural, >=8 trajectories). | Do not quote the v1.5 F10 speed numbers as v1.6 F07 results; label them inherited v1.5 baseline. |
| I-15 | **Some F05 intermediate files exist before its report** (see §3); F04 and F06 are delivered (§2, §4) and their numbers are cited by claim. | Not evidence until report for F05; no citation; leave F05 placeholders. |

## 8. Draft manifest and status (for lead hand-off)

Draft set (all under `F/analysis/f11_v16/drafts/`):

| file | content | state |
|---|---|---|
| `v16_final_report_zh_draft.md` | Chinese integrated draft + 20-question answer skeleton | DRAFT, F04+F06 integrated; F05/F07 placeholders |
| `v16_technical_report_en_draft.md` | English technical report draft | DRAFT, F04+F06 integrated; F05/F07 placeholders |
| `v16_blog_claims_draft.md` | v1.6 claim ledger (V16-*), F04/F06 claims, blocklist, corrections | DRAFT |
| `v16_reproduce_draft.md` | reproduction guide for completed v1.6 evidence incl. F04/F06 | DRAFT |
| `v16_limitations_draft.md` | limitations and reader objections incl. F04 deviations + F06 audit limits | DRAFT |
| `v16_author_review_draft.md` | contribution boundary / permits / open questions to authors & AMD | DRAFT, F04+F06 integrated |
| `v16_pending_inputs.md` | this file — authoritative pending list + inconsistencies | DRAFT |

No top-level file, no E/D file and no lead-owned file was modified. All work is CPU-only (no GPU used).

*End of pending inputs / inconsistency list (F04+F06-integrated draft cut). Re-issue after F05/F07 delivery.*
