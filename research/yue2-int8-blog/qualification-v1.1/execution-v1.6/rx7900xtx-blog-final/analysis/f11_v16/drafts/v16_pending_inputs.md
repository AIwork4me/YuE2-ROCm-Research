# V16 F11 — PENDING INPUTS and draft-cut inconsistencies (authoritative list)

**Draft cut:** 2026-12-27 ~06:30Z (14:30 CST). **Status: DRAFT — F04/F05/F06/F07 reports not delivered at this cut.**
**Campaign:** `YUE2-INT8-1.6-RX7900XTX-BLOG-FINAL` · **Branch:** `validation/yue2-int8-v16-blog-final` · **Base:** `452b5c3ce5d098576ff98f460c84f54272be03f5`
**Evidence root (F):** `/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final`
**Provisional gate source:** `F/MISSION_STATUS.json` (`as_of_utc 2026-12-27T05:41:36Z`, `provisional:true`). No v1.6 FINAL_ACCEPTANCE exists yet.

This file is the single list of fields that must be filled before the six F11 drafts become the final F11 deliverables. It also records the inconsistencies found at the draft cut. **No pending number in this file is a result.**

## 0. Placeholder convention (must stay greppable until filled)

- In the six drafts, every unresolved value is written as `[[PENDING-F04: <field>]]`, `[[PENDING-F05: <field>]]`, `[[PENDING-F06: <field>]]`, `[[PENDING-F07: <field>]]` or `[[PENDING-F09/F12: <field>]]`.
- A placeholder is a hole, not a number: do not fill it from a partial in-flight file, a log line, an inherited v1.5 value, or an estimate.
- After a report exists, replace the placeholder with the exact number + claim ID (V16-... in `v16_blog_claims_draft.md`) + n + source path/section. Then re-issue this list with the filled values and a hash manifest.
- F04–F07 are explicitly excluded from every current claim; no review sentence may imply they passed or failed until the report states it.

## 1. Master placeholder → source map

| placeholder | exact field needed | read from (expected report) | also require |
|---|---|---|---|
| `[[PENDING-F04: COMPLETE_PAIRING_COUNTS]]` | complete prompts, latents, arms (V0-c0, V0-c1, V1-c0, V1-c1), whether original 7 prompts and >=24 prompts / 48 latents are complete | `V16_F04_VAE_REPORT.md` (expected) §complete pairing; `analysis/f04_vae_v16/` summary | raw quality rows; do not infer from job logs |
| `[[PENDING-F04: NUMERIC_THRESHOLDS]]` | all 8 worst values and PASS/FAIL per threshold; pair/input counts; threshold source hash unchanged | same report, numeric section; `analysis/f04_vae_v16/VAE_NUMERICS_V16.json` | check frozen vae_tolerance, not a new threshold |
| `[[PENDING-F04: BOUNDARY_REPEATABILITY]]` | 1023/1024/1025 boundary result; V0/V0 and V1/V1 repeatability; V1 == v1.4 formal hash count | same report, repeatability/boundary sections | n per input, independent processes |
| `[[PENDING-F04: PCM24_IDENTITY]]` | PCM24/FLAC bit-identical counts per arm | same report | do not say "bit-identical" unless the count says so |
| `[[PENDING-F04: PAIRED_QUALITY]]` | per-candidate PER delta, ASR text changes, truncation/empty, winner flips, winner margin, four-metric differences, V0/V1 self-repeat noise | same report, paired-quality section | both fallback and native arms kept distinct; 4 real ASR repeats/audio |
| `[[PENDING-F04: P105_RCA]]` | p105 root-cause result (waveform / transcode / ASR truncation / numeric sensitivity / environment / cross-version) | same report p105 RCA | do not restate v1.5 p105 as v1.6 result |
| `[[PENDING-F04: GATES]]` | `VAE_COMPLETE_PAIRING`, `VAE_NUMERICS`, `VAE_REPEATABILITY`, `VAE_WINNER_STABILITY` verdicts | same report; final gate snapshot | verbatim gate words, with scope |
| `[[PENDING-F04: FORMAL_IMPACT]]` | whether the F04 outcome requires any formal rerun or production change | same report (if applicable) | lead decision; do not cherry-pick replacement |
| `[[PENDING-F05: BATCH_1_2_4_8]]` | actual batch outcomes for 1/2/4/8 (which ran; exact error/OOM if 8 fails), sample counts, batch-effect sizes, hashes (no transcript text) | `V16_F05_ASR_REPORT.md` (expected) §batch | prereg; independent process; outer vs inner batch separated |
| `[[PENDING-F05: ENV_ISOLATION]]` | env-variable matrix results, single-variable effects and interactions, minimal condition that stably reproduces D1/D2/E1, independent validation | same report §env isolation | distinguish shown single-machine mechanism vs unproven historical cross-platform cause |
| `[[PENDING-F05: GATES]]` | `ASR_BATCH_CAUSAL_EXPERIMENT`, `ASR_ENVIRONMENT_ISOLATION` verdicts; whether D1/D2/E1 reproduced | same report; final gate snapshot | no root-cause claim not shown |
| `[[PENDING-F06: ANOMALY_ENUMERATION]]` | the 8 all-4-truncated and 4 empty candidates; selected cases (2 truncated, 1 empty); per-slot root-cause category | `V16_F06_NATIVE_REPORT.md` (expected) §anomaly enumeration | frozen public ledger enumeration; no transcript publication |
| `[[PENDING-F06: FROZEN_REPRO]]` | exact frozen-protocol reproduction result; input audio integrity, preprocessing, effective length, prompt/context, max tokens, loops/EOS | same report §frozen reproduction | full n; do not use partial sensitivity JSON as the main result |
| `[[PENDING-F06: SENSITIVITY]]` | larger decode cap, segmentation, long-audio handling, adapted stopping results: what fixes / does not fix each anomaly | same report §sensitivity | clearly exploratory; never overwrite frozen records |
| `[[PENDING-F06: FORMAL_IMPACT]]` | whether an evaluator defect affects formal 384×4 results; if yes, new evaluator identity, full rerun cost and decision | same report §formal impact | do not cherry-pick replacement; lead approval before rerun |
| `[[PENDING-F06: GATES]]` | `NATIVE_PER_ANOMALY_AUDIT` verdict | same report; final gate snapshot | state residual limits |
| `[[PENDING-F07: SAMPLES]]` | sample counts by group: 1024 >=20 pairs, 2048 >=20, 4096 >=12, natural >=24 pairs at >=12 prompts, fixed trajectories >=8; distinct prompts, zh/en mix | `V16_F07_ABLATION_REPORT.md` (expected) §design/coverage | all actually run, not inherited; report exclusions |
| `[[PENDING-F07: PRIMARY_RESULT]]` | ratio-of-sums, paired median ratio, time reduction, saved seconds, 20,000-resample 95% CI (prompt-clustered / stratified where needed) per group | same report §results | report point estimates + CI; no p-hacking; separate endpoints |
| `[[PENDING-F07: SECONDARY]]` | stage ratios (ABC/Semantic/AR/NAR/VAE), mean token/audio lengths, fixed-trajectory replay results, any inconclusive group | same report §stage/lengths/trajectories | fixed-budget vs equal-token vs equal-sequence vs fixed-trajectory separated |
| `[[PENDING-F07: GATES]]` | `R_B_PERFORMANCE_ABLATION` verdict; whether it changes production decision | same report; final gate snapshot | B0 production decision remains independent |
| `[[PENDING-F09/F12: FINAL_ACCEPTANCE]]` | v1.6 gate_status for all 23 gate names, gate counts, final judgements, figure count (12/12), claim audit result | F09/F12 final files in F (expected `FINAL_ACCEPTANCE.json` v1.6) | replace the v1.5 baseline; do not quote it as v1.6 |
| `[[PENDING-F09/F12: PUBLICATION]]` | final commit SHA, manifest hash, PR URL, remote verification counts | F12 record / `REMOTE_VERIFICATION.json` | clean-clone verification after F04–F07 updates |

## 2. F04 — VAE completion: exact numbers the report must contain

**Why pending:** at draft cut F04 was in progress (running `f04_vae_v0_s1`, 26 jobs pending, 1 running at ~14:26 CST). `F/V16_F04_VAE_REPORT.md` does not exist. Partial files in `analysis/f04_vae_v16/` (e.g. `VAE_NUMERICS_V16.json`, `VAE_TIMING_RAW_V16.csv`, `selected_prompts_24.csv`, `quality/`, `runs/`) are **work in progress and must not be cited** until the report is frozen.

- [ ] Complete pairing counts: original 7 prompts × c0/c1 with all four arms (V0-c0, V0-c1, V1-c0, V1-c1) COMPLETE; extension >=24 prompts / 48 latents; criteria/strata (language, length, genre, PER/history anomaly) if predeclared. Report exact prompts, n, and incomplete/missing slots (none or list).
- [ ] Numerics: all 8 `vae_tolerance` thresholds vs V0 — worst max_abs, NRMSE, SNR min, multires_logmag_nrmse, peak_rel, rms_rel, silence, clip; finite/shape; pass count per threshold; pair count per input; boundary 1023/1024/1025; source hash of tolerance unchanged.
- [ ] Repeatability: V0-vs-V0 and V1-vs-V1 counts and noise; independent processes (>=2); steadies >=5 per input; actual solver/kernel/cache state.
- [ ] Identity: V1 outputs vs v1.4 formal hashes count; same latent input bytes; preconditioning preserved.
- [ ] PCM24 rule: bit-identical count for PCM24 and FLAC; if not bit-identical, the fixed-evaluator paired validation outcome and what was actually run.
- [ ] Paired quality for every prompt/candidate: per-candidate PER delta, ASR text/transcript changes (hash/length only), truncation/empty, winner flip count and prompt ids, winner margin, 4-metric differences, V0/V1 self-repeat noise. Both the historical Transformers fallback and the formal Native ROCm vLLM paths must be reported separately.
- [ ] p105 RCA: waveform change vs transcode vs ASR truncation vs numeric sensitivity vs evaluator env vs cross-version mixing — conclusion with evidence.
- [ ] If V1 causes an extra anomaly: solver/shape/sensitive layer location and a statement that speed is not quality.
- [ ] Verdicts: `VAE_COMPLETE_PAIRING`, `VAE_NUMERICS`, `VAE_REPEATABILITY`, `VAE_WINNER_STABILITY`; whether any formal rerun is required; not yet-run limitations.
- [ ] Update: the v1.5 `VAE_NUMERICS_PASS=FAIL` baseline must not be overwritten; the new gate word must be quoted verbatim.

## 3. F05 — ASR batch and environment isolation: exact numbers to fill

**Why pending:** at draft cut F05 had preregistration and stage/spec files only; no `V16_F05_ASR_REPORT.md`; queue still has stage jobs pending. Partial `analysis/f05_v16/**` is not a result.

- [ ] Reproduce D1/D2 and E1: exact match counts vs v1.5 record (D1, D2 = 8/8? E1 = 7/8 differ?) and what was newly confirmed in v1.6.
- [ ] WSB_ROCM_ASR_BATCH 1/2/4/8: which batch sizes actually ran; exact error/OOM for any that failed (e.g. 8); per-run n; effect sizes on PER/transcripts; batch membership/padding/attention mask/decoding order.
- [ ] Extend to the formal anomaly set: 31 PER-different cross-platform candidates (must include B_p075_c0/c1, B_p114_c0/c1, B_p085_c1, B_p065_c1, B_p105_c0/c1), controls and truncation/empty/normal; counts and results.
- [ ] Per-run hashes: FLAC, PCM24, MP3, decoded waveform, ASR feature, tokenized prompt; first-token divergence, top1/top2 margin, EOS, truncation, generated token count, transcript hash/length (no raw text), edits, PER.
- [ ] Environment isolation: OMP_NUM_THREADS, FLASH_ATTENTION_TRITON_AMD_ENABLE, HF_HOME, TRITON_CACHE_DIR, TORCHINDUCTOR_CACHE_DIR, MIOPEN_USER_DB_PATH, attention backend, torch deterministic, versions — per run independent process and env identity; single variables + interactions; minimal condition; validation on an independent sample; what is shown mechanism vs unproven cause.
- [ ] Verdicts: `ASR_BATCH_CAUSAL_EXPERIMENT`, `ASR_ENVIRONMENT_ISOLATION`; prereg path; no root-cause claim beyond evidence.

## 4. F06 — Native vLLM truncation/empty anomaly audit: exact numbers to fill

**Why pending:** at draft cut F06 files exist only as audit/sensitivity intermediates (`SENSITIVITY_CAP8192.json`, `SENSITIVITY_CAP_CONTEXTFILL.json`, `REPRODUCTION_FROZEN.json`, `anomaly_enumeration.*`, `FROZEN_INPUT_AUDIT.json`); no `V16_F06_NATIVE_REPORT.md`. Do not cite those as results.

- [ ] Enumerate all 8 candidates with 4/4 truncation and 4 candidates with empty output; the selected-cohort cases (2 truncated, 1 empty); exact slot IDs and counts.
- [ ] Root cause category per slot: model recognition failure vs song content issue vs evaluator engineering defect; evidence per category (audio integrity, preprocessing, effective length, language/lyrics match, prompt construction, ASR context length, max tokens, loops, EOS, weird chars, normalization, phoneme conversion, empty handling).
- [ ] Frozen-protocol exact reproduction: how many of the anomaly slots reproduced; exact observed values (token counts, etc.).
- [ ] Sensitivity (clearly exploratory): larger decode cap, correct audio segmentation, long-audio handling, adapted stopping; what fixes what; never overwrite frozen records.
- [ ] Formal impact: defect affecting formal results? If yes: new evaluator identity, full 384×4 Native PER rerun estimate and decision; no cherry-pick replacement.
- [ ] Verdict: `NATIVE_PER_ANOMALY_AUDIT`; residual limits.

## 5. F07 — Expanded R/B HIP fused-quantization ablation: exact numbers to fill

**Why pending:** at draft cut F07 had only prereg/plan (`PREREGISTRATION_V16_F07.json`, `slot_plan.json`, `prompt_catalog.json`, `trajectories.json`); no results. `R_B_PERFORMANCE_ABLATION` is PENDING in MISSION_STATUS.

- [ ] Sample counts by group: 1024 fixed budget >=20 pairs; 2048 >=20; 4096 >=12; natural >=24 pairs at >=12 prompts; fixed-trajectory replays >=8 independent real trajectories. Distinct prompts and zh/en mix; report actual counts and exclusions.
- [ ] Primary: per group ratio-of-sums (R/B), paired median ratio, time reduction %, saved seconds, 20,000 bootstrap resamples 95% CI (prompt-clustered/stratified as predeclared); R_legacy baseline vs B HIP fused; R_exact separate digit only.
- [ ] Secondary: stage ratios (ABC / Semantic / AR / NAR / VAE), mean token/audio lengths, equal-token / equal-sequence / fixed-trajectory endpoints separately; warmup excluded per predeclared rule; dispatch proof per row; GPU memory dedicated/shared correct; any inconclusive group.
- [ ] Fixed-trajectory: >=8 independent real trajectories, same token sequence (verify token/prefix hashes, step counts), kernel latency / quant latency / INT8 GEMV latency / AR step latency P50/P95 and total replay time; instrumentation separate.
- [ ] Verdict `R_B_PERFORMANCE_ABLATION`; does not change B0 production decision.

## 6. F09 / F11 / F12 inputs still missing

- [ ] v1.6 `FINAL_ACCEPTANCE.json` with all 23 gate names, gate counts and six judgements; current F `FINAL_ACCEPTANCE.json` is v1.5 (`schema yue2-v15-final-acceptance/1`, 18 gates, gate_counts 11 PASS / 5 FAIL / 1 PASS_WITH_SCOPE / 1 CANCELLED_BY_USER).
- [ ] Final gate counts computed from the post-F04–F07 v1.6 gate snapshot, not from the provisional `MISSION_STATUS.json` (currently 9 PASS / 1 PASS_WITH_SCOPE / 1 FAIL_UNRESOLVED_REFERENCE_INCONSISTENCY / 6 IN_PROGRESS / 6 PENDING = 23).
- [ ] Six final judgements: `ENGINEERING_BLOG_READY` (now PENDING), `FOUR_METRIC_SCIENTIFIC_VALIDATION` (now PASS_WITH_SCOPE), `INT8_NUMERICAL_QUALIFICATION` (now NO_GO), `VAE_NUMERICAL_QUALIFICATION` (IN_PROGRESS), `AMD_EDITORIAL_REVIEW_READY` (PENDING), `FULL_FIVE_METRIC_WSB` (NOT_COMPLETED).
- [ ] Figures 9–11 (missing at draft cut; 9 of 12 present: fig01–fig08 + fig12). 12-figure manifest + CSV + plot scripts complete.
- [ ] `V16_F11` claim ledger audit (`BLOG_CLAIMS_AUDITED` PENDING); final top-level docs replacement (v1.6 versions must overwrite the v1.5 copies only via lead).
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
| I-06 | **Stale narrative in `MISSION_STATUS.json` / `RECOVERY_CHECKPOINT.json`:** completed text mentions "F11 figures2/3/4/12" (round 1 only) while the filesystem now has 9 figures (fig01–08 + fig12); also mentions F06 `cap8192/contextfill no fix` while `NATIVE_PER_ANOMALY_AUDIT` is IN_PROGRESS and no F06 report exists. | Do not cite narrative as results; use file listing/figures manifest for figure count, and only the report for F06. Flag for lead to refresh status text. |
| I-07 | **v1.5 claims superseded by v1.6 evidence:** V15-NUM-07 ("B1 never acquired GPU lock, no B1 number"), V15-NUM-04 tie numbers (0.961738 / step 210), V15-NUM-03 (extended residual unmeasured), old `winner_changes` fallback cells and old RTF `selected` column. | Replace with V16-F01/F02/F10 claims. Keep old values only as explicitly labelled history. |
| I-08 | **F10 `selected_v16_final` equals `selected_v15_native`** because no production change was accepted; it is derived from the current F candidate table, not hardcoded. | If any F04–F07/F09 production change were adopted, the RTF cohort column must be re-derived; as of this cut B0 is production. |
| I-09 | **F08 graph evidence is inherited v1.5 instrumented-worker evidence** (recomputed in v1.6), and its report says to rerun if F03/B2 or VAE production changes are adopted. | Valid because B0 production kept; retains hook-level-only scope. Pending F04 VAE changes may affect this conditional (resolve with F09). |
| I-10 | **F10 report says `MANIFEST_SHA256.txt` / `PUBLICATION_MANIFEST.json` are inherited v1.5-path manifests**, not rebuilt for the new v1.6 files; `F10` says old hashes `b3aaf4…` / `88fe4a…` are superseded. | Manifest/claim-audit gate is PENDING; F12 must rebuild manifests and re-verify. Do not claim a remote-verified v1.6 commit. |
| I-11 | **`MISSION_STATUS.json` is provisional as of 05:41:36Z and has a `current_phase` that is older than the live queue** (at 14:26 CST: `f04_vae_v0_s1` running, 26 pending, 1 running). | Draft statuses are explicitly provisional; no result depends on the live queue. Lead must refresh at final freeze. |
| I-12 | **v1.5 `FINAL_ACCEPTANCE.json` does not include v1.6 gate names/judgements** (`FOUR_METRIC_SCIENTIFIC_VALIDATION`, `INT8_NUMERICAL_QUALIFICATION`, `VAE_NUMERICAL_QUALIFICATION`, `AMD_EDITORIAL_REVIEW_READY`, `FULL_FIVE_METRIC_WSB` only exist in v1.6 `MISSION_STATUS.json`). | New v1.6 acceptance must define them; our draft quotes the provisional values and marks them PENDING where applicable. |
| I-13 | **Some old v1.5 docs quote the old `VAE decode 3.8%` / mismatched denominators**, the old top-1 numbers and the old "B1 not run" text; no auto-refresh exists. | C1–C8 corrections (`V16_F10_REPORT.md` §7, `CORRECTIONS_V16.json`) apply to every downstream text; this draft uses the corrected wording. |
| I-14 | **The F07 `CURRENT_ABLATION` baseline is v1.5**, not a v1.6 F07 result; the v1.6 `R_B_PERFORMANCE_ABLATION` must use the expanded pre-registered groups (>=20×1024, >=20×2048, >=12×4096, >=24 natural, >=8 trajectories). | Do not quote the v1.5 F10 speed numbers as v1.6 F07 results; label them inherited v1.5 baseline. |
| I-15 | **Some F04/F05/F06 intermediate files exist before reports** (see §2–§4). | Not evidence until report; no citation. Leave placeholders. |

## 8. Draft manifest and status (for lead hand-off)

Draft set (all under `F/analysis/f11_v16/drafts/`):

| file | content | state |
|---|---|---|
| `v16_final_report_zh_draft.md` | Chinese integrated draft + 20-question answer skeleton | DRAFT, F04–F07 placeholders |
| `v16_technical_report_en_draft.md` | English technical report draft | DRAFT, F04–F07 placeholders |
| `v16_blog_claims_draft.md` | v1.6 claim ledger (V16-*), blocklist, corrections | DRAFT |
| `v16_reproduce_draft.md` | reproduction guide for completed v1.6 evidence | DRAFT |
| `v16_limitations_draft.md` | limitations and reader objections | DRAFT |
| `v16_author_review_draft.md` | contribution boundary / permits / open questions to authors & AMD | DRAFT |
| `v16_pending_inputs.md` | this file — authoritative pending list + inconsistencies | DRAFT |

No top-level file, no E/D file and no lead-owned file was modified. All work is CPU-only (no GPU used).

*End of pending inputs / inconsistency list (draft cut). Re-issue after F04–F07 delivery.*
