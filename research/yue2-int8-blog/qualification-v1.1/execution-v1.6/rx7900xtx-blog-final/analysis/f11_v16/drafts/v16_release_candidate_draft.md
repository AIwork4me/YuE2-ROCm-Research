# RELEASE CANDIDATE — YuE2 INT8 H128 v1.6 F11 draft (RC STATUS: NOT_READY)

**State: PRE-RC CHECKLIST — `NOT_READY_FOR_RC` — F07 delivered and integrated; F09 and F12 are pending. Nothing in this file is a release announcement, a fixed anchor, a manifest receipt or a remote-verification claim.**

- **Campaign:** `YUE2-INT8-1.6-RX7900XTX-BLOG-FINAL`
- **Branch / base:** `validation/yue2-int8-v16-blog-final` / `452b5c3ce5d098576ff98f460c84f54272be03f5` (PR #57 head)
- **Evidence root (F):** `/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final`
- **Draft cut:** 2026-12-27 ~21:11Z (F04/F05/F06/F07); figures 15:58:18Z; companion docs added 2026-12-28 ~01:40 CST (17:40Z) while F07 ran.
- **Current observed local HEAD (not anchor):** `13e7de4a611a2d5de2b7ca8a9c8e858a05940a9b`; worktree has uncommitted v1.6 edits. Interim PR #58 is recorded in `RECOVERY_CHECKPOINT.json`. Neither is a final anchor.
- **Authoritative companions:** `v16_blog_evidence_freeze_draft.md`, `v16_evidence_index_draft.md`, `v16_blog_claims_draft.md`, `v16_pending_inputs.md`, `v16_drafts_manifest.json`.

## 0. RC decision record

| field | at this cut | required final value |
|---|---|---|
| RC state | **`NOT_READY_FOR_RC`** | `RC_READY` only after §2 is all satisfied |
| Evidence freeze | **NOT_FROZEN** | `[[PENDING-F09/F12: FINAL_FREEZE_DATE]]`; see freeze doc |
| F07 | **COMPLETE** — `R_B_PERFORMANCE_ABLATION=PASS`; 76 pairs/152 rows; 152/152 dispatch; 8/8 replay | `V16_F07_VERDICT.json`; `V16-F07-01..16` |
| F09 final acceptance | absent (v1.5 baseline only) | **`[[PENDING-F09/F12: FINAL_ACCEPTANCE]]`** |
| Final content commit / anchor | not set | **`[[PENDING-F09/F12: FINAL_COMMIT_SHA]]`** |
| Final PR | interim PR #58 only; not final | **`[[PENDING-F09/F12: PR_URL]]`**; **`[[PENDING-F09/F12: PR_HEAD_SHA]]`** |
| Final manifest | inherited v1.5-path manifests only | **`[[PENDING-F09/F12: MANIFEST_SHA256]]`**; **`[[PENDING-F09/F12: MANIFEST_ENTRY_COUNT]]`** |
| Final remote verification | not run for v1.6 | **`[[PENDING-F09/F12: REMOTE_VERIFICATION]]`**; **`[[PENDING-F09/F12: REMOTE_VERIFICATION_SHA]]`** |
| Final publication | not delivered | **`[[PENDING-F09/F12: PUBLICATION]]`** |
| Fixed path prefix | not set | **`[[PENDING-F09/F12: FIXED_PATH_PREFIX]]`** |

## 1. Current snapshot (why not an RC yet)

- **Completed and integrated:** F00 baseline; F01/F02/F03; F04 VAE (24 prompts / 48 real latents / 96 arms); F05 ASR (both ASR gates PASS); F06 native anomaly audit (`F06_V16_COMPLETE_NO_EVALUATOR_DEFECT`); **F07 R/B ablation (`R_B_PERFORMANCE_ABLATION=PASS`)**; F08 graph recount; F10 repairs/recompute; F11 figures 12/12; four-metric inherited baseline.
- **Gate snapshot at this cut (draft, post-F07/pre-F09; using the `INT8_PRODUCTION_PERFORMANCE=PASS_WITH_SCOPE` recommendation):** **14 PASS / 2 PASS_WITH_SCOPE / 1 PASS_WITH_DEVIATION / 1 FAIL_UNRESOLVED_REFERENCE_INCONSISTENCY / 1 NOT_CLEAN / 1 F06_V16_COMPLETE_NO_EVALUATOR_DEFECT / 0 IN_PROGRESS / 3 PENDING = 23**. `BLOG_CLAIMS_AUDITED`, `GITHUB_PUBLISHED`, `REMOTE_VERIFIED` = PENDING; `INT8_PRODUCTION_PERFORMANCE=PASS_WITH_SCOPE` is a draft recommendation pending lead/F09.
- **Six judgements:** `ENGINEERING_BLOG_READY=PENDING`; `FOUR_METRIC_SCIENTIFIC_VALIDATION=PASS_WITH_SCOPE`; `INT8_NUMERICAL_QUALIFICATION=NO_GO`; `VAE_NUMERICAL_QUALIFICATION=NOT_CLEAN`; `AMD_EDITORIAL_REVIEW_READY=PENDING`; `FULL_FIVE_METRIC_WSB=NOT_COMPLETED`.
- **Claims:** **106 active claim rows in 13 families**; 6 `V16-PEND-*` rows (F04/F05/F06/F07 retired; F09/F12 pending); F07 claims V16-F07-01..16.
- **Figures:** 12/12 present per `analysis/f11_v16/figures/FIGURES_MANIFEST.json` (updated 15:58:18Z; 86 files, 58 chart_data, 3 plot scripts). Figure existence does not settle `BLOG_CLAIMS_AUDITED`.
- **Stale-state blocker:** `MISSION_STATUS.json` is still the 05:41:36Z pre-F04/F05/F06/F07 snapshot; top-level F docs are still v1.5 snapshots; current manifests are inherited v1.5-path. F09/F12/lead must replace these before any RC claim.
- **F07 delivered:** `R_B_PERFORMANCE_ABLATION=PASS`; 76 pairs / 152 rows; 152/152 dispatch; 8/8 replay; 48,888 timed steps; fixed 1024/2048/4096 clear, natural CI includes 1.0, overall 1.1164×, replay 1.2115×; 0 design deviations/exclusions; 5 incidents recorded. `INT8_PRODUCTION_PERFORMANCE=PASS_WITH_SCOPE` is a draft recommendation; lead/F09 confirm.

## 2. RC gate criteria (all must be satisfied)

| # | criterion | state at this cut | evidence / placeholder |
|---|---|---|---|
| RC-01 | Base anchor and branch preserved | PASS (base fixed) | `452b5c3ce5d098576ff98f460c84f54272be03f5`; branch `validation/yue2-int8-v16-blog-final` |
| RC-02 | F00–F07, F08, F10 completed with reports + claims | PASS at cut | `v16_evidence_index_draft.md` §1–2 |
| RC-03 | F07 delivered; `V16-F07-01..16` claims added; F07 checklist closed | **PASS** | `V16_F07_ABLATION_REPORT.md`; `V16_F07_VERDICT.json`; claims §1.9 |
| RC-04 | `R_B_PERFORMANCE_ABLATION` and `INT8_PRODUCTION_PERFORMANCE` final verdicts | **R_B=PASS; INT8 recommendation PASS_WITH_SCOPE pending lead/F09** | `V16_F07_VERDICT.json`; F09 `[[PENDING-F09/F12: FINAL_ACCEPTANCE]]` |
| RC-05 | v1.6 `FINAL_ACCEPTANCE.json` exists with 23 gate names, counts, six final judgements | **PENDING** | `[[PENDING-F09/F12: FINAL_ACCEPTANCE]]` |
| RC-06 | `BLOG_CLAIMS_AUDITED` gate accepted with all numeric audit FAIL/MISSING dispositions recorded | **PENDING** | `CLAIM_NUMERIC_AUDIT*.md` inputs exist; gate not set |
| RC-07 | Claim ledger frozen: all claim IDs/statuses/counts match evidence index; no pending claim tokens outside approved registry | **DRAFT** (106 active claims; 13 families) | `v16_blog_claims_draft.md`; `v16_evidence_index_draft.md` |
| RC-08 | F11 deliverables complete: reports, 12/12 figures/chart data, claim ledger, limitations, author review, evidence index, freeze record, reproduce guide | **DRAFT** | current draft set; `v16_drafts_manifest.json`; figures manifest |
| RC-09 | Final anchor fields set: content commit, PR head, PR URL | **NOT SET** | `[[PENDING-F09/F12: FINAL_COMMIT_SHA]]`; `[[PENDING-F09/F12: PR_URL]]`; `[[PENDING-F09/F12: PR_HEAD_SHA]]` |
| RC-10 | Manifest rebuilt from final tree: `MANIFEST_SHA256.txt` + `PUBLICATION_MANIFEST.json`; hash/size/entry count recorded; no inherited v1.5 manifests quoted | **PENDING** | `[[PENDING-F09/F12: MANIFEST_SHA256]]`; `[[PENDING-F09/F12: MANIFEST_ENTRY_COUNT]]` |
| RC-11 | Clean clone at fixed SHA; independent CPU recompute; link/secret/duplicate checks; 0 mismatch/missing/extra; receipt saved | **PENDING** | `[[PENDING-F09/F12: REMOTE_VERIFICATION]]`; `[[PENDING-F09/F12: REMOTE_VERIFICATION_SHA]]` |
| RC-12 | `GITHUB_PUBLISHED` and `REMOTE_VERIFIED` final verdicts recorded; `PUBLICATION` record filled | **PENDING** | `[[PENDING-F09/F12: PUBLICATION]]` |
| RC-13 | Top-level v1.5 docs replaced by accepted v1.6 versions (lead only); stale `MISSION_STATUS`/RECOVERY narrative refreshed | **PENDING** | lead action; not in this draft set |
| RC-14 | Every unresolved placeholder replaced from delivered report/acceptance/receipt; no placeholder remains in final docs | **PENDING** | `v16_pending_inputs.md` |
| RC-15 | Lead records final freeze date and freeze state FROZEN | **NOT SET** | `[[PENDING-F09/F12: FINAL_FREEZE_DATE]]` |

**Non-PASS gates are not a blocker to a truthful RC.** RC readiness means the final record is accurate, complete and reproducible — not that every gate is PASS. It is forbidden to convert `INT8_ACTIVATION_NUMERICS=FAIL_UNRESOLVED_REFERENCE_INCONSISTENCY`, `VAE_NUMERICAL_QUALIFICATION=NOT_CLEAN`, `VAE_WINNER_STABILITY=NOT_CLEAN`, `VAE_REPEATABILITY=PASS_WITH_DEVIATION`, `INT8_NUMERICAL_QUALIFICATION=NO_GO`, or `F06_V16_COMPLETE_NO_EVALUATOR_DEFECT` into generic PASS wording.

## 3. Release candidate checklist (execute in this order)

### 3.1 Evidence and claims closure

- [x] F07 report delivered; F07 claim IDs/count fixed (V16-F07-01..16; 106 active claims); all F07 placeholders filled from the report; 5 incidents documented.
- [ ] `R_B_PERFORMANCE_ABLATION=PASS` is confirmed; lead/F09 must confirm the `INT8_PRODUCTION_PERFORMANCE=PASS_WITH_SCOPE` recommendation and record all 23 gate verdicts from F09 `FINAL_ACCEPTANCE`, not from stale `MISSION_STATUS.json`.
- [ ] Claim counts recomputed; this freeze doc and evidence index agree with the claim ledger; no orphan claim IDs; all numeric audit notes dispositioned; `BLOG_CLAIMS_AUDITED` decided.
- [ ] Final F11 docs set complete: 7 original drafts + three companions + `v16_pending_inputs.md` + `README_DRAFTS.md`; 12/12 figure manifest accepted; no unresolved draft-state disclaimer needed except where findings remain.

### 3.2 Anchor and manifest closure (F12)

- [ ] Final commit exists and worktree is clean; record `[[PENDING-F09/F12: FINAL_COMMIT_SHA]]` (content anchor) and `[[PENDING-F09/F12: PR_HEAD_SHA]]`.
- [ ] Confirm `[[PENDING-F09/F12: PR_URL]]`; new PR stacked on the branch containing PR #57 (`452b5c3…`); no force push; no merge.
- [ ] Rebuild publication manifest from the final tree; record `[[PENDING-F09/F12: MANIFEST_SHA256]]` and `[[PENDING-F09/F12: MANIFEST_ENTRY_COUNT]]`; old inherited v1.5 manifest hashes are not quoted as v1.6.
- [ ] Replace all `[[PENDING-F09/F12: FIXED_PATH_PREFIX]]` links with the final blob URL; verify file existence and SHA-256 match against local files.

### 3.3 Clean-clone and remote verification closure (F12)

- [ ] Clean clone at `[[PENDING-F09/F12: FINAL_COMMIT_SHA]]`; record clone path and commit in `[[PENDING-F09/F12: REMOTE_VERIFICATION]]`; record verified SHA in `[[PENDING-F09/F12: REMOTE_VERIFICATION_SHA]]`.
- [ ] Re-run the independent recompute / manifest checks (winner/RTF/historical errors/VAE timing/graph replay/CI/blog links/tests); record outcome; 0 mismatch/missing/extra.
- [ ] Record final `GITHUB_PUBLISHED` and `REMOTE_VERIFIED` verdicts in `[[PENDING-F09/F12: FINAL_ACCEPTANCE]]`; complete `[[PENDING-F09/F12: PUBLICATION]]`.

### 3.4 Freeze and sign-off closure

- [ ] F09 final `FINAL_ACCEPTANCE` carries all 23 gate names, final counts, all six judgements, 12/12 figures and claim-audit result.
- [ ] Lead records `[[PENDING-F09/F12: FINAL_FREEZE_DATE]]`; freeze doc state changes to FROZEN; stale top-level docs only then replaced.
- [ ] Final answer to reviewers contains no placeholder token and no claim absent from the ledger; limit list and blocklist remain attached.

## 4. Manifest / remote / PR fields to fill (single authoritative register)

| placeholder | what must be filled | source | validation |
|---|---|---|---|
| `[[PENDING-F09/F12: FINAL_COMMIT_SHA]]` | final content anchor commit SHA | final git commit / F12 record | clean worktree; commit ancestry includes base; clean clone at this SHA |
| `[[PENDING-F09/F12: PR_HEAD_SHA]]` | final PR head SHA | PR record | equals final content SHA or recorded PR head; no force push |
| `[[PENDING-F09/F12: PR_URL]]` | final PR URL | PR record | PR is stacked on branch from PR #57; not merged |
| `[[PENDING-F09/F12: MANIFEST_SHA256]]` | rebuilt manifest digest | `MANIFEST_SHA256.txt` / `PUBLICATION_MANIFEST.json` | matches final tree |
| `[[PENDING-F09/F12: MANIFEST_ENTRY_COUNT]]` | manifest entry count | manifest record | equals entry count; exclusions disclosed |
| `[[PENDING-F09/F12: FIXED_PATH_PREFIX]]` | URL prefix at final commit | F12 anchor | every evidence link resolves; SHA-256 matches local |
| `[[PENDING-F09/F12: REMOTE_VERIFICATION]]` | remote verification receipt (build/result) | F12 `REMOTE_VERIFICATION.json` | clean clone + recompute PASS; 0 mismatch/missing/extra |
| `[[PENDING-F09/F12: REMOTE_VERIFICATION_SHA]]` | SHA verified by receipt | remote verification record | equals final content SHA |
| `[[PENDING-F09/F12: FINAL_ACCEPTANCE]]` | v1.6 final 23-gate snapshot | F09 `FINAL_ACCEPTANCE.json` | 23 gate names; counts; six judgements; figure count; claim audit |
| `[[PENDING-F09/F12: PUBLICATION]]` | publication record (commit/manifest/PR/remote) | F12 record | consistent with all fields above |
| `[[PENDING-F09/F12: FINAL_FREEZE_DATE]]` | UTC freeze timestamp | lead freeze record | only after all §2 items pass |

## 5. Stop conditions

- Do **not** call this a release candidate, final report, accepted snapshot, verified commit or publication while `NOT_READY_FOR_RC` stands and any placeholder above remains.
- Do **not** say "all gates PASS" at any point; never launder FAIL/NOT_CLEAN/PASS_WITH_SCOPE/PASS_WITH_DEVIATION or the F06 verdict. Do not cite v1.5 `FINAL_ACCEPTANCE` as v1.6.
- Use F07 only through **V16-F07-01..16**; do not claim blanket speedup, clear natural-length speedup, token-matched all groups, or quant 6.6567× as end-to-end; do not fill F09/F12 fields from estimates, chat messages or a dirty tree.
- If a final report, claim or audit defect appears after freeze, stop RC promotion, open a new claim revision, re-hash/re-manifest/re-verify; do not silently edit frozen files.
- If the final record cannot be made consistent, publish nothing: a truthful draft checker is preferable to a false RC.

## 6. Current blocking reasons (short)

1. F09 v1.6 `FINAL_ACCEPTANCE` does not exist; gate counts/judgements are draft; `MISSION_STATUS` is the 05:41:36Z pre-F04/F05/F06/F07 snapshot (stale).
2. F12 anchor, manifest, clean-clone and remote verification do not exist; final PR is not recorded; current PR #58 is interim only.
3. `BLOG_CLAIMS_AUDITED` remains PENDING; top-level v1.5 docs still need lead replacement.
4. `INT8_PRODUCTION_PERFORMANCE=PASS_WITH_SCOPE` is only the draft recommendation pending lead/F09; `ENGINEERING_BLOG_READY` and `AMD_EDITORIAL_REVIEW_READY` remain PENDING; no final 23-gate snapshot exists.
5. F07 is delivered (`R_B_PERFORMANCE_ABLATION=PASS`) but its normal-length group is inconclusive (CI includes 1.0); no blanket speedup claim is allowed. `FULL_FIVE_METRIC_WSB=NOT_COMPLETED` and `INT8_NUMERICAL_QUALIFICATION=NO_GO` remain.

*End of release candidate checklist. NOT_READY_FOR_RC. Do not quote; fill only from final reports and receipts.*
