# F11 v1.6 draft set — reading order and status

**Status: DRAFT — F04 + F05 + F06 + F07 integrated; evidence workstreams complete; F09/F12 lead-pending. NOT FROZEN and NOT_READY_FOR_RC. Not final acceptance; not for publication.**
**Draft cut:** 2026-12-27 ~21:11Z (2026-12-28 05:11 CST; F04 11:23:23Z, F06 11:28:14Z, F05 gate verdicts 15:50:00Z, F07 report 21:11:17Z / verdict 21:10:35Z, all integrated); figure manifest 15:58:18Z; companion docs drafted 2026-12-28 ~01:40 CST (17:40Z) while F07 ran. · **Campaign:** `YUE2-INT8-1.6-RX7900XTX-BLOG-FINAL` · **Branch:** `validation/yue2-int8-v16-blog-final` (base `452b5c3ce5d098576ff98f460c84f54272be03f5`)
**Evidence root:** `F = /home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final`

Read in this order:

1. `v16_pending_inputs.md` — the authoritative pending-fill list, companion-doc placeholder subfields, and draft-cut inconsistencies (23 inconsistencies after F04/F05/F06/F07 integration). Read this first: it defines every placeholder.
2. `v16_blog_claims_draft.md` — v1.6 claim ledger (V16-* IDs), statuses, hard blocklist, F10 corrections, superseded v1.5 claims; F07 claims in §1.9.
3. `v16_blog_evidence_freeze_draft.md` — pre-freeze claim/evidence scope, claim count/status roll-up, anchor and commit placeholders for final F12, and what must not be claimed.
4. `v16_evidence_index_draft.md` — claim family → report → raw data → recompute script → fixed-path placeholder, covering F00–F12 (F04/F05/F06/F07 complete; F09/F12 pending).
5. `v16_release_candidate_draft.md` — RC checklist, manifest / remote verification / PR placeholders and current blockers (NOT_READY_FOR_RC).
6. `v16_final_report_zh_draft.md` — Chinese integrated report with the 20-question answer skeleton.
7. `v16_technical_report_en_draft.md` — English technical report (same 20 questions in English).
8. `v16_limitations_draft.md` — limitations and anticipated reviewer objections.
9. `v16_reproduce_draft.md` — CPU/GPU reproduction entry points for the completed v1.6 evidence.
10. `v16_author_review_draft.md` — contribution boundary, licences, questions for YuE2 authors and AMD.
11. `v16_drafts_manifest.json` — file sizes, SHA-256, placeholder counts for all current .md drafts.

## What is complete in this draft

- F00 baseline; F01 B1 execution + independent R_oracle + numeric matrix; F02 step-27 root cause, tie correction, repeatability, 3 independent trajectories; F03 B2 candidate and NOT ADOPTED; **F04 VAE complete 24-prompt/48-latent pairing, numerics, repeatability, timing, winner stability, p105 RCA**; **F05 ASR (both gates PASS; `OMP_NUM_THREADS` single-machine mechanism; inner batch causal; B8 not H; A_I8_full NOT_COMPLETED; H↔D UNPROVEN; no remediation)**; **F06 native anomaly audit (12 slots; `F06_V16_COMPLETE_NO_EVALUATOR_DEFECT`; 8 loops + 4 empties; no evaluator defect; no rerun)**; **F07 R/B ablation (`R_B_PERFORMANCE_ABLATION=PASS`; 76 pairs / 152 rows; fixed 1024 1.1632×, 2048 1.1817×, 4096 1.2006×; natural 1.0784× CI includes 1.0; overall 1.1164×; replay 1.2115×; recommended `INT8_PRODUCTION_PERFORMANCE=PASS_WITH_SCOPE`)**; F08 warmup-excluded graph recompute; F10 repairs, RTF cohorts, second CPU validator; F11 **12/12 figures**; inherited v1.5 native-PER four-metric baseline and RTF.

## What is pending (placeholders only — no number)

- **F09** v1.6 FINAL_ACCEPTANCE (23 gates, six judgements); **F11** claim audit; **F12** publication and remote verification.
- Additional F09/F12 anchor fields are listed in `v16_pending_inputs.md` §1.1: `FINAL_COMMIT_SHA`, `PR_HEAD_SHA`, `PR_URL`, `MANIFEST_SHA256`, `MANIFEST_ENTRY_COUNT`, `FIXED_PATH_PREFIX`, `REMOTE_VERIFICATION`, `REMOTE_VERIFICATION_SHA`, `FINAL_FREEZE_DATE`. They are all still placeholders.
- Every pending field is written `[[PENDING-F09/F12: ...]]`; no PENDING-F07 placeholder token remains. Do not fill a placeholder from an in-flight file/log, an inherited v1.5 number, or an estimate.

## Hard rules for this draft set

- Work was restricted to `F/analysis/f11_v16/drafts/`. No top-level F file, no E or D file, no lead-owned file was modified. No GPU used.
- B0 production kept; no candidate passes both R_exact and R_oracle; no blanket INT8 numerical PASS; four-metric scope only; Q3O CANCELLED_BY_USER.
- `MISSION_STATUS.json` (as_of 2026-12-27T05:41:36Z) is provisional and still pre-F04/F05/F06/F07; F04 verdicts are taken from `V16_F04_VAE_REPORT.md` §0, the F06 verdict from `F06_V16_VERDICT.json`, F05 gates from `GATE_VERDICTS_F05.json` and F07 from `V16_F07_VERDICT.json`. Updated gate count (using draft recommendation `INT8_PRODUCTION_PERFORMANCE=PASS_WITH_SCOPE`): **14 PASS / 2 PASS_WITH_SCOPE / 1 PASS_WITH_DEVIATION / 1 FAIL_UNRESOLVED_REFERENCE_INCONSISTENCY / 1 NOT_CLEAN / 1 F06_V16_COMPLETE_NO_EVALUATOR_DEFECT / 0 IN_PROGRESS / 3 PENDING**. `F/FINAL_ACCEPTANCE.json` is the v1.5 baseline (18 gates) and must not be quoted as v1.6.
- F07 delivered: `R_B_PERFORMANCE_ABLATION=PASS`; natural CI includes 1.0 → no clear natural-length speedup; fixed 1024/2048/4096 clear; overall 1.1164×; replay 1.2115×; `INT8_PRODUCTION_PERFORMANCE=PASS_WITH_SCOPE` is a draft recommendation pending lead/F09 — not plain PASS / all-green. F04: numeric PASS but `VAE_NUMERICAL_QUALIFICATION=NOT_CLEAN`. F05: both gates PASS; OMP single-machine mechanism; B8 not H; A_I8_full NOT_COMPLETED; H↔D UNPROVEN; no remediation. F06: `F06_V16_COMPLETE_NO_EVALUATOR_DEFECT`; no evaluator defect; no rerun; anomalies retained; sensitivity exploratory only.
- **12/12 figures is not a claim audit:** `BLOG_CLAIMS_AUDITED` remains PENDING. **NOT_FROZEN** (see freeze doc) and **NOT_READY_FOR_RC** (see RC doc) remain current.

*End of README.*
