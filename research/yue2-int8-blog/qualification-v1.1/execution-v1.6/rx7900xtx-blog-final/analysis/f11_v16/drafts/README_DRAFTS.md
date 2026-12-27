# F11 v1.6 final evidence package — reading order and status

**Status: FINAL / FROZEN — F04 + F05 + F06 + F07 integrated; F09 final acceptance and F12 publication/remote verification recorded; six final judgements recorded; all placeholders filled. FINAL_ACCEPTANCE.json is the authoritative 23-gate snapshot (SNAPSHOT 2026-12-27T21:22:42Z; FREEZE 2026-12-27T21:50:00Z).**

- **Content anchor:** `1a86d9c60f688d7ce75c38d48f9fad6b04bcf9df` · **PR:** https://github.com/AIwork4me/YuE2-ROCm-Research/pull/58 · **Branch:** `validation/yue2-int8-v16-blog-final` · **Base:** `452b5c3ce5d098576ff98f460c84f54272be03f5` · **Manifest entries:** 1369
- **Fixed path prefix:** https://github.com/AIwork4me/YuE2-ROCm-Research/blob/1a86d9c60f688d7ce75c38d48f9fad6b04bcf9df/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final
- **Evidence root (F):** `/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final`

Read in this order:

1. `v16_pending_inputs.md` — closed pending register and inconsistency audit trail; all F04–F07 placeholders were filled and all F09/F12 fields are filled. Retained for audit.
2. `v16_blog_claims_draft.md` — final v1.6 claim ledger (V16-* IDs; 106 active claims in 13 families), statuses, hard blocklist (45), F10 corrections, superseded v1.5 claims; F07 claims in §1.9.
3. `v16_blog_evidence_freeze_draft.md` — final frozen claim/evidence scope, claim counts/statuses, anchor register and what must not be claimed.
4. `v16_evidence_index_draft.md` — claim family → report → raw data → recompute script → fixed path, covering F00–F12 (all delivered).
5. `v16_release_candidate_draft.md` — final RC checklist, manifest / remote verification / PR records and closure.
6. `v16_final_report_zh_draft.md` — Chinese final report with the 20-question answers.
7. `v16_technical_report_en_draft.md` — English technical report (same 20 questions in English).
8. `v16_limitations_draft.md` — limitations and anticipated reviewer objections.
9. `v16_reproduce_draft.md` — CPU/GPU reproduction entry points for the completed v1.6 evidence.
10. `v16_author_review_draft.md` — contribution boundary, licences, questions for YuE2 authors and AMD.
11. `v16_drafts_manifest.json` — file sizes, SHA-256, placeholder counts for all current .md files.

## Final result at a glance

- **Final gate count (23 gates): 17 PASS / 2 PASS_WITH_SCOPE / 1 PASS_WITH_DEVIATION / 1 FAIL_UNRESOLVED_REFERENCE_INCONSISTENCY / 1 NOT_CLEAN / 1 F06_V16_COMPLETE_NO_EVALUATOR_DEFECT.** `BLOG_CLAIMS_AUDITED=PASS`; `GITHUB_PUBLISHED=PASS`; `REMOTE_VERIFIED=PASS`.
- **Six judgements:** `ENGINEERING_BLOG_READY=YES_WITH_SCOPE`; `FOUR_METRIC_SCIENTIFIC_VALIDATION=PASS_WITH_SCOPE`; `INT8_NUMERICAL_QUALIFICATION=NO_GO`; `VAE_NUMERICAL_QUALIFICATION=NOT_CLEAN`; `AMD_EDITORIAL_REVIEW_READY=NO`; `FULL_FIVE_METRIC_WSB=NOT_COMPLETED`.
- **F00–F12:** F01 B1/oracle; F02 divergence; F03 B2; F04 VAE; F05 ASR batch/env; F06 native anomaly; F07 R/B ablation; F08 graph recount; F10 metric repair/RTF; F11 12/12 figures and reports; F12 publication/remote verification. B0 production kept; no blanket INT8 numerical PASS; four-metric scope only; Q3O CANCELLED_BY_USER.
- **F07:** `R_B_PERFORMANCE_ABLATION=PASS`; fixed 1024 1.1632×, 2048 1.1817×, 4096 1.2006×; natural 1.0784× CI [0.9403,1.1999] includes 1.0 → no clear speedup; overall 1.1164×; replay 1.2115×; `INT8_PRODUCTION_PERFORMANCE=PASS_WITH_SCOPE` accepted in FINAL_ACCEPTANCE.
- **Final acceptance:** `FINAL_ACCEPTANCE.json`; publication record: `PR #58 + final manifest/REMOTE_VERIFICATION.json`; `MANIFEST_SHA256` is recorded in `REMOTE_VERIFICATION.json.manifest_sha256`; `REMOTE_VERIFICATION_SHA` is `REMOTE_VERIFICATION.json.expected_sha`.

## Hard rules for this final package

- No top-level record was modified by this finalization pass beyond the authorized final docs; do not edit FINAL_ACCEPTANCE.json, MANIFEST/PUBLICATION/REMOTE JSON.
- B0 production kept; no candidate passes both R_exact and R_oracle; no blanket INT8 numerical PASS; four-metric scope only; Q3O CANCELLED_BY_USER.
- Final gate count and judgements are copied from `FINAL_ACCEPTANCE.json`; do not reintroduce pre-F09 counts or PENDING gates.
- 12/12 figures and `BLOG_CLAIMS_AUDITED=PASS`; all F09/F12 fields are filled. Zero placeholder tokens remain.

*End of README.*
