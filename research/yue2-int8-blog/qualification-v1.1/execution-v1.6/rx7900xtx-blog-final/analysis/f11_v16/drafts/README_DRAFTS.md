# F11 v1.6 draft set — reading order and status

**Status: DRAFT — pre-F04/F05/F06/F07. Not final acceptance; not for publication.**
**Draft cut:** 2026-12-27 ~06:30Z (14:30 CST) · **Campaign:** `YUE2-INT8-1.6-RX7900XTX-BLOG-FINAL` · **Branch:** `validation/yue2-int8-v16-blog-final` (base `452b5c3ce5d098576ff98f460c84f54272be03f5`)
**Evidence root:** `F = /home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final`

Read in this order:

1. `v16_pending_inputs.md` — the authoritative pending-fill list and 15 draft-cut inconsistencies. Read this first: it defines every placeholder.
2. `v16_blog_claims_draft.md` — v1.6 claim ledger (V16-* IDs), statuses, hard blocklist, F10 corrections, superseded v1.5 claims.
3. `v16_final_report_zh_draft.md` — Chinese integrated report with the 20-question answer skeleton.
4. `v16_technical_report_en_draft.md` — English technical report (same 20 questions in English).
5. `v16_limitations_draft.md` — limitations and anticipated reviewer objections.
6. `v16_reproduce_draft.md` — CPU/GPU reproduction entry points for the completed v1.6 evidence.
7. `v16_author_review_draft.md` — contribution boundary, licences, questions for YuE2 authors and AMD.
8. `v16_drafts_manifest.json` — file sizes, SHA-256, placeholder counts.

## What is complete in this draft

- F01 B1 execution + independent R_oracle + numeric matrix; F02 step-27 root cause, tie correction, repeatability, 3 independent trajectories; F03 B2 candidate and NOT ADOPTED; F08 warmup-excluded graph recompute; F10 repairs, RTF cohorts, second CPU validator; F11 figures 1–8 and 12; inherited v1.5 native-PER four-metric baseline and RTF.

## What is pending (placeholders only — no number)

- **F04** VAE complete pairing/numerics/repeatability/winner stability; **F05** ASR batch 1/2/4/8 and environment isolation; **F06** native anomaly audit; **F07** expanded R/B ablation; **F09** v1.6 FINAL_ACCEPTANCE (23 gates); **F11** figures 9–11 and claim audit; **F12** publication and remote verification.
- Every pending field is written `[[PENDING-F0x: ...]]`. Do not fill it from an in-flight file/log, an inherited v1.5 number, or an estimate.

## Hard rules for this draft set

- Work was restricted to `F/analysis/f11_v16/drafts/`. No top-level F file, no E or D file, no lead-owned file was modified. No GPU used.
- B0 production kept; no candidate passes both R_exact and R_oracle; no blanket INT8 numerical PASS; four-metric scope only; Q3O CANCELLED_BY_USER.
- `MISSION_STATUS.json` (as_of 2026-12-27T05:41:36Z) is provisional. `F/FINAL_ACCEPTANCE.json` is the v1.5 baseline (18 gates) and must not be quoted as v1.6.
- F04–F07 are not delivered; no PASS/FAIL/number may be inferred for them.

*End of README.*
