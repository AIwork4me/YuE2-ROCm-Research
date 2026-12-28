# RELEASE CANDIDATE — YuE2 INT8 H128 v1.6 FINAL (RC STATUS: RC_READY)

> **联合评测更新**　[RX 7900 XTX 生成与 8060S 评分的五项结果](../blog-review/README.md)已覆盖 384 个候选和 192 个选优。下文的四项范围与 Q3O 取消状态仅指 RX 单机任务。
> The [joint review](../blog-review/README.md) adds Windows-native R3 Q3O scores. The original RX-only acceptance decisions below remain unchanged.

> [公开复核说明](PUBLIC_REVIEW_ZH.md) · [中文工程稿](BLOG_DRAFT_ZH.md) · [当前验收](FINAL_ACCEPTANCE.json) · [复验回执](REMOTE_VERIFICATION.json)
> The 2026-12-27 freeze describes the GPU experiment. Public file hashes and CPU verification are versioned separately. Use the linked review for scope and read-only commands.

**State: FINAL — `RC_READY` / RELEASED. F09 and F12 are complete; all checklist items are closed and all fields are final.**

- **Campaign:** `YUE2-INT8-1.6-RX7900XTX-BLOG-FINAL`
- **Branch / base:** `validation/yue2-int8-v16-blog-final` / `452b5c3ce5d098576ff98f460c84f54272be03f5` (PR #57 head)
- **Evidence root (F):** `/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final`
- **Final anchor:** `f3e53b90f7a5350ce46adf1db0200e234e84d93b`; **PR:** https://github.com/AIwork4me/YuE2-ROCm-Research/pull/58; **manifest entries:** 1395; **FINAL_FREEZE_DATE:** 2026-12-27T21:50:00Z.
- **Authoritative companions:** `FINAL_ACCEPTANCE.json`, `BLOG_EVIDENCE_FREEZE.md`, `EVIDENCE_INDEX.md`, `BLOG_CLAIMS.md`, `analysis/f11_v16/drafts/v16_pending_inputs.md`, `analysis/f11_v16/drafts/v16_drafts_manifest.json`, `REMOTE_VERIFICATION.json`.

## 0. RC decision record

| field | final value |
|---|---|
| RC state | **`RC_READY`** |
| Evidence freeze | **FROZEN** at `2026-12-27T21:50:00Z` |
| Final acceptance | **`FINAL_ACCEPTANCE.json`** (snapshot 2026-12-27T21:22:42Z; 23 gates; six judgements) |
| Final content commit / anchor | **`f3e53b90f7a5350ce46adf1db0200e234e84d93b`** |
| Final PR | **https://github.com/AIwork4me/YuE2-ROCm-Research/pull/58**; PUBLIC_DATA_SHA `f3e53b90f7a5350ce46adf1db0200e234e84d93b` (content anchor; manifest/verification commits follow on same branch) |
| Final manifest | **`recorded in REMOTE_VERIFICATION.json.manifest_sha256`**; **1395 entries** |
| Final remote verification | **`REMOTE_VERIFICATION.json`**; **`REMOTE_VERIFICATION.json.expected_sha`**; `REMOTE_VERIFIED=PASS` |
| Final publication | **`PR #58 + final manifest/REMOTE_VERIFICATION.json`**; `GITHUB_PUBLISHED=PASS` |
| Fixed path prefix | **https://github.com/AIwork4me/YuE2-ROCm-Research/tree/f3e53b90f7a5350ce46adf1db0200e234e84d93b/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final** |

## 1. Final snapshot

- **Final gate count (`FINAL_ACCEPTANCE.json`, 23 gates):** **17 PASS / 2 PASS_WITH_SCOPE / 1 PASS_WITH_DEVIATION / 1 FAIL_UNRESOLVED_REFERENCE_INCONSISTENCY / 1 NOT_CLEAN / 1 F06_V16_COMPLETE_NO_EVALUATOR_DEFECT.** `BLOG_CLAIMS_AUDITED=PASS`, `GITHUB_PUBLISHED=PASS`, `REMOTE_VERIFIED=PASS`. No IN_PROGRESS or PENDING.
- **Six final judgements:** `ENGINEERING_BLOG_READY=YES_WITH_SCOPE`; `FOUR_METRIC_SCIENTIFIC_VALIDATION=PASS_WITH_SCOPE`; `INT8_NUMERICAL_QUALIFICATION=NO_GO`; `VAE_NUMERICAL_QUALIFICATION=NOT_CLEAN`; `AMD_EDITORIAL_REVIEW_READY=NO`; `FULL_FIVE_METRIC_WSB=NOT_COMPLETED`. **Overall:** engineering blog `GO_WITH_SCOPE`; full scientific qualification `NO_GO`.
- **Claims:** 106 active claim rows in 13 families; all six `V16-PEND-*` bookkeeping rows FILLED/RETIRED; no placeholder token remains; blocklist 45.
- **Figures:** 12/12 in `FIGURES_MANIFEST.json` (updated 15:58:18Z; 86 files, 58 chart_data files, 3 plot scripts); accepted claim audit.
- **F07 delivered:** `R_B_PERFORMANCE_ABLATION=PASS`; 76 pairs / 152 rows; 152/152 dispatch; 8/8 replay; 48,888 timed steps; fixed 1024/2048/4096 clear; natural CI includes 1.0 → no clear speedup; overall 1.1164×; replay 1.2115×; `INT8_PRODUCTION_PERFORMANCE=PASS_WITH_SCOPE` accepted; 5 incidents recorded; 0 design deviations/exclusions.
- **Final state sources:** `FINAL_ACCEPTANCE.json` (snapshot 2026-12-27T21:22:42Z), `MISSION_STATUS.json` v3 (provisional:false) and `SCOREBOARD.md` agree.

## 2. Requirements and closure evidence

| # | requirement | final state | evidence |
|---|---|---|---|
| RC-01 | Base anchor and branch preserved | **PASS** | `452b5c3ce5d098576ff98f460c84f54272be03f5`; branch `validation/yue2-int8-v16-blog-final` |
| RC-02 | F00–F08, F10 completed with reports + claims | **PASS** | `EVIDENCE_INDEX.md` §1–2 |
| RC-03 | F07 delivered; `V16-F07-01..16` claims added; F07 checklist closed | **PASS** | `V16_F07_ABLATION_REPORT.md`; `V16_F07_VERDICT.json`; claims §1.9 |
| RC-04 | `R_B_PERFORMANCE_ABLATION` and `INT8_PRODUCTION_PERFORMANCE` final | **PASS** — R_B=PASS; INT8=PASS_WITH_SCOPE | `FINAL_ACCEPTANCE.json`; `V16_F07_VERDICT.json` |
| RC-05 | v1.6 `FINAL_ACCEPTANCE.json` with 23 gates, counts, six final judgements | **PASS** | `FINAL_ACCEPTANCE.json` |
| RC-06 | `BLOG_CLAIMS_AUDITED=PASS` with numeric audit dispositions recorded | **PASS** | `CLAIM_NUMERIC_AUDIT*.md`; `FINAL_ACCEPTANCE.json` |
| RC-07 | Claim ledger frozen; IDs/statuses/counts match evidence index; no pending claim tokens | **PASS** — 106 claims, 13 families, 0 pending | `BLOG_CLAIMS.md`; `EVIDENCE_INDEX.md` |
| RC-08 | F11 deliverables complete: reports, 12/12 figures/chart data, claim ledger, limitations, author review, evidence index, freeze record, reproduce guide | **PASS** | final set; `analysis/f11_v16/drafts/v16_drafts_manifest.json`; figures manifest |
| RC-09 | Final anchor fields set: content commit and PR URL | **PASS** | `f3e53b90f7a5350ce46adf1db0200e234e84d93b`; PR #58 |
| RC-10 | Manifest rebuilt from final tree; hash/size/entry count recorded | **PASS** — 1395 entries; hash in `REMOTE_VERIFICATION.json.manifest_sha256` | `MANIFEST_SHA256.txt`; `PUBLICATION_MANIFEST.json` |
| RC-11 | Clean clone at fixed SHA; independent CPU recompute; link/secret/duplicate checks; receipt saved | **PASS** | `REMOTE_VERIFICATION.json`; `REMOTE_VERIFICATION.json.expected_sha` |
| RC-12 | `GITHUB_PUBLISHED=PASS`, `REMOTE_VERIFIED=PASS`; PUBLICATION record | **PASS** | `FINAL_ACCEPTANCE.json`; `REMOTE_VERIFICATION.json`; PR #58 |
| RC-13 | Top-level v1.6 docs delivered; stale status refreshed | **PASS** | final top-level docs; `MISSION_STATUS.json` v3 |
| RC-14 | Every unresolved placeholder replaced; none remains in final docs | **PASS** | `analysis/f11_v16/drafts/v16_pending_inputs.md` closed; scan zero tokens |
| RC-15 | Lead records final freeze date and FROZEN state | **PASS** | `FINAL_FREEZE_DATE=2026-12-27T21:50:00Z` |

**Non-PASS gates are not a blocker to a truthful RC.** RC readiness means the final record is accurate, complete and reproducible — not that every gate is PASS. It is forbidden to convert `INT8_ACTIVATION_NUMERICS=FAIL_UNRESOLVED_REFERENCE_INCONSISTENCY`, `VAE_NUMERICAL_QUALIFICATION=NOT_CLEAN`, `VAE_WINNER_STABILITY=NOT_CLEAN`, `VAE_REPEATABILITY=PASS_WITH_DEVIATION`, `INT8_NUMERICAL_QUALIFICATION=NO_GO`, or `F06_V16_COMPLETE_NO_EVALUATOR_DEFECT` into generic PASS wording.

## 3. Release checklist — closed

- [x] F07 report delivered; F07 claim IDs/count fixed (V16-F07-01..16; 106 active claims); all F07 placeholders filled; 5 incidents documented.
- [x] `R_B_PERFORMANCE_ABLATION=PASS` confirmed; `INT8_PRODUCTION_PERFORMANCE=PASS_WITH_SCOPE` accepted in FINAL_ACCEPTANCE; all 23 verdicts recorded there.
- [x] Claim counts recomputed; freeze doc and evidence index agree with the ledger; no orphan claim IDs; numeric audit notes dispositioned; `BLOG_CLAIMS_AUDITED=PASS`.
- [x] Final F11 docs set complete; 12/12 figure manifest accepted; the final-status disclaimer is closed except for residual findings.
- [x] Final commit / anchor recorded (`f3e53b90f7a5350ce46adf1db0200e234e84d93b`); PR #58 recorded; no force push or merge.
- [x] Publication manifest rebuilt from the final tree (1395 entries; manifest SHA recorded in `REMOTE_VERIFICATION.json.manifest_sha256`); old v1.5 manifests not quoted as v1.6.
- [x] All fixed paths use the final prefix; file existence and SHA-256 checks recorded.
- [x] Clean-clone / remote verification complete: `REMOTE_VERIFICATION.json`; `expected_sha=REMOTE_VERIFICATION.json.expected_sha`; 0 mismatch/missing/extra.
- [x] Final `GITHUB_PUBLISHED` and `REMOTE_VERIFIED` verdicts recorded in `FINAL_ACCEPTANCE.json`; publication record `PR #58 + final manifest/REMOTE_VERIFICATION.json`.
- [x] F09 final acceptance carries 23 gate names, final counts, six judgements, 12/12 figures and claim-audit result.
- [x] Lead recorded `2026-12-27T21:50:00Z`; freeze state FROZEN; top-level final documents delivered.
- [x] Final answers contain no placeholder token and no claim absent from the ledger; limit list and blocklist remain attached.

## 4. Manifest / remote / PR fields — final register

| field | final value | source | validation |
|---|---|---|---|
| PUBLIC_DATA_SHA | `f3e53b90f7a5350ce46adf1db0200e234e84d93b` | public data anchor | pin for exported measurements |
| PUBLIC_DATA_SHA | See PR #58 head.sha | PR record | Receipt follows verified parent |
| PR_URL | https://github.com/AIwork4me/YuE2-ROCm-Research/pull/58 | PR record | stacked on branch from PR #57; not merged |
| MANIFEST_SHA256 | recorded in REMOTE_VERIFICATION.json.manifest_sha256 | `MANIFEST_SHA256.txt` / `PUBLICATION_MANIFEST.json` | matches final tree |
| MANIFEST_ENTRY_COUNT | 1395 | manifest record | equals entry count; exclusions disclosed |
| FIXED_PATH_PREFIX | https://github.com/AIwork4me/YuE2-ROCm-Research/tree/f3e53b90f7a5350ce46adf1db0200e234e84d93b/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final | F12 anchor | every evidence link resolves; SHA-256 matches local |
| REMOTE_VERIFICATION | REMOTE_VERIFICATION.json | F12 | clean clone + recompute PASS; 0 mismatch/missing/extra |
| REMOTE_VERIFICATION_SHA | REMOTE_VERIFICATION.json.expected_sha | remote verification record | equals the checked manifest commit, one parent before the receipt |
| FINAL_ACCEPTANCE | FINAL_ACCEPTANCE.json | F09 | 23 gate names; counts; six judgements; figure count; claim audit |
| PUBLICATION | PR #58 + final manifest/REMOTE_VERIFICATION.json | F12 record | consistent with all fields above |
| FINAL_FREEZE_DATE | 2026-12-27T21:50:00Z | lead freeze record | recorded after §2 passed |

## 5. Residual cautions (do not overclaim)

- **No all-green claim:** 17 PASS / 2 PASS_WITH_SCOPE / 1 PASS_WITH_DEVIATION / 1 FAIL_UNRESOLVED_REFERENCE_INCONSISTENCY / 1 NOT_CLEAN / 1 F06_V16_COMPLETE_NO_EVALUATOR_DEFECT. Never launder FAIL/NOT_CLEAN/PASS_WITH_SCOPE/PASS_WITH_DEVIATION or the F06 verdict.
- **No blanket F07 speedup:** fixed 1024/2048/4096 clear; natural 1.0784× CI [0.9403,1.1999] includes 1.0 → no clear speedup; quant sub-stage 6.6567× is not end-to-end; single host; R_legacy-vs-B only.
- **No NDA/endorsement claim:** not an AMD- or author-endorsed publication; `AMD_EDITORIAL_REVIEW_READY=NO`; no upstream merge.
- **No claim beyond four metrics:** Q3O CANCELLED_BY_USER; FULL_FIVE_METRIC_WSB=NOT_COMPLETED; no five-metric WildSongBench.
- If a post-freeze defect appears, open a new claim revision, re-hash/re-manifest/re-verify; do not silently edit frozen files.

*End of release candidate checklist — FINAL / RC_READY; all fields filled from final reports and receipts.*
