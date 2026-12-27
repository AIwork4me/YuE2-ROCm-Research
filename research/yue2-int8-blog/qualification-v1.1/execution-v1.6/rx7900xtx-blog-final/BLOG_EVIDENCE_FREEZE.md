# BLOG EVIDENCE FREEZE — YuE2 INT8 H128 v1.6 (F11 DRAFT; NOT FROZEN)

**State: DRAFT / `NOT_FROZEN` — F09 and F12 are pending (F07 delivered and integrated). This is a pre-freeze scope and control record, not acceptance, not a pinned snapshot, and not for publication.**

- **Campaign:** `YUE2-INT8-1.6-RX7900XTX-BLOG-FINAL`
- **Branch / base:** `validation/yue2-int8-v16-blog-final` / `452b5c3ce5d098576ff98f460c84f54272be03f5` (PR #57 head; fixed base)
- **Evidence root (F):** `/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final`
- **Draft evidence cut:** 2026-12-27 ~21:11Z (F04/F05/F06/F07 integrated); figure manifest updated 15:58:18Z; these companion docs drafted 2026-12-28 ~01:40 CST (17:40Z) while F07 was running.
- **Current local HEAD at drafting:** `13e7de4a611a2d5de2b7ca8a9c8e858a05940a9b` (interim; working tree has uncommitted v1.6 draft edits) — **NOT an anchor**. Interim PR #58 is recorded in `RECOVERY_CHECKPOINT.json`; it is not final acceptance.
- **Authorities:** `v16_blog_claims_draft.md` (claim text/IDs), `v16_pending_inputs.md` (pending register and inconsistencies), `v16_drafts_manifest.json` (draft file hashes), `v16_evidence_index_draft.md` (claim → evidence mapping), `v16_release_candidate_draft.md` (RC checklist).

## 0. Freeze state at this cut

| field | state at draft cut | value / source |
|---|---|---|
| Freeze state | **NOT_FROZEN** | requires F09 + F12 and lead acceptance |
| Evidence cut | 2026-12-27 ~21:11Z (F04/F05/F06/F07), figures 15:58:18Z | `v16_drafts_manifest.json`; `FIGURES_MANIFEST.json` |
| Completed workstreams | F00–F07 (F07 delivered), F08, F10, F11 figures=12/12 | reports and `RECOVERY_CHECKPOINT.json` |
| Pending workstreams | **F09**, F12 | `[[PENDING-F09/F12: FINAL_ACCEPTANCE]]`; `[[PENDING-F09/F12: PUBLICATION]]` |
| Gate count | **14 PASS / 2 PASS_WITH_SCOPE / 1 PASS_WITH_DEVIATION / 1 FAIL_UNRESOLVED_REFERENCE_INCONSISTENCY / 1 NOT_CLEAN / 1 F06_V16_COMPLETE_NO_EVALUATOR_DEFECT / 0 IN_PROGRESS / 3 PENDING = 23** | F04/F05/F06/F07 verdicts + provisional `MISSION_STATUS.json` for remaining; `INT8_PRODUCTION_PERFORMANCE=PASS_WITH_SCOPE` is a draft recommendation (lead/F09 confirm) |
| Six judgements | ENGINEERING_BLOG_READY=PENDING; FOUR_METRIC_SCIENTIFIC_VALIDATION=PASS_WITH_SCOPE; INT8_NUMERICAL_QUALIFICATION=NO_GO; VAE_NUMERICAL_QUALIFICATION=NOT_CLEAN; AMD_EDITORIAL_REVIEW_READY=PENDING; FULL_FIVE_METRIC_WSB=NOT_COMPLETED | F04 report + F05/F06/F07 verdicts + `MISSION_STATUS.json`; F07 does not change these values; F09 final pending |
| Active claim rows | **106** in 13 claim families | computation from `v16_blog_claims_draft.md`; see §2 |
| Pending claim placeholders | 6 V16-PEND rows: F04/F05/F06/F07 RETIRED/FILLED; **F09/F12 PENDING** | `v16_blog_claims_draft.md` §1.14 |
| Figures | **12/12 in `FIGURES_MANIFEST.json`** (12 PNG/SVG pairs; 86 files; 58 chart_data files; 3 plot scripts) | manifest updated 2026-12-27T15:58:18Z |
| Final anchor | `[[PENDING-F09/F12: FINAL_COMMIT_SHA]]` | F12 anchors are **not yet valid** |
| Final acceptance | `[[PENDING-F09/F12: FINAL_ACCEPTANCE]]` | no v1.6 FINAL_ACCEPTANCE |
| Final freeze time | `[[PENDING-F09/F12: FINAL_FREEZE_DATE]]` | set only by the lead at freeze |

**Frozen does not mean the gate table is all green.** The negative and unresolved verdicts above are frozen as findings; do not launder them. `INT8_NUMERICAL_QUALIFICATION=NO_GO`, `VAE_NUMERICAL_QUALIFICATION=NOT_CLEAN`, `INT8_ACTIVATION_NUMERICS=FAIL_UNRESOLVED_REFERENCE_INCONSISTENCY`, and the `F06_V16_COMPLETE_NO_EVALUATOR_DEFECT` dedicated wording remain mandatory.

## 1. Frozen claim/evidence scope

1. **Scope is the 106 active claim rows of `v16_blog_claims_draft.md` at this cut plus the evidence paths indexed in `v16_evidence_index_draft.md`.** `V16-F01-01..10`, `V16-F02-01..06`, `V16-F03-01..04`, `V16-F04-01..12`, `V16-F05-01..16`, `V16-F06-01..14`, `V16-F07-01..16`, `V16-F08-01..03`, `V16-F10-01..07`, `V16-WSB-01..06`, `V16-SCOPE-01..07`, `V16-ENV-01..03` and `V16-F11-01..02` are in scope. There are no `V16-F00-*` claim IDs; F00 is represented by SCOPE/ENV/baseline claims.
2. **In scope:** the inherited v1.5 native-PER four-metric baseline (re-verified in v1.6), F01–F06, F08, F10, F11 figures and the draft documents listed in `v16_drafts_manifest.json`. Only four metrics: PER, SongBench, MuQ-MuLan, AllMusicCaps; denominators 384×4=1536 and 192×4=768; Q3O is 0/384 `CANCELLED_BY_USER`, `in_scope=false`.
3. **Out of scope until delivered:** final F09 gate snapshot and six final judgements; F12 publication, manifest, clean-clone and remote verification. F07 is delivered and in scope (V16-F07-01..16); no F09/F12 number may enter the frozen claim set from an interim file, log, estimate or private message.
4. **Freeze admission rule (per claim and its evidence):** a claim needs an ID and exact wording in the ledger; a report; a raw-data/summary path; a recompute/verify script or an explicit note that the check is a hash/equation comparison; its scope/limitation wording; and a fixed path once F12 sets the anchor. All of these are indexed in `v16_evidence_index_draft.md`.
5. **Gate verdicts are part of the frozen scope:** the 23 gate states and six judgements must be copied from the F09 `FINAL_ACCEPTANCE` at freeze, not from 05:41:36Z `MISSION_STATUS.json` (which is still pre-F04/F05/F06/F07) and not from this pre-freeze count. Until then the counts above are marked as draft state.
6. **Freeze discipline:** after the lead records the final anchor, evidence is immutable; any correction needs a new claim-row change, new hashes, a new manifest and a re-verification receipt. Do not silently edit a frozen number or a claim text.

## 2. Claim count and status roll-up (ledger at this cut)

Counts are taken from rows matching `| V16-... |` in `v16_blog_claims_draft.md`; they exclude the six `V16-PEND-*` bookkeeping rows.

| claim family | IDs | active rows |
|---|---|---:|
| Scope | V16-SCOPE-01..07 | 7 |
| Environment / F00 baseline | V16-ENV-01..03 | 3 |
| F01 | V16-F01-01..10 | 10 |
| F02 | V16-F02-01..06 | 6 |
| F03 | V16-F03-01..04 | 4 |
| F04 | V16-F04-01..12 | 12 |
| F05 | V16-F05-01..16 | 16 |
| F06 | V16-F06-01..14 | 14 |
| F07 | V16-F07-01..16 | 16 |
| F08 | V16-F08-01..03 | 3 |
| F10 | V16-F10-01..07 | 7 |
| Inherited WSB four-metric baseline | V16-WSB-01..06 | 6 |
| F11 figures | V16-F11-01..02 | 2 |
| **Total active claims** | | **106** |
| F09 / F12 | no claim IDs yet; `[[PENDING-F09/F12: FINAL_ACCEPTANCE]]` | pending |

**Raw status-column roll-up of the 106 active rows** (parenthetical qualifiers grouped; labels are the ledger labels, not gate verdicts): 82 VERIFIED-type (62 `VERIFIED` + 20 qualified), 8 `VERIFIED_WITH_SCOPE`, 6 `FAILED` (including gate negatives), 3 `PROVISIONAL`, 2 `NOT_CLEAN`, 1 `PASS_WITH_DEVIATION`, 1 `NOT_COMPLETED`, 1 `UNPROVEN`, 1 `CANCELLED_BY_USER`, 1 `DRAFT RECOMMENDATION` (V16-F07-14). These sum to 106. The exact wording and `n`/source/limitation fields of each row prevail over this roll-up.

F07 claims are now included (16 rows; 90→106). F09/F12 may add claims; **recompute from the ledger at freeze — do not carry 106 into a frozen document blindly**. The six PENDING/retired placeholders are not claims: `V16-PEND-F04/F05/F06/F07` are retired; `V16-PEND-F09/F12` remain pending. F09/F12 claim IDs: `[[PENDING-F09/F12: FINAL_ACCEPTANCE]]`.

## 3. Anchor and commit fields for final F12

Per `PREREGISTRATION_V16.json::f12`, the final record must distinguish the content commit, manifest SHA, remote-verification SHA and final PR head. At this cut all of them are unknown; none of the current HEAD or interim PR facts is a final anchor.

| field | current state | final value |
|---|---|---|
| Base commit (fixed inherited) | `452b5c3ce5d098576ff98f460c84f54272be03f5` (PR #57 head) | unchanged |
| Branch | `validation/yue2-int8-v16-blog-final` | unchanged |
| Observed local HEAD (not anchor) | `13e7de4a611a2d5de2b7ca8a9c8e858a05940a9b`; working tree dirty | superseded |
| Interim PR | `https://github.com/AIwork4me/YuE2-ROCm-Research/pull/58` (recorded in `RECOVERY_CHECKPOINT.json`) | **`[[PENDING-F09/F12: PR_URL]]`** |
| Final content commit (anchor SHA) | not set | **`[[PENDING-F09/F12: FINAL_COMMIT_SHA]]`** |
| Final PR head SHA | not set | **`[[PENDING-F09/F12: PR_HEAD_SHA]]`** |
| Manifest SHA-256 | inherited v1.5 manifests only; not valid for v1.6 | **`[[PENDING-F09/F12: MANIFEST_SHA256]]`** |
| Manifest entry count | not set | **`[[PENDING-F09/F12: MANIFEST_ENTRY_COUNT]]`** |
| Remote-verification SHA / receipt | not set | **`[[PENDING-F09/F12: REMOTE_VERIFICATION_SHA]]`**; **`[[PENDING-F09/F12: REMOTE_VERIFICATION]]`** |
| Fixed GitHub path prefix | not set | **`[[PENDING-F09/F12: FIXED_PATH_PREFIX]]`** |
| Final acceptance | v1.5 baseline only | **`[[PENDING-F09/F12: FINAL_ACCEPTANCE]]`** |
| Publication record | not delivered | **`[[PENDING-F09/F12: PUBLICATION]]`** |
| Final freeze date | not set | **`[[PENDING-F09/F12: FINAL_FREEZE_DATE]]`** |

`PREREGISTRATION_V16.json::f12` fixes the publication rule: a new PR stacked on the branch containing PR #57 (`452b5c3…`), no force push, no merge; clean clone at the fixed SHA; manifests; independent four-metric recompute; winner/RTF/historical-error/VAE-timing/graph-replay/CI/blog-link/tests checks. Until the placeholders above are filled, cite no fixed URL and call the evidence unreleased.

## 4. What must not be claimed at this cut

The claim ledger §2 blocklist has **45 items** and remains authoritative in full. The top freeze-specific prohibitions are:

- **No final status claims:** no "v1.6 FINAL_ACCEPTANCE", no "23-gate snapshot is final", no "all gates PASS", no "remote verified", no "final commit/pub/SHA". The current gate count is provisional (F09/F12 pending); `ENGINEERING_BLOG_READY` and `AMD_EDITORIAL_REVIEW_READY` are PENDING; `FULL_FIVE_METRIC_WSB=NOT_COMPLETED`.
- **No F07 numbers outside V16-F07-01..16; no blanket speedup.** F07 is delivered (`R_B_PERFORMANCE_ABLATION=PASS`): fixed 1024/2048/4096 clear; **natural 1.0784× CI [0.9403,1.1999] includes 1.0 → no clear speedup**; overall 1.1164×; replay 1.2115×; quant sub-stage 6.6567× is not end-to-end; single host, R_legacy-vs-B only; `INT8_PRODUCTION_PERFORMANCE=PASS_WITH_SCOPE` is a draft recommendation (lead/F09 confirm), not a verdict field. Do not quote v1.5 F10 or interim `analysis/f07_v16/` readings as current.
- **No blanket INT8 numerical PASS / lossless / no-quality-loss / non-inferior to BF16.** `INT8_ACTIVATION_NUMERICS=FAIL_UNRESOLVED_REFERENCE_INCONSISTENCY`; B1/B2 are not adopted; B0 remains production.
- **No B1 "numerically exact" or oracle pass** (B1 equals R_exact-as-implemented but fails R_oracle); no B2 adoption; no forced-replay PASS without naming the pair (PASS_WITH_SCOPE is R_exact-vs-B1 only; B0 vs R_exact is still FAIL).
- **No "R_exact is the single-RNE reference"** (its torch double rounding was exposed); no old tie numbers (0.961738 / step 210) as current; use strict 0.977424 / step 728.
- **No five-metric WildSongBench / 1920 / 960 / Q3O numbers.** Four metrics only, Q3O 0/384 CANCELLED_BY_USER. Do not call Q3O pending or a future deliverable.
- **No graph headline without the warmup caveat:** use 18 requests / 42,547 AR / 1,152 NAR; the 19 / 43,701 / 1,216 set includes one warmup; hook-level, not hardware counters.
- **No VAE laundering:** `VAE_NUMERICS=PASS` is numeric only; `VAE_WINNER_STABILITY=NOT_CLEAN`; `VAE_REPEATABILITY=PASS_WITH_DEVIATION` (V0 two-process 17/51); `VAE_NUMERICAL_QUALIFICATION=NOT_CLEAN`; 14.60× is fixed-latent, not independent decoder or whole-song acceleration; F04 is 24 prompts/48 real latents, not a 384 full-quality table. Do not quote v1.5 14.83×/PCM24 0/11/11-input numbers as current.
- **No F05 remediation or cross-platform cause claim:** `ASR_BATCH_CAUSAL_EXPERIMENT=PASS` and `ASR_ENVIRONMENT_ISOLATION=PASS` are single-machine diagnostics; OMP_NUM_THREADS is a single-variable single-machine mechanism (screen candidate + holdout8); B8 does **not** reproduce H (0/8); A_I8_full is NOT_COMPLETED; A8 robust is exploratory only; historical W7900D H↔D cause is UNPROVEN; 31 PER differences remain; no rerun/remediation.
- **No F06 defect claim and no F06 generic PASS:** quote `F06_V16_COMPLETE_NO_EVALUATOR_DEFECT`, with `evaluator_engineering_defect_found=false` and `formal_results_rerun_required=false`; 8 loops + 4 empties are retained; no 384×4 rerun; sensitivity arms are exploratory new evaluator designs, not adopted and not formal PER.
- **No claim that 12/12 figures imply claim audit acceptance.** `FIGURES_MANIFEST.json` is complete (12/12), but `BLOG_CLAIMS_AUDITED` remains PENDING; independent numeric audit artifacts exist but have not been turned into a gate verdict.
- **No unsupported environment or memory claims:** `ENVIRONMENT_IDENTITY=PASS` is provisional/inherited (no fresh v1.6 8/8); WDDM shared is not dedicated VRAM; no pure 24 GB residency; no WMMA; no AMD/author endorsement or upstream merge; no new BF16 arm / listening study / demo. Manifests are inherited v1.5-path until F12 rebuilds them.

## 5. Freeze checklist (must all be true to lift NOT_FROZEN)

- [x] F07 delivered: `V16-F07-01..16` added; `R_B_PERFORMANCE_ABLATION=PASS`; claim count recomputed (106); `INT8_PRODUCTION_PERFORMANCE=PASS_WITH_SCOPE` is the draft recommendation pending lead/F09 confirmation.
- [ ] F09 writes v1.6 `FINAL_ACCEPTANCE.json` with all 23 gate names, final counts, six final judgements; `[[PENDING-F09/F12: FINAL_ACCEPTANCE]]` filled; no stale `MISSION_STATUS.json` values quoted as final.
- [ ] Claim ledger audit accepted (`BLOG_CLAIMS_AUDITED`); all numeric audit FAIL/MISSING notes dispositioned and recorded; any fix gets a new claim/hash, not a silent edit.
- [ ] F11 final documents and the 12/12 figure manifest are in place; `[[PENDING-F09/F12: FIXED_PATH_PREFIX]]` and all anchor/manifest fields filled from F12; `v16_drafts_manifest.json` regenerated.
- [ ] F12 rebuilds `MANIFEST_SHA256.txt` and `PUBLICATION_MANIFEST.json`; final commit → clean clone → independent recompute → link/secret/duplicate checks → `REMOTE_VERIFICATION` receipt → PR URL/head recorded; `GITHUB_PUBLISHED` and `REMOTE_VERIFIED` have final verdicts.
- [ ] Lead records `[[PENDING-F09/F12: FINAL_FREEZE_DATE]]`; only then change this file state to FROZEN and replace the placeholders. A draft or a placeholder is never a result.

## 6. Cross-references

- `v16_blog_claims_draft.md` — claim words, statuses, blocklist, superseded statements.
- `v16_evidence_index_draft.md` — claim family → report → raw data → recompute script → fixed-path placeholder.
- `v16_release_candidate_draft.md` — RC checklist, manifest / remote / PR fields and blockers.
- `v16_pending_inputs.md` — authoritative pending register and inconsistencies.
- `v16_drafts_manifest.json` — current draft set hashes.

*End of blog evidence freeze draft. NOT FROZEN. Do not quote placeholders as values.*
