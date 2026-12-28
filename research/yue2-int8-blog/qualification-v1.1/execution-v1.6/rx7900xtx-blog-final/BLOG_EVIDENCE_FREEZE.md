# BLOG EVIDENCE FREEZE — YuE2 INT8 H128 v1.6 (FINAL / FROZEN)

> **联合评测更新**　[RX 7900 XTX 生成与 8060S 评分的五项结果](../blog-review/README.md)已覆盖 384 个候选和 192 个选优。下文的四项范围与 Q3O 取消状态仅指 RX 单机任务。
> The [joint review](../blog-review/README.md) adds Windows-native R3 Q3O scores. The original RX-only acceptance decisions below remain unchanged.

> [公开复核说明](PUBLIC_REVIEW_ZH.md) · [中文工程稿](BLOG_DRAFT_ZH.md) · [当前验收](FINAL_ACCEPTANCE.json) · [复验回执](REMOTE_VERIFICATION.json)
> The 2026-12-27 freeze describes the GPU experiment. Public file hashes and CPU verification are versioned separately. Use the linked review for scope and read-only commands.

**State: FINAL / FROZEN — F09 and F12 are complete (F04–F07 delivered and integrated). `FINAL_ACCEPTANCE.json` is the authoritative 23-gate acceptance (snapshot 2026-12-27T21:22:42Z); `FINAL_FREEZE_DATE=2026-12-27T21:50:00Z`.**

- **Campaign:** `YUE2-INT8-1.6-RX7900XTX-BLOG-FINAL`
- **Branch / base:** `validation/yue2-int8-v16-blog-final` / `452b5c3ce5d098576ff98f460c84f54272be03f5` (PR #57 head; fixed base)
- **Evidence root (F):** `/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final`
- **Final content anchor / PR:** `f3e53b90f7a5350ce46adf1db0200e234e84d93b` · https://github.com/AIwork4me/YuE2-ROCm-Research/pull/58 · manifest entries 1395 · FINAL_FREEZE_DATE 2026-12-27T21:50:00Z
- **Authorities:** `FINAL_ACCEPTANCE.json` (23 gates, counts, six judgements), `BLOG_CLAIMS.md` (claim text/IDs), `analysis/f11_v16/drafts/v16_pending_inputs.md` (closed audit trail), `analysis/f11_v16/drafts/v16_drafts_manifest.json`, `EVIDENCE_INDEX.md`, `RELEASE_CANDIDATE.md`.

## 0. Freeze state

| field | final state | value / source |
|---|---|---|
| Freeze state | **FROZEN** | F09 + F12 complete; lead acceptance recorded |
| Evidence cut | 2026-12-27 ~21:11Z (F04–F07); figure manifest 15:58:18Z | `analysis/f11_v16/drafts/v16_drafts_manifest.json`; `FIGURES_MANIFEST.json` |
| Completed workstreams | F00–F07, F08, F10, F11 figures=12/12, F09, F12 | reports and `FINAL_ACCEPTANCE.json` |
| Gate count | **17 PASS / 2 PASS_WITH_SCOPE / 1 PASS_WITH_DEVIATION / 1 FAIL_UNRESOLVED_REFERENCE_INCONSISTENCY / 1 NOT_CLEAN / 1 F06_V16_COMPLETE_NO_EVALUATOR_DEFECT = 23** | `FINAL_ACCEPTANCE.json` (snapshot 2026-12-27T21:22:42Z) |
| Six judgements | ENGINEERING_BLOG_READY=YES_WITH_SCOPE; FOUR_METRIC_SCIENTIFIC_VALIDATION=PASS_WITH_SCOPE; INT8_NUMERICAL_QUALIFICATION=NO_GO; VAE_NUMERICAL_QUALIFICATION=NOT_CLEAN; AMD_EDITORIAL_REVIEW_READY=NO; FULL_FIVE_METRIC_WSB=NOT_COMPLETED | `FINAL_ACCEPTANCE.json` |
| Active claim rows | **106** in 13 claim families | `BLOG_CLAIMS.md`; see §2 |
| Pending claim placeholders | **0** — all six V16-PEND rows FILLED/RETIRED; no placeholder token remains | `BLOG_CLAIMS.md` §1.14 |
| Figures | **12/12 in `FIGURES_MANIFEST.json`** (12 PNG/SVG pairs; 86 files; 58 chart_data files; 3 plot scripts); BLOG_CLAIMS_AUDITED=PASS | manifest updated 2026-12-27T15:58:18Z |
| Final anchor | `f3e53b90f7a5350ce46adf1db0200e234e84d93b` | PR #58; content anchor; manifest/verification commits follow on same branch |
| Final acceptance | `FINAL_ACCEPTANCE.json` | 23 gates, counts, six judgements |
| Final freeze time | `2026-12-27T21:50:00Z` | lead freeze record |

**Frozen does not mean the gate table is all green.** The negative and unresolved verdicts above are frozen as findings; do not launder them. `INT8_NUMERICAL_QUALIFICATION=NO_GO`, `VAE_NUMERICAL_QUALIFICATION=NOT_CLEAN`, `INT8_ACTIVATION_NUMERICS=FAIL_UNRESOLVED_REFERENCE_INCONSISTENCY`, and the `F06_V16_COMPLETE_NO_EVALUATOR_DEFECT` dedicated wording remain mandatory.

## 1. Frozen claim/evidence scope

1. **Scope is the 106 active claim rows of `BLOG_CLAIMS.md` plus the evidence paths indexed in `EVIDENCE_INDEX.md`.** `V16-F01-01..10`, `V16-F02-01..06`, `V16-F03-01..04`, `V16-F04-01..12`, `V16-F05-01..16`, `V16-F06-01..14`, `V16-F07-01..16`, `V16-F08-01..03`, `V16-F10-01..07`, `V16-WSB-01..06`, `V16-SCOPE-01..07`, `V16-ENV-01..03` and `V16-F11-01..02` are in scope. There are no `V16-F00-*` claim IDs; F00 is represented by SCOPE/ENV/baseline claims.
2. **In scope:** the inherited v1.5 native-PER four-metric baseline (re-verified in v1.6), F01–F07, F08, F10, F11 figures and the final documents listed in `analysis/f11_v16/drafts/v16_drafts_manifest.json`. Only four metrics: PER, SongBench, MuQ-MuLan, AllMusicCaps; denominators 384×4=1536 and 192×4=768; Q3O is 0/384 `CANCELLED_BY_USER`, `in_scope=false`.
3. **All F09/F12 fields are filled and frozen:** final F09 gate snapshot/six judgements, F12 publication, manifest, clean-clone and remote verification are recorded in `FINAL_ACCEPTANCE.json` and `REMOTE_VERIFICATION.json`; no number entered from an interim file, log, estimate or private message.
4. **Freeze admission rule:** a claim has an ID and exact wording in the ledger, a report, a raw-data/summary path, a recompute/verify script or hash/equation comparison, scope/limitation wording, and a fixed path (FIXED_PATH_PREFIX below). All are indexed in `EVIDENCE_INDEX.md`.
5. **Gate verdicts are part of the frozen scope:** the 23 gate states and six judgements are copied from `FINAL_ACCEPTANCE.json` (snapshot 2026-12-27T21:22:42Z); `MISSION_STATUS.json` v3 (provisional:false) and `SCOREBOARD.md` agree.
6. **Freeze discipline:** evidence is immutable; any correction needs a new claim-row change, new hashes, a new manifest and a re-verification receipt. Do not silently edit a frozen number or a claim text.

## 2. Claim count and status roll-up (final ledger)

Counts are taken from rows matching `| V16-... |` in `BLOG_CLAIMS.md`; they exclude the six `V16-PEND-*` bookkeeping rows.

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

**Raw status-column roll-up of the 106 active rows** (parenthetical qualifiers grouped; labels are the ledger labels, not gate verdicts): 85 VERIFIED-type (65 `VERIFIED` + 20 qualified), 9 `VERIFIED_WITH_SCOPE`, 6 `FAILED` (including gate negatives), 2 `NOT_CLEAN`, 1 `PASS_WITH_DEVIATION`, 1 `NOT_COMPLETED`, 1 `UNPROVEN`, 1 `CANCELLED_BY_USER`. These sum to 106. The exact wording and `n`/source/limitation fields of each row prevail over this roll-up.

All six V16-PEND bookkeeping rows are FILLED/RETIRED; no placeholder token remains. F07 contributes 16 rows (90→106); the final claim audit is accepted (`BLOG_CLAIMS_AUDITED=PASS`).

## 3. Anchor and commit fields (final F12)

| field | final value |
|---|---|
| Base commit (fixed inherited) | `452b5c3ce5d098576ff98f460c84f54272be03f5` (PR #57 head) |
| Branch | `validation/yue2-int8-v16-blog-final` |
| PR URL | https://github.com/AIwork4me/YuE2-ROCm-Research/pull/58 |
| Final content commit (anchor SHA) | **`f3e53b90f7a5350ce46adf1db0200e234e84d93b`** |
| Public data SHA | **`f3e53b90f7a5350ce46adf1db0200e234e84d93b` (content anchor; manifest/verification commits follow on same branch)** |
| Manifest SHA-256 | **recorded in REMOTE_VERIFICATION.json.manifest_sha256** |
| Manifest entry count | **1395** |
| Remote-verification SHA / receipt | **`REMOTE_VERIFICATION.json.expected_sha`**; **`REMOTE_VERIFICATION.json`** |
| Fixed GitHub path prefix | **https://github.com/AIwork4me/YuE2-ROCm-Research/tree/f3e53b90f7a5350ce46adf1db0200e234e84d93b/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final** |
| Final acceptance | **`FINAL_ACCEPTANCE.json`** |
| Publication record | **PR #58 + final manifest/REMOTE_VERIFICATION.json** |
| Final freeze date | **`2026-12-27T21:50:00Z`** |

`PREREGISTRATION_V16.json::f12` publication rule: PR stacked on the branch containing PR #57 (`452b5c3…`), no force push, no merge; clean clone at the fixed SHA; manifests; independent four-metric recompute; winner/RTF/historical-error/VAE-timing/graph-replay/CI/blog-link/tests checks. These records are reflected in `FINAL_ACCEPTANCE.json` and `REMOTE_VERIFICATION.json` (GITHUB_PUBLISHED=PASS; REMOTE_VERIFIED=PASS).

## 4. What must not be claimed (frozen prohibitions)

The claim ledger §2 blocklist has **45 items** and remains authoritative in full. The top freeze-specific prohibitions are:

- **No all-green / laundered status claim:** the final gate count is 17 PASS / 2 PASS_WITH_SCOPE / 1 PASS_WITH_DEVIATION / 1 FAIL_UNRESOLVED_REFERENCE_INCONSISTENCY / 1 NOT_CLEAN / 1 F06_V16_COMPLETE_NO_EVALUATOR_DEFECT; respect the FAIL, NOT_CLEAN and scoped verdicts. `ENGINEERING_BLOG_READY=YES_WITH_SCOPE`, `AMD_EDITORIAL_REVIEW_READY=NO`, `FULL_FIVE_METRIC_WSB=NOT_COMPLETED`.
- **No F07 numbers outside V16-F07-01..16; no blanket speedup.** F07 (`R_B_PERFORMANCE_ABLATION=PASS`): fixed 1024/2048/4096 clear; **natural 1.0784× CI [0.9403,1.1999] includes 1.0 → no clear speedup**; overall 1.1164×; replay 1.2115×; quant sub-stage 6.6567× is not end-to-end; single host, R_legacy-vs-B only; `INT8_PRODUCTION_PERFORMANCE=PASS_WITH_SCOPE` accepted in FINAL_ACCEPTANCE. Do not quote v1.5 F10 readings as current.
- **No blanket INT8 numerical PASS / lossless / no-quality-loss / non-inferior to BF16.** `INT8_ACTIVATION_NUMERICS=FAIL_UNRESOLVED_REFERENCE_INCONSISTENCY`; B1/B2 are not adopted; B0 remains production.
- **No B1 "numerically exact" or oracle pass** (B1 equals R_exact-as-implemented but fails R_oracle); no B2 adoption; no forced-replay PASS without naming the pair (PASS_WITH_SCOPE is R_exact-vs-B1 only; B0 vs R_exact is still FAIL).
- **No "R_exact is the single-RNE reference"** (its torch double rounding was exposed); no old tie numbers (0.961738 / step 210) as current; use strict 0.977424 / step 728.
- **No five-metric WildSongBench / 1920 / 960 / Q3O numbers.** Four metrics only, Q3O 0/384 CANCELLED_BY_USER. Do not call Q3O pending or a future deliverable.
- **No graph headline without the warmup caveat:** use 18 requests / 42,547 AR / 1,152 NAR; the 19 / 43,701 / 1,216 set includes one warmup; hook-level, not hardware counters.
- **No VAE laundering:** `VAE_NUMERICS=PASS` is numeric only; `VAE_WINNER_STABILITY=NOT_CLEAN`; `VAE_REPEATABILITY=PASS_WITH_DEVIATION` (V0 two-process 17/51); `VAE_NUMERICAL_QUALIFICATION=NOT_CLEAN`; 14.60× is fixed-latent, not independent decoder or whole-song acceleration; F04 is 24 prompts/48 real latents, not a 384 full-quality table.
- **No F05 remediation or cross-platform cause claim:** `ASR_BATCH_CAUSAL_EXPERIMENT=PASS` and `ASR_ENVIRONMENT_ISOLATION=PASS` are single-machine diagnostics; OMP_NUM_THREADS is a single-variable single-machine mechanism (screen candidate + holdout8); B8 does **not** reproduce H (0/8); A_I8_full is NOT_COMPLETED; A8 robust is exploratory only; historical W7900D H↔D cause is UNPROVEN; 31 PER differences remain; no rerun/remediation.
- **No F06 defect claim and no F06 generic PASS:** quote `F06_V16_COMPLETE_NO_EVALUATOR_DEFECT`, with `evaluator_engineering_defect_found=false` and `formal_results_rerun_required=false`; 8 loops + 4 empties are retained; no 384×4 rerun; sensitivity arms are exploratory new evaluator designs, not adopted and not formal PER.
- **No claim that 12/12 figures alone imply claim audit:** `FIGURES_MANIFEST.json` is 12/12 and `BLOG_CLAIMS_AUDITED=PASS` by the accepted final claim audit (106 claims, 13 families, 45 blocklist).
- **No unsupported environment or memory claims:** `ENVIRONMENT_IDENTITY=PASS` is based on inherited v1.5 8/8 (no fresh v1.6 8/8); WDDM shared is not dedicated VRAM; no pure 24 GB residency; no WMMA; no AMD/author endorsement or upstream merge; no new BF16 arm / listening study / demo.

## 5. Freeze checklist — closed

- [x] F07 delivered: `V16-F07-01..16` added; `R_B_PERFORMANCE_ABLATION=PASS`; claim count 106; `INT8_PRODUCTION_PERFORMANCE=PASS_WITH_SCOPE` accepted in FINAL_ACCEPTANCE.
- [x] F09 wrote v1.6 `FINAL_ACCEPTANCE.json` with all 23 gate names, final counts, six final judgements (snapshot 2026-12-27T21:22:42Z).
- [x] Claim ledger audit accepted (`BLOG_CLAIMS_AUDITED=PASS`); all numeric audit notes dispositioned; no placeholder remains.
- [x] F11 final documents and 12/12 figure manifest in place; all anchor/manifest fields filled from F12; `analysis/f11_v16/drafts/v16_drafts_manifest.json` regenerated.
- [x] F12 rebuilt manifest/remote verification: content anchor `f3e53b90f7a5350ce46adf1db0200e234e84d93b`, PR #58, manifest entries 1395, `REMOTE_VERIFICATION.json`; GITHUB_PUBLISHED=PASS and REMOTE_VERIFIED=PASS.
- [x] Lead recorded `2026-12-27T21:50:00Z`; this file state is FROZEN; no placeholders.

## 6. Cross-references

- `BLOG_CLAIMS.md` — claim words, statuses, blocklist, superseded statements.
- `EVIDENCE_INDEX.md` — claim family → report → raw data → recompute script → fixed path.
- `RELEASE_CANDIDATE.md` — final RC checklist, manifest / remote / PR records.
- `analysis/f11_v16/drafts/v16_pending_inputs.md` — closed pending register and inconsistency audit.
- `analysis/f11_v16/drafts/v16_drafts_manifest.json` — final set hashes.

*End of blog evidence freeze — FINAL / FROZEN. All fields filled; do not alter frozen numbers.*
