# EVIDENCE INDEX — v1.6 claim family → report → raw data → recompute → fixed path (FINAL)

> **联合评测更新**　[RX 7900 XTX 生成与 8060S 评分的五项结果](../blog-review/README.md)已覆盖 384 个候选和 192 个选优。下文的四项范围与 Q3O 取消状态仅指 RX 单机任务。
> The [joint review](../blog-review/README.md) adds Windows-native R3 Q3O scores. The original RX-only acceptance decisions below remain unchanged.

> [公开复核说明](PUBLIC_REVIEW_ZH.md) · [中文工程稿](BLOG_DRAFT_ZH.md) · [当前验收](FINAL_ACCEPTANCE.json) · [复验回执](REMOTE_VERIFICATION.json)
> The 2026-12-27 freeze describes the GPU experiment. Public file hashes and CPU verification are versioned separately. Use the linked review for scope and read-only commands.

**State: FINAL COMPANION INDEX — F09/F12 complete; F07 delivered and integrated; final anchor `f3e53b90f7a5350ce46adf1db0200e234e84d93b`.** This maps the v1.6 claim families to their reports, raw/summary evidence, recompute scripts and final fixed paths. It is an index, not a new result.

- **Campaign:** `YUE2-INT8-1.6-RX7900XTX-BLOG-FINAL` · **Branch / base:** `validation/yue2-int8-v16-blog-final` / `452b5c3ce5d098576ff98f460c84f54272be03f5` (PR #57 head)
- **Evidence root (F):** `/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final` — all paths below are relative to F unless explicitly prefixed.
- **Final freeze:** 2026-12-27T21:50:00Z (F04–F07; figures 15:58:18Z); final anchor and publication records in `FINAL_ACCEPTANCE.json` / `REMOTE_VERIFICATION.json`.
- **Final anchor:** content commit `f3e53b90f7a5350ce46adf1db0200e234e84d93b`; PR #58; manifest entries 1395; `REMOTE_VERIFICATION.json`; `FINAL_ACCEPTANCE.json` authoritative.

## 0. Fixed-path convention

- **Data files link to the public measurement snapshot. Acceptance and verification link to this checkout.** Data directory: `https://github.com/AIwork4me/YuE2-ROCm-Research/tree/f3e53b90f7a5350ce46adf1db0200e234e84d93b/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final`.



- The fixed-path column below uses the final prefix (content anchor above); paths are final and linkable.
- Other final fields: `FINAL_ACCEPTANCE.json`; `https://github.com/AIwork4me/YuE2-ROCm-Research/pull/58`; `f3e53b90f7a5350ce46adf1db0200e234e84d93b`; `recorded in REMOTE_VERIFICATION.json.manifest_sha256`; `1395`; `REMOTE_VERIFICATION.json.expected_sha`; `REMOTE_VERIFICATION.json`; `PR #58 + final manifest/REMOTE_VERIFICATION.json`; `2026-12-27T21:50:00Z`.
- See `BLOG_EVIDENCE_FREEZE.md` §3 for the final anchor register; all final anchors are recorded in `FINAL_ACCEPTANCE.json` and `REMOTE_VERIFICATION.json`.

## 1. Workstream status at this cut (F00–F12)

| workstream | scope | state | primary report / record | claim family |
|---|---|---|---|---|
| **F00** | freeze baseline, environment, hardware, preregistration, queue, status | **COMPLETE / baseline** | `MISSION.md`, `PREREGISTRATION_V16.json`, `BASELINE_MANIFEST.json`, `ENVIRONMENT_LOCK.json`, `HARDWARE_SNAPSHOT.json` | `V16-SCOPE-01..07`, `V16-ENV-01..03` (no separate V16-F00 ID) |
| **F01** | B1 compiled/loaded/executed; R_oracle; numeric matrix; dispatch | **COMPLETE** | `V16_F01_B1_RESULTS.md`, `V16_F01_REFERENCE_REPORT.md`, `V16_F01_REFERENCE_EXTENDED.md` | `V16-F01-01..10` |
| **F02** | step-27 first divergence; tie correction; repeatability; 3 trajectories | **COMPLETE** | `V16_F02_DIVERGENCE_REPORT.md` | `V16-F02-01..06` |
| **F03** | B2 candidate and NOT ADOPTED production decision | **COMPLETE** | `V16_F03_B2_REPORT.md` | `V16-F03-01..04` |
| **F04** | VAE 24-prompt/48-latent/96-arm pairing, numerics, repeatability, timing, winner stability | **COMPLETE** | `V16_F04_VAE_REPORT.md` | `V16-F04-01..12` |
| **F05** | ASR inner batch 1/2/4/8; environment isolation; holdout8; anomaly set | **COMPLETE** (both gates PASS) | `V16_F05_ASR_REPORT.md`; `GATE_VERDICTS_F05.json` | `V16-F05-01..16` |
| **F06** | native vLLM truncation/empty anomaly audit and sensitivity | **COMPLETE** (`F06_V16_COMPLETE_NO_EVALUATOR_DEFECT`) | `V16_F06_NATIVE_REPORT.md`; `F06_V16_VERDICT.json` | `V16-F06-01..14` |
| **F07** | expanded R/B HIP fused-quantization ablation | **COMPLETE** (`R_B_PERFORMANCE_ABLATION=PASS`) | `V16_F07_ABLATION_REPORT.md`; `V16_F07_VERDICT.json` | `V16-F07-01..16` |
| **F08** | HIP Graph / production path regression recount | **COMPLETE** (hook-level inherited evidence) | `V16_F08_GRAPH_REPORT.md` | `V16-F08-01..03` |
| **F09** | final acceptance, 23 gates, counts, six judgements, claim audit | **COMPLETE** | `FINAL_ACCEPTANCE.json`; `SCOREBOARD.md`; `MISSION_STATUS.json` v3 | no claim ID (acceptance record) |
| **F10** | repair independent-audit data errors; independent CPU recompute | **COMPLETE** | `V16_F10_REPORT.md` | `V16-F10-01..07` |
| **F11** | blog evidence freeze, claims, 12 figures, reports, reproduction | **COMPLETE** — 12/12 figures; `BLOG_CLAIMS_AUDITED=PASS` | `BLOG_CLAIMS.md`, `FINAL_REPORT_ZH.md`, `TECHNICAL_REPORT_EN.md`, companions, `FIGURES_MANIFEST.json` | `V16-F11-01..02` |
| **F12** | GitHub publication, clean-clone verification | **COMPLETE** — content anchor `f3e53b90f7a5350ce46adf1db0200e234e84d93b`; PR #58; manifest entries 1395 | `REMOTE_VERIFICATION.json`; `PUBLICATION_MANIFEST.json`; `FINAL_ACCEPTANCE.json` | no claim ID (publication record) |

**Final gate state (`FINAL_ACCEPTANCE.json`):** 17 PASS / 2 PASS_WITH_SCOPE / 1 PASS_WITH_DEVIATION / 1 FAIL_UNRESOLVED_REFERENCE_INCONSISTENCY / 1 NOT_CLEAN / 1 F06_V16_COMPLETE_NO_EVALUATOR_DEFECT = 23. `BLOG_CLAIMS_AUDITED=PASS`; `GITHUB_PUBLISHED=PASS`; `REMOTE_VERIFIED=PASS`; no IN_PROGRESS/PENDING. `MISSION_STATUS.json` v3 and `SCOREBOARD.md` agree.

## 2. Claim family → report → raw data → recompute → fixed path

| claim family (IDs) | report | raw data / summary | recompute / verify | fixed path |
|---|---|---|---|---|
| **F00** — `V16-SCOPE-01..07`, `V16-ENV-01..03` | `MISSION.md`; `PREREGISTRATION_V16.json`; `BASELINE_MANIFEST.json`; `ENVIRONMENT_LOCK.json`; `HARDWARE_SNAPSHOT.json` | `BASELINE_MANIFEST.json` (470/470 copy verification; 104,563,005 B); `RECOVERY_CHECKPOINT.json`; `analysis/f01_v16/BASELINE_INTEGRITY_V16.json`; six core ledgers | baseline hash equality in `BASELINE_MANIFEST.json::copy_verification`; `analysis/f01_v16/build_f01_summary.py`; `scripts/v16_remote_verify.py` (rebuild check F12) | `https://github.com/AIwork4me/YuE2-ROCm-Research/blob/f3e53b90f7a5350ce46adf1db0200e234e84d93b/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final/BASELINE_MANIFEST.json` |
| **F01** — `V16-F01-01..10` | `V16_F01_B1_RESULTS.md`; `V16_F01_REFERENCE_REPORT.md`; `V16_F01_REFERENCE_EXTENDED.md` | `analysis/f01_v16/F01_B1_SUMMARY.json`; `B1_BUILD_MANIFEST.json`; `B1_QUANT_VERIFY.json`; `B1_SYNTHETIC_MATRIX_VERIFY.json`; `B1_GEMV_VERIFY.json`; `B1_ISA_VERIFICATION.json`; `analysis/f01_ref_v16/results/` | `analysis/f01_v16/build_f01_summary.py`; `b1_quant_verify.py`; `b1_synthetic_matrix_verify.py`; `b1_gemv_verify.py`; `verify_b1_isa.py`; `analysis/f01_ref_v16/compare_b0_b1_oracle.py`; `validate_capture_2310.py` | `https://github.com/AIwork4me/YuE2-ROCm-Research/blob/f3e53b90f7a5350ce46adf1db0200e234e84d93b/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final/V16_F01_B1_RESULTS.md` |
| **F02** — `V16-F02-01..06` | `V16_F02_DIVERGENCE_REPORT.md` | `analysis/f02_v16/diag_step27/v16_f02_summary.json`; `top1_tie_audit.json`; `compare_*.json/csv`; `repeat/`; `indep/` | `analysis/f02_v16/compare_v16.py`; `pair_compare.py`; `diag_step27/v16_f02_summary_make.py`; `diag_step27/tie_audit_verify_make.py`; `indep/indep_summary_make.py`; `repeat/repeat_summary_make.py` | `https://github.com/AIwork4me/YuE2-ROCm-Research/blob/f3e53b90f7a5350ce46adf1db0200e234e84d93b/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final/V16_F02_DIVERGENCE_REPORT.md` |
| **F03** — `V16-F03-01..04` | `V16_F03_B2_REPORT.md` | `analysis/f03_v16/B2_QUANT_VERIFY.json`; `B2_SYNTHETIC_MATRIX_VERIFY.json`; `B2_REPLAY_VS_REXACT.json`; `B2_MICROBENCH_INTERLEAVED.json`; `B2_DECISION_INPUT.json`; `F03_FILES_SHA256.json` | `analysis/f03_v16/build_b2.py`; `b2_quant_verify.py`; `b2_synthetic_matrix_verify.py`; `b2_compare_replay.py`; `b2_microbench_interleaved.py` | `https://github.com/AIwork4me/YuE2-ROCm-Research/blob/f3e53b90f7a5350ce46adf1db0200e234e84d93b/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final/V16_F03_B2_REPORT.md` |
| **F04** — `V16-F04-01..12` | `V16_F04_VAE_REPORT.md` | `analysis/f04_vae_v16/V16_F04_SUMMARY.json`; `VAE_NUMERICS_V16.json`; `VAE_REPEATABILITY_V16.json`; `VAE_TIMING_SUMMARY_V16.json`; `VAE_BOUNDARY_TESTS_V16.json`; `V1_IDENTITY_CHECK.json`; `V16_F04_QUALITY_ANALYSIS.json`; `VAE_TIMING_RAW_V16.csv` | `scripts/v16_vae_summarize.py`; `v16_vae_quality_analyze.py`; `v16_vae_check_identity.py`; `v16_vae_analyze.py`; `v16_vae_assemble_report.py` | `https://github.com/AIwork4me/YuE2-ROCm-Research/blob/f3e53b90f7a5350ce46adf1db0200e234e84d93b/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final/V16_F04_VAE_REPORT.md` |
| **F05** — `V16-F05-01..16` | `V16_F05_ASR_REPORT.md`; `analysis/f05_v16/GATE_VERDICTS_F05.json` | `analysis/f05_v16/ANALYSIS_SUMMARY.json`; `GATE_VERDICTS_F05.json`; `DEVIATIONS_V16_F05.json`; `VALIDATION_DECISION.json`; `stageA8_exploratory_summary.json`; `cpu_feature_omp_test.json`; `tables/*.csv`; `stage_summaries/*.json` | `scripts/v16_asr_analysis.py`; `v16_asr_A8_analysis.py`; `v16_asr_build_validation.py` | `https://github.com/AIwork4me/YuE2-ROCm-Research/blob/f3e53b90f7a5350ce46adf1db0200e234e84d93b/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final/V16_F05_ASR_REPORT.md` |
| **F06** — `V16-F06-01..14` | `V16_F06_NATIVE_REPORT.md` | `analysis/f06_v16/F06_V16_FINDINGS.json`; `F06_V16_VERDICT.json`; `anomaly_enumeration.json`; `F06_V16_SENSITIVITY_SUMMARY.csv`; `FROZEN_INPUT_AUDIT.json`; `REPRODUCTION_FROZEN.json`; `ROOT_CAUSE_MATRIX.csv` | `scripts/v16_native_audit.py`; `v16_native_findings.py`; `v16_native_report.py` | `https://github.com/AIwork4me/YuE2-ROCm-Research/blob/f3e53b90f7a5350ce46adf1db0200e234e84d93b/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final/V16_F06_NATIVE_REPORT.md` |
| **F07** — `V16-F07-01..16` | `V16_F07_ABLATION_REPORT.md`; `analysis/f07_v16/V16_F07_VERDICT.json` | `analysis/f07_v16/V16_F07_RAW.jsonl`; `V16_F07_PAIRS.csv`; `V16_F07_CI.json`; `V16_F07_REPLAY.json/.csv`; `V16_F07_DEVIATIONS_AND_INCIDENTS.json`; `PREREGISTRATION_V16_F07.json`; `slot_plan.json`; `trajectories.json`; `replay/**` | `scripts/v16_f07_analysis.py`; `v16_f07_replay_analysis.py`; `v16_f07_report.py`; `v16_f07_ablation_driver.py`; `v16_f07_replay_runner.py` | `https://github.com/AIwork4me/YuE2-ROCm-Research/blob/f3e53b90f7a5350ce46adf1db0200e234e84d93b/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final/V16_F07_ABLATION_REPORT.md` |
| **F08** — `V16-F08-01..03` | `V16_F08_GRAPH_REPORT.md` | `analysis/f08_v16/GRAPH_RECOMPUTE_V16.json`; inherited v1.5 hook/event files | `analysis/f08_v16/f08_recompute.py`; `build_f08_report.py` | `https://github.com/AIwork4me/YuE2-ROCm-Research/blob/f3e53b90f7a5350ce46adf1db0200e234e84d93b/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final/V16_F08_GRAPH_REPORT.md` |
| **F09** — acceptance record | `FINAL_ACCEPTANCE.json` | final 23-gate snapshot, six judgements, final claim audit | `FINAL_ACCEPTANCE.json` | [FINAL_ACCEPTANCE.json](FINAL_ACCEPTANCE.json) |
| **F10** — `V16-F10-01..07` | `V16_F10_REPORT.md` | `analysis/f10_v16/F10_V16_SUMMARY.json`; `INDEPENDENT_RECOMPUTE_V16.json`; `CORRECTIONS_V16.json`; `RTF_COHORTS.json`; `F10_V16_MANIFEST.json` | `scripts/v16_independent_recompute.py`; `v16_f10_run_all.sh`; `v16_f10_rtf_recompute.py`; `v16_f10_repair_winner_changes.py` | `https://github.com/AIwork4me/YuE2-ROCm-Research/blob/f3e53b90f7a5350ce46adf1db0200e234e84d93b/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final/V16_F10_REPORT.md` |
| **WSB / inherited baseline** — `V16-WSB-01..06` | `WSB_FULL_RESULTS.md`; `V16_F10_REPORT.md`; `FINAL_REPORT_ZH.md` §4 / `TECHNICAL_REPORT_EN.md` §10 | `WSB_STATISTICS.json`; `WSB_BOOTSTRAP_CI.csv`; `bootstrap_rows.json`; `asr_repeats_native_B.jsonl`; `metric_results_B.jsonl`; `candidate_scores_B.csv`; `selected_192_B.csv` | `scripts/v16_independent_recompute.py`; `analysis/baseline_recompute/INDEPENDENT_RECOMPUTE.json` | [Score table](https://github.com/AIwork4me/YuE2-ROCm-Research/blob/f3e53b90f7a5350ce46adf1db0200e234e84d93b/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final/candidate_scores_B.csv) · [WSB statistics](https://github.com/AIwork4me/YuE2-ROCm-Research/blob/f3e53b90f7a5350ce46adf1db0200e234e84d93b/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final/WSB_STATISTICS.json) |
| **F11** — `V16-F11-01..02` | `BLOG_CLAIMS.md`; `FINAL_REPORT_ZH.md`; `TECHNICAL_REPORT_EN.md`; `LIMITATIONS.md`; `REPRODUCE.md`; `AUTHOR_REVIEW.md`; three companion documents | `analysis/f11_v16/figures/FIGURES_MANIFEST.json` (12/12); 58 chart_data files; `analysis/f11_v16/CLAIM_NUMERIC_AUDIT*.md`; `SECRET_SCAN_V16.json`; `DEDUP_HARDLINKS.json`; `analysis/f11_v16/drafts/v16_drafts_manifest.json` | `analysis/f11_v16/figures/plot_f11_foundational.py`; `plot_f11_mechanistic.py`; `plot_f11_vae.py` | `https://github.com/AIwork4me/YuE2-ROCm-Research/blob/f3e53b90f7a5350ce46adf1db0200e234e84d93b/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final/analysis/f11_v16/figures/FIGURES_MANIFEST.json` |
| **F12** — publication record | `PR #58 + final manifest/REMOTE_VERIFICATION.json`; `REMOTE_VERIFICATION.json` | final `MANIFEST_SHA256.txt`, `PUBLICATION_MANIFEST.json`, `REMOTE_VERIFICATION.json`; manifest entries 1395 | `scripts/v16_build_publication_manifest.py`; `scripts/v16_remote_verify.py` | [REMOTE_VERIFICATION.json](REMOTE_VERIFICATION.json) |

## 3. Evidence-use rules and gaps

- **Claim IDs are not interchangeable with gate verdicts.** For example `V16-F06-01` carries the exact `F06_V16_COMPLETE_NO_EVALUATOR_DEFECT` verdict; do not collapse it to a generic PASS. `V16-F05-01` carries the two ASR gate PASSes but not a cross-platform cause proof or remediation. `V16-F04-12` carries `VAE_NUMERICAL_QUALIFICATION=NOT_CLEAN`.
- **No new numbers from this index.** It only points to existing reports/summaries; every numeric sentence in a public document still needs a V16 claim ID and the wording of that claim.
- **F07 is delivered and citable through V16-F07-01..16.** `V16_F07_VERDICT.json` is the gate; `V16_F07_ABLATION_REPORT.md` plus `V16_F07_CI/REPLAY/DEVIATIONS` are the evidence; final paths are in §2.
- **Final anchor is fixed:** fixed measurement links use data anchor `f3e53b90f7a5350ce46adf1db0200e234e84d93b`; `FINAL_ACCEPTANCE.json` and `REMOTE_VERIFICATION.json` record the final verification.
- **Figures:** 12/12 present in `FIGURES_MANIFEST.json` (updated 2026-12-27T15:58:18Z; 12 PNG/SVG pairs, 86 manifest files, 58 chart_data files, 3 plot scripts); `BLOG_CLAIMS_AUDITED=PASS` accepted the final claim ledger (106 claims, 13 families, 45 blocklist).
- **Independent numeric audits:** `analysis/f11_v16/CLAIM_NUMERIC_AUDIT.md`, `CLAIM_NUMERIC_AUDIT_F04_F06.md` and `CLAIM_NUMERIC_AUDIT_F05.md` exist; no separate F07 numeric audit file was present at this cut; the final claim audit accepted the ledger (`BLOG_CLAIMS_AUDITED=PASS`).
- **F09/F12 records are delivered:** `FINAL_ACCEPTANCE.json`; `REMOTE_VERIFICATION.json`. All fields are final; no placeholder remains.
- **Fixed-path column is report-first:** for raw data and scripts in the same family, append the same rel path to the fixed prefix above. All paths are final.

## 4. Final verification checks (closed)

1. Fixed anchor `f3e53b90f7a5350ce46adf1db0200e234e84d93b` is set; every fixed path below uses it. Check the path exists.
2. Claim count in `BLOG_CLAIMS.md` equals this index (106 active claims, 13 families; 16 F07 claims); final claim audit accepted (`BLOG_CLAIMS_AUDITED=PASS`).
3. Confirm each report path exists in `analysis/f11_v16/drafts/v16_drafts_manifest.json` and the manifest hash matches; confirm fixed path returns the same SHA-256 as the local file.
4. Recompute scripts for F01–F08, F10 and F11 (see §2) are documented; final results are in `REMOTE_VERIFICATION.json`.
5. Final gate count and six judgements are from `FINAL_ACCEPTANCE.json` (23 gates; 17 PASS / 2 PASS_WITH_SCOPE / 1 PASS_WITH_DEVIATION / 1 FAIL_UNRESOLVED_REFERENCE_INCONSISTENCY / 1 NOT_CLEAN / 1 F06_V16_COMPLETE_NO_EVALUATOR_DEFECT).

*End of evidence index — FINAL. All paths are anchored to the final content commit.*
