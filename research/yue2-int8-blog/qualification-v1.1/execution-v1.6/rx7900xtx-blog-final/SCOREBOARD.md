# SCOREBOARD — YuE2 INT8 v1.6 (FINAL)

> **联合评测更新**　[RX 7900 XTX 生成与 8060S 评分的五项结果](../blog-review/README.md)已覆盖 384 个候选和 192 个选优。下文的四项范围与 Q3O 取消状态仅指 RX 单机任务。
> The [joint review](../blog-review/README.md) adds Windows-native R3 Q3O scores. The original RX-only acceptance decisions below remain unchanged.

**Campaign:** `YUE2-INT8-1.6-RX7900XTX-BLOG-FINAL` · **Snapshot:** 2026-12-27T21:22:42Z · **Branch:** `validation/yue2-int8-v16-blog-final` · **PR:** #58

**Final gate counts:** {"PASS": 17, "FAIL_UNRESOLVED_REFERENCE_INCONSISTENCY": 1, "PASS_WITH_SCOPE": 2, "PASS_WITH_DEVIATION": 1, "NOT_CLEAN": 1, "F06_V16_COMPLETE_NO_EVALUATOR_DEFECT": 1}

| gate | status |
|---|---|
| BASELINE_INTEGRITY | **PASS** |
| ENVIRONMENT_IDENTITY | **PASS** |
| B1_GPU_EXECUTED | **PASS** |
| INT8_REFERENCE_VALIDATED | **PASS** |
| INT8_FIRST_DIVERGENCE_IDENTIFIED | **PASS** |
| INT8_ACTIVATION_NUMERICS | **FAIL_UNRESOLVED_REFERENCE_INCONSISTENCY** |
| INT8_FORCED_REPLAY | **PASS_WITH_SCOPE** |
| INT8_PRODUCTION_PERFORMANCE | **PASS_WITH_SCOPE** |
| VAE_COMPLETE_PAIRING | **PASS** |
| VAE_NUMERICS | **PASS** |
| VAE_REPEATABILITY | **PASS_WITH_DEVIATION** |
| VAE_WINNER_STABILITY | **NOT_CLEAN** |
| ASR_BATCH_CAUSAL_EXPERIMENT | **PASS** |
| ASR_ENVIRONMENT_ISOLATION | **PASS** |
| NATIVE_PER_ANOMALY_AUDIT | **F06_V16_COMPLETE_NO_EVALUATOR_DEFECT** |
| R_B_PERFORMANCE_ABLATION | **PASS** |
| HIP_GRAPH_REGRESSION | **PASS** |
| FOUR_METRIC_COVERAGE | **PASS** |
| WINNER_SELECTION_CORRECTNESS | **PASS** |
| RTF_COHORT_CORRECTNESS | **PASS** |
| BLOG_CLAIMS_AUDITED | **PASS** |
| GITHUB_PUBLISHED | **PASS** |
| REMOTE_VERIFIED | **PASS** |

## Final judgements

| judgement | value |
|---|---|
| ENGINEERING_BLOG_READY | **YES_WITH_SCOPE** |
| FOUR_METRIC_SCIENTIFIC_VALIDATION | **PASS_WITH_SCOPE** |
| INT8_NUMERICAL_QUALIFICATION | **NO_GO** |
| VAE_NUMERICAL_QUALIFICATION | **NOT_CLEAN** |
| AMD_EDITORIAL_REVIEW_READY | **NO** |
| FULL_FIVE_METRIC_WSB | **NOT_COMPLETED** |

**Overall:** Engineering blog = GO_WITH_SCOPE; full scientific qualification = NO_GO; INT8 numeric qualification = NO_GO; VAE numeric qualification = NOT_CLEAN; full five-metric WildSongBench = NOT_COMPLETED (Q3O CANCELLED_BY_USER, never run).

**Production:** B0 unchanged. No candidate passes both R_exact and R_oracle. F07 fixed-budget clear speedups (1.16-1.20x); natural-length CI includes 1.0 (no clear speedup).
