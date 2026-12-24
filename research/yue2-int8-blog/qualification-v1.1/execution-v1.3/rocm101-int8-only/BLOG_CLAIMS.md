# BLOG_CLAIMS — execution-v1.3 (living document; no unverified claims)

Status: **BLOCKED until full evaluation + remote verification complete**. Claims are data-driven and updated only from final public tables.

| Claim | Value / status | Gate |
|---|---|---|
| ROCm 10.1.0 restored | PASS (`ENVIRONMENT_VERIFICATION.json`, 8/8 checks) | ENVIRONMENT_RESTORED |
| ROCm 7.2.4 user-space contamination | ZERO (process maps audit) | DYNAMIC_LIBRARY_AUDIT |
| Native FlashAttention `seqused_k` | PASS correct + non-null | FLASH_ATTENTION_VERIFICATION |
| HIP graph capture/replay | pending audit run | HIP_GRAPH_VERIFICATION |
| INT8 gfx1100 DOT4 ISA | PASS (16 × `v_dot4_i32_i8` in production object) | INT8_ISA_VERIFICATION |
| AMD HIP fused quant | PASS (165 modules, fused dispatch) | runtime identity |
| RTF recovery vs historical 1.016318 | pending 4/4 completion | RTF_RECOVERY_REPORT |
| Full 384/384 B generation | pending | generation_runs_B.jsonl |
| 1,536 ASR repeats + five metrics | pending | metric_results_B.jsonl |
| Selected 192 five-metric scores | PENDING | selected_192_B.csv |
| Native vLLM PER | not yet qualified; Transformers ROCm engine must be disclosed as fallback if used | NATIVE_PER |
| Numerical losslessness | not claimed; judge from evidence thresholds | NUMERICS |

Never claim: W7900 (must be W7900D), NVIDIA/CUDA equivalence, A/B speedup (no A jobs in v1.3), native vLLM when fallback used, incomplete denominators, lossless INT8 without thresholds passing.
