# YuE2 INT8 1.5 — SCOREBOARD (living snapshot)

**Updated UTC:** 2026-12-26T23:31:00Z · **Campaign:** YUE2-INT8-1.5-RX7900XTX-FINAL-QUALIFICATION
**Branch:** validation/yue2-int8-v15-final-qualification (base 2e3b348; PR #57 draft) · **Evidence root:** E
**Status:** review snapshot at 23:31Z; F02 PASS (hook-level); F05 single-audio native proof (NATIVE_PER_PASS PENDING); F03 in flight; F10 1024-budget group partial (gate PENDING); F12 interim remote verification PASS at 072621e1 (superseded after further updates).

## Coverage (v1.5 re-audit of the inherited v1.4 B0 ledger)

| quantity | v1.4 ledger | v1.5 target | v1.5 verified | gate |
|---|---:|---:|---:|---|
| Generation B | 384 | 384 | **384** (inherited B0, re-audited) | — (covered) |
| ASR repeats | 1536 | 1536 | **1536** (all `transformers-rocm-fallback`) | — (covered) |
| Candidate metric values | 1536 | 1920 | **1536** | `WSB_1920_PASS` = **FAIL** |
| Selected prompts | 192 | 192 | **192** (four-metric selection) | — (covered) |
| Selected metric values | 768 | 960 | **768** | `SELECTED_960_PASS` = **FAIL** |
| Q3O values | 0 | 384 | **0 — PENDING, not zero-filled** | `Q3O_FULL_PASS` = **BLOCKED** |

No fake zeros: not-yet-evaluated is PENDING. Inherited v1.4 numbers are frozen evidence, not a v1.5 PASS where the gate fails.
**EOS correction:** 376/384 ABC EOS, 378/384 semantic EOS; 10 candidates hit at least one generation cap (3 selected). "All 384 EOS/EOS" is wrong.

## Gate snapshot (18 gates)

| status | gates |
|---|---|
| **PASS (8)** | ENVIRONMENT_PASS, DATA_INTEGRITY_PASS, INT8_HARDWARE_PASS, HIP_GRAPH_PASS, DEEPSELECT_PASS (hook-level), BLOG_CLAIMS_AUDITED, GITHUB_PUBLISHED (interim), REMOTE_VERIFIED (interim) |
| **PASS_WITH_SCOPE (1)** | ASR_REPRODUCIBILITY_RESOLVED (attribution + D1/D2 reproduction; NOT remediated) |
| **FAIL (4)** | INT8_NUMERICS_PASS, FORCED_REPLAY_PASS, WSB_1920_PASS, SELECTED_960_PASS |
| **BLOCKED (1)** | Q3O_FULL_PASS |
| **PENDING (4)** | VAE_NUMERICS_PASS, VAE_PERFORMANCE_MEASURED, NATIVE_PER_PASS (single-audio only), PERFORMANCE_ATTRIBUTION_COMPLETE |

Judgements (details `FINAL_ACCEPTANCE.json`): ENGINEERING_BLOG_READY = YES_WITH_SCOPE; FULL_SCIENTIFIC_QUALIFICATION = NO; AMD_PUBLICATION_REVIEW_READY = NO.

## Headline numbers (single snapshot; RX 7900 XTX only)

- Offline weighted RTF **0.93815195**, P50 0.910882, P95 1.106166, mean 0.921264; RTF<1 308/384; Σwall 81,364.538 s / Σaudio 86,728.528 s. Not streaming.
- All-384: micro PER 37.616932% (inflated by retained ASR truncation; not a quality estimate), SongBench 6.709830, MuQ-MuLan 0.501164, AllMusicCaps 0.405755, Q3O PENDING.
- Selected-192 (four-metric): micro PER 17.406889%, SongBench 6.716364, MuQ-MuLan 0.504464, AllMusicCaps 0.410076, Q3O PENDING.
- INT8 numeric gate: dequant rel L2 max **0.00151846 > 1e-4 (FAIL)**; corrected reference 0/6,164,480 mismatch; forced replay top-1 **0.961738** < 0.99, rel-L2 max **0.059733** > 0.01 (FAIL).
- Native ROCm vLLM PER: 0/1536 (vLLM 0.36.0 load → audio encoder F.conv2d hipErrorInvalidValue). ASR = transformers-rocm-fallback.
- Q3O 0/384 (BLOCKED).
- F05 PENDING: single-audio native vLLM transcription after kv_cache_memory_bytes=2.5e9 (B_p108_c1, 215 tokens, native PER 0.02075 vs fallback 0.06415, not transcript-identical); formal 1536 pending (0/1536).
- F10 PARTIAL (gate PENDING): 1024 budget group 10 pairs, ratio-of-sums 1.186345, CI [1.184537, 1.188321], 10/10>1; 2048/natural missing; semantic tokens differ 10/10.
- F12 interim: remote verification PASS at 072621e1bbd0e9052c74d68fc9cdf415906d9da2 (401 manifest entries, 0 mismatch/extra; recompute equal; doc links 0 broken). Superseded after further doc updates.
- F02 PASS (hook-level): 19/19 instrumented requests reconciled; AR replays 43,701/43,701 (9814 abc + 53 transition + 33834 semantic); NAR 1,216/1,216; 51/51 topk calls on fused_small_k; 8 AR captures 8/8; 0 eager fallback; hook digest c090b684…; outputs bit-identical to uninstrumented (short, zh_full); no device-side topk count.
