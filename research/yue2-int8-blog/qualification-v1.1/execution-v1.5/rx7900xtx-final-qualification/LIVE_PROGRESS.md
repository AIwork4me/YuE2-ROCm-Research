# YuE2 INT8 1.5 — LIVE PROGRESS

- Updated UTC: 2026-12-26T23:31:00Z
- Phase: PHASE1_EXECUTION_IN_PROGRESS (F02 PASS; F12 interim remote verification PASS at 072621e1; F05 PENDING single-audio proof; F03 in flight; F10 1024 group partial (gate PENDING))
- Branch: validation/yue2-int8-v15-final-qualification (base 2e3b348), PR #57 draft open
- F01 PASS: v15 env re-verified 8/8; anchor clean; no newer remote work; v1.3/v1.4 untouched.
- F04 FAIL retained: old-ref dequant 0.00151846 > 1e-4; corrected ref 0/6,164,480, six activation-level PASS; forced replay 0.961738 / 0.059733 FAIL; B1 not run.
- F06 PASS_WITH_SCOPE: 223 audio-identical / 31 PER differ / 12 >1pp / max 72.3935pp; 57 / 2 winner flips; attribution patch 0011 batch 8→1 + near-tie; D1/D2 full-env reproduce 8/8; NOT remediated; env isolation + batch8 replay pending.
- F05 PENDING: vLLM 0.36.0+rocm101/Py3.14 built; Qwen3-ASR loaded 83.17 s; first-audio F.conv2d hipErrorInvalidValue (20/20) fixed via kv_cache_memory_bytes=2.5e9; single native transcript B_p108_c1 (215 tokens, native PER 0.02075 vs fallback 0.06415, not transcript-identical); formal 1536 pending (0/1536); all ledger ASR = transformers-rocm-fallback.
- F07 BLOCKED: Q3O 0/384; 39.38 GiB streamed experts vs 23.47 GiB host RAM; 13/35 load PASS; disk store tensor equality PASS; single-audio probe pending.
- F02 PASS (hook-level): 19/19 instrumented requests reconciled (warmup, fixed short, zh full, en full, long song, 4 shape switches, 8 consecutive, 2 trace probes); AR replays 43701/43701 (9814 abc + 53 transition + 33834 semantic); NAR 1216/1216; 51/51 topk calls on fused_small_k; 8 AR captures 8/8; 0 eager fallback; 15/15 hook sites; digest c090b684…; output bit-identical to uninstrumented (short, zh_full); no kernel-level topk count.
- F03 RUNNING: V1 start1 completed 23:35:27Z (rc=0); V1 start2 / V0 runs and analysis pending (smoke: boundary1024 cold 4.136 s / steady 0.412 s / write 0.063 s; peak reserved 9.026 GB).
- F10 PARTIAL (gate PENDING): 1024 budget group complete at 23:32:13Z — 10 pairs, sum T_R 258.828 s / T_B 218.173 s, ratio-of-sums 1.186345 (CI [1.184537, 1.188321]), 10/10>1, S06 done; 2048 0/5 + natural 0/8 missing, forced replay null, semantic tokens differ 10/10. RTF recompute done (0.93815195 / P50 0.910882 / P95 1.106166 / 308/384 <1). Next: f05_batch_validation released 23:33:36Z (rc=143); f03_v1_start1 done 23:35:27Z; f05_native_per_seq1536 acquired 23:35:27Z (seq mode after batch4 validation rejected).
- F08/F09 recompute done: 4/5 metrics; 1536/1920 (FAIL), 768/960 (FAIL); selected-192 four-metric.
- F11 docs snapshot written: BLOG_ZH/EN, BLOG_CLAIMS, AUTHOR_REVIEW, EVIDENCE_INDEX, TECHNICAL_BRIEF_EN, FINAL_REPORT_ZH, LIMITATIONS, REPRODUCE, WSB_FULL_RESULTS, FINAL_ACCEPTANCE.
- GPU: single-slot flock state-v15/gpu.lock; f10_smoke_1024 released 23:32:13Z (rc=0, 20 valid members); f05_batch_validation acquired 23:32:13Z.
- Next: collect F03/F10; lead F12 commit/manifest/publish/remote verification; update FINAL_ACCEPTANCE + hashes before publish.
- F12 interim: remote verification PASS at 072621e1bbd0e9052c74d68fc9cdf415906d9da2 (401 manifest entries, 0 mismatch/missing/extra; recompute PASS_4_OF_5_NO_Q3O; doc links 0 broken). Interim snapshot; will be superseded after F05/VAE/F10 updates. Gate counts: 8 PASS / 4 FAIL / 1 BLOCKED / 4 PENDING / 1 PASS_WITH_SCOPE.
