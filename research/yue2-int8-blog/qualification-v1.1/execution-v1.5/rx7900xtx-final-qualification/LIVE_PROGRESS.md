# YuE2 INT8 1.5 — LIVE PROGRESS

- Updated UTC: 2026-12-26T23:05:00Z
- Phase: PHASE1_EXECUTION_IN_PROGRESS (F11 snapshot written; F02/F03/F10 in flight; F12 lead-owned)
- Branch: validation/yue2-int8-v15-final-qualification (base 2e3b348), PR #57 draft open
- F01 PASS: v15 env re-verified 8/8; anchor clean; no newer remote work; v1.3/v1.4 untouched.
- F04 FAIL retained: old-ref dequant 0.00151846 > 1e-4; corrected ref 0/6,164,480, six activation-level PASS; forced replay 0.961738 / 0.059733 FAIL; B1 not run.
- F06 PASS_WITH_SCOPE: 223 audio-identical / 31 PER differ / 12 >1pp / max 72.3935pp; 57 / 2 winner flips; attribution patch 0011 batch 8→1 + near-tie; D1/D2 full-env reproduce 8/8; NOT remediated; env isolation + batch8 replay pending.
- F05 BLOCKED: vLLM 0.36.0+rocm101/Py3.14 built; Qwen3-ASR loaded 83.17 s; first real audio fails audio encoder F.conv2d hipErrorInvalidValue; 20/20 probes; 0.19.1 unavailable (rocm721 only); 0/1536 native.
- F07 BLOCKED: Q3O 0/384; 39.38 GiB streamed experts vs 23.47 GiB host RAM; 13/35 load PASS; disk store tensor equality PASS; single-audio probe pending.
- F02 RUNNING: hook digest c090b684…; smoke 1154 observed==expected AR replays (127+3+1024) + NAR 64/64; instrumented matrix acquired lock 22:50:48Z; at snapshot 4 requests done (warmup, fixed-short, zh full, en full) — full matrix pending.
- F03 RUNNING: smoke only (V1 boundary1024: cold 4.136 s / steady 0.412 s / write 0.063 s; torch peak reserved 9.026 GB); full V0/V1 matrix pending.
- F10 RUNNING: RTF recompute done (0.93815195 / P50 0.910882 / P95 1.106166 / 308/384 <1); R/B ablation queued behind F02 (no result yet).
- F08/F09 recompute done: 4/5 metrics; 1536/1920 (FAIL), 768/960 (FAIL); selected-192 four-metric.
- F11 docs snapshot written: BLOG_ZH/EN, BLOG_CLAIMS, AUTHOR_REVIEW, EVIDENCE_INDEX, TECHNICAL_BRIEF_EN, FINAL_REPORT_ZH, LIMITATIONS, REPRODUCE, WSB_FULL_RESULTS, FINAL_ACCEPTANCE.
- GPU: single-slot flock state-v15/gpu.lock; f02_graph_matrix holds it since 22:50:48Z.
- Next: collect F02/F03/F10; lead F12 commit/manifest/publish/remote verification; update FINAL_ACCEPTANCE + hashes before publish.
