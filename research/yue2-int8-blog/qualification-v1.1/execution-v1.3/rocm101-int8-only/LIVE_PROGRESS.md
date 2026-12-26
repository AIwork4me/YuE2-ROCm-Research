# YuE2 INT8 1.3 — LIVE PROGRESS (B-only, execution-v1.3/rocm101-int8-only)

- Updated UTC: `2026-12-26T15:57:02Z`
- Supervisor: pid=438842 phase=`PUBLISHING` status=`PUBLISHING` heartbeat=`2026-12-26T15:56:57Z`
- Task: GitHub publish + remote readback verification
- Arm: **B only** (A/R jobs: 0)
- Generation B: local valid 384/384; public unique 384/384
- ASR B: 1536/1536 (backends {'transformers-rocm-fallback': 1536}; native_vllm=False)
- Candidate metric values B: 1920/1920 (PER 384/384, SongBench 384/384, MuQ-MuLan 384/384, AllMusicCaps 384/384, Q3O 384/384)
- Five-metric complete B candidates: local pending metric jobs=0
- Selected B: 192/192; five-metric complete 192/192; selected values 960/960
- Gates: `{"ACCELERATION_AUDIT": "PASS", "ASR_FULL": "PASS", "BLOG_READY": "BLOCKED", "EXTENDED_EVAL": "PASS", "GEN_FULL": "PASS", "NATIVE_PER": "FAIL", "NUMERICS": "FAIL", "REMOTE_VERIFIED": "PENDING", "STANDARD_EVAL": "PASS"}`
- Latest verified data commit: `89853b3c0ec1b4fb0c533cda1d71d7629c61770b`

## Blockers

- Numerical lossless thresholds not met; do not claim lossless INT8/fused quant. dequant_rel_l2_max=0.002319579478353262; tolerance_check={"code_agreement_ok": true, "code_max_diff_ok": true, "dequant_rel_l2_ok": false, "edge_scale_rel_diff_ok": true, "gemv_exact_ok": true, "gemv_rel_l2_ok": true, "scale_rel_diff_ok": true}
- B-only public readback verification receipt pending.
