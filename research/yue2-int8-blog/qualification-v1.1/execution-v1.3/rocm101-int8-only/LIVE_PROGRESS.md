# YuE2 INT8 1.3 — LIVE PROGRESS (B-only, execution-v1.3/rocm101-int8-only)

- Updated UTC: `2026-12-26T14:25:54Z`
- Supervisor: pid=438842 phase=`PUBLISHING` status=`PUBLISHING` heartbeat=`2026-12-26T14:25:52Z`
- Task: GitHub publish + remote readback verification
- Arm: **B only** (A/R jobs: 0)
- Generation B: local valid 380/384; public unique 380/384
- ASR B: 1488/1536 (backends {'transformers-rocm-fallback': 1488}; native_vllm=False)
- Candidate metric values B: 1860/1920 (PER 372/384, SongBench 372/384, MuQ-MuLan 372/384, AllMusicCaps 372/384, Q3O 372/384)
- Five-metric complete B candidates: local pending metric jobs=40
- Selected B: 185/192; five-metric complete 185/192; selected values 925/960
- Gates: `{"ACCELERATION_AUDIT": "PASS", "ASR_FULL": "PARTIAL", "BLOG_READY": "BLOCKED", "EXTENDED_EVAL": "PARTIAL", "GEN_FULL": "PARTIAL", "NATIVE_PER": "FAIL", "NUMERICS": "FAIL", "REMOTE_VERIFIED": "PENDING", "STANDARD_EVAL": "PARTIAL"}`
- Latest verified data commit: `89853b3c0ec1b4fb0c533cda1d71d7629c61770b`

## Blockers

- B generation 380/384 public, local 380; remaining slots PENDING.
- B ASR repeats 1488/1536 ({'transformers-rocm-fallback': 1488}); native vLLM qualified=False.
- B candidate metric values 1860/1920: PER=372/384, SongBench=372/384, MuQ-MuLan=372/384, AllMusicCaps=372/384, Q3O=372/384
- B selected rows 185/192, five-metric complete 185/192, selected values 925/960.
- Numerical lossless thresholds not met; do not claim lossless INT8/fused quant. dequant_rel_l2_max=0.002319579478353262; tolerance_check={"code_agreement_ok": true, "code_max_diff_ok": true, "dequant_rel_l2_ok": false, "edge_scale_rel_diff_ok": true, "gemv_exact_ok": true, "gemv_rel_l2_ok": true, "scale_rel_diff_ok": true}
- B-only public readback verification receipt pending.
