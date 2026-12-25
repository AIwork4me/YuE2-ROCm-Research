# YuE2 INT8 1.3 — LIVE PROGRESS (B-only, execution-v1.3/rocm101-int8-only)

- Updated UTC: `2026-12-25T15:24:52Z`
- Supervisor: pid=438842 phase=`RUNNING` status=`RUNNING` heartbeat=`2026-12-25T15:24:51Z`
- Task: WSB generation batch: B_p164_c1,B_p159_c0,B_p159_c1,B_p012_c0...
- Arm: **B only** (A/R jobs: 0)
- Generation B: local valid 196/384; public unique 196/384
- ASR B: 784/1536 (backends {'transformers-rocm-fallback': 784}; native_vllm=False)
- Candidate metric values B: 980/1920 (PER 196/384, SongBench 196/384, MuQ-MuLan 196/384, AllMusicCaps 196/384, Q3O 196/384)
- Five-metric complete B candidates: local pending metric jobs=0
- Selected B: 97/192; five-metric complete 97/192; selected values 485/960
- Gates: `{"ACCELERATION_AUDIT": "PASS", "ASR_FULL": "PARTIAL", "BLOG_READY": "BLOCKED", "EXTENDED_EVAL": "PARTIAL", "GEN_FULL": "PARTIAL", "NATIVE_PER": "FAIL", "NUMERICS": "FAIL", "REMOTE_VERIFIED": "PENDING", "STANDARD_EVAL": "PARTIAL"}`
- Latest verified data commit: `89853b3c0ec1b4fb0c533cda1d71d7629c61770b`

## Blockers

- B generation 196/384 public, local 196; remaining slots PENDING.
- B ASR repeats 784/1536 ({'transformers-rocm-fallback': 784}); native vLLM qualified=False.
- B candidate metric values 980/1920: PER=196/384, SongBench=196/384, MuQ-MuLan=196/384, AllMusicCaps=196/384, Q3O=196/384
- B selected rows 97/192, five-metric complete 97/192, selected values 485/960.
- Numerical lossless thresholds not met; do not claim lossless INT8/fused quant. dequant_rel_l2_max=0.002319579478353262; tolerance_check={"code_agreement_ok": true, "code_max_diff_ok": true, "dequant_rel_l2_ok": false, "edge_scale_rel_diff_ok": true, "gemv_exact_ok": true, "gemv_rel_l2_ok": true, "scale_rel_diff_ok": true}
- B-only public readback verification receipt pending.
