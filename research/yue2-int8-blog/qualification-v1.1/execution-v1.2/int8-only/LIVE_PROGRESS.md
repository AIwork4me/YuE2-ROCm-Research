# YuE2 INT8 1.2 — LIVE PROGRESS (B-only, execution-v1.2/int8-only)

- Updated UTC: `2026-12-24T11:27:00Z`
- Supervisor: pid=137563 phase=`RUNNING` status=`RUNNING` heartbeat=`2026-12-24T11:27:00Z`
- Task: WSB generation batch: B_p116_c1,B_p103_c0,B_p103_c1,B_p153_c0...
- Arm: **B only** (A/R jobs: 0)
- Generation B: local valid 20/384; public unique 17/384
- ASR B: 68/1536 (backends {'transformers-rocm-fallback': 68}; native_vllm=False)
- Candidate metric values B: 81/1920 (PER 17/384, SongBench 17/384, MuQ-MuLan 17/384, AllMusicCaps 17/384, Q3O 13/384)
- Five-metric complete B candidates: local pending metric jobs=35
- Selected B: 8/192; five-metric complete 6/192; selected values 38/960
- Gates: `{"ACCELERATION_AUDIT": "PASS", "ASR_FULL": "PARTIAL", "BLOG_READY": "BLOCKED", "EXTENDED_EVAL": "PARTIAL", "GEN_FULL": "PARTIAL", "NATIVE_PER": "FAIL", "NUMERICS": "FAIL", "REMOTE_VERIFIED": "PENDING", "STANDARD_EVAL": "PARTIAL"}`
- Latest verified data commit: `None`

## Blockers

- B generation 17/384 public, local 20; remaining slots PENDING.
- B ASR repeats 68/1536 ({'transformers-rocm-fallback': 68}); native vLLM qualified=False.
- B candidate metric values 81/1920: PER=17/384, SongBench=17/384, MuQ-MuLan=17/384, AllMusicCaps=17/384, Q3O=13/384
- B selected rows 8/192, five-metric complete 6/192, selected values 38/960.
- Numerical lossless thresholds not met; do not claim lossless INT8/fused quant. dequant_rel_l2_max=0.0016755200922489166; tolerance_check={"code_agreement_ok": true, "code_max_diff_ok": true, "dequant_rel_l2_ok": false, "edge_scale_rel_diff_ok": true, "gemv_exact_ok": true, "gemv_rel_l2_ok": true, "scale_rel_diff_ok": true}; forced_replay_R_B_top1=0.9693877551020408; relative_l2_max=0.05745270693216675; target top1>=0.99,l2<=0.01; historical_full_1154={'relative_l2_max': 0.07348810762749004, 'thresholds_pass': False, 'top1_match_rate': 0.9488734835355286}
- B-only public readback verification receipt pending.
