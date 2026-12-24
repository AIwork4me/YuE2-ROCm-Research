# YuE2 INT8 1.3 — LIVE PROGRESS (B-only, execution-v1.3/rocm101-int8-only)

- Updated UTC: `2026-12-24T14:42:12Z`
- Supervisor: pid=418574 phase=`RECOVERING` status=`RUNNING` heartbeat=`2026-12-24T14:40:19Z`
- Task: supervisor exiting
- Arm: **B only** (A/R jobs: 0)
- Generation B: local valid 4/384; public unique 4/384
- ASR B: 16/1536 (backends {'transformers-rocm-fallback': 16}; native_vllm=False)
- Candidate metric values B: 20/1920 (PER 4/384, SongBench 4/384, MuQ-MuLan 4/384, AllMusicCaps 4/384, Q3O 4/384)
- Five-metric complete B candidates: local pending metric jobs=0
- Selected B: 2/192; five-metric complete 2/192; selected values 10/960
- Gates: `{"ACCELERATION_AUDIT": "PASS", "ASR_FULL": "PARTIAL", "BLOG_READY": "BLOCKED", "EXTENDED_EVAL": "PARTIAL", "GEN_FULL": "PARTIAL", "NATIVE_PER": "FAIL", "NUMERICS": "FAIL", "REMOTE_VERIFIED": "PENDING", "STANDARD_EVAL": "PARTIAL"}`
- Latest verified data commit: `None`

## Blockers

- B generation 4/384 public, local 4; remaining slots PENDING.
- B ASR repeats 16/1536 ({'transformers-rocm-fallback': 16}); native vLLM qualified=False.
- B candidate metric values 20/1920: PER=4/384, SongBench=4/384, MuQ-MuLan=4/384, AllMusicCaps=4/384, Q3O=4/384
- B selected rows 2/192, five-metric complete 2/192, selected values 10/960.
- Numerical lossless thresholds not met; do not claim lossless INT8/fused quant. PENDING
- B-only public readback verification receipt pending.
