# YuE2 INT8 1.3 — LIVE PROGRESS (B-only, execution-v1.3/rocm101-int8-only)

- Updated UTC: `2026-12-24T14:25:43Z`
- Supervisor: pid=None phase=`None` status=`None` heartbeat=`None`
- Task: see supervisor / RECOVERY_LOG
- Arm: **B only** (A/R jobs: 0)
- Generation B: local valid 4/384; public unique 4/384
- ASR B: 0/1536 (backends {}; native_vllm=False)
- Candidate metric values B: 0/1920 (PER 0/384, SongBench 0/384, MuQ-MuLan 0/384, AllMusicCaps 0/384, Q3O 0/384)
- Five-metric complete B candidates: local pending metric jobs=20
- Selected B: 0/192; five-metric complete 0/192; selected values 0/960
- Gates: `{"ACCELERATION_AUDIT": "PENDING", "ASR_FULL": "BLOCKED", "BLOG_READY": "BLOCKED", "EXTENDED_EVAL": "BLOCKED", "GEN_FULL": "PARTIAL", "NATIVE_PER": "FAIL", "NUMERICS": "FAIL", "REMOTE_VERIFIED": "PENDING", "STANDARD_EVAL": "BLOCKED"}`
- Latest verified data commit: `None`

## Blockers

- B generation 4/384 public, local 4; remaining slots PENDING.
- B ASR repeats 0/1536 ({}); native vLLM qualified=False.
- B candidate metric values 0/1920: PER=0/384, SongBench=0/384, MuQ-MuLan=0/384, AllMusicCaps=0/384, Q3O=0/384
- B selected rows 0/192, five-metric complete 0/192, selected values 0/960.
- Numerical lossless thresholds not met; do not claim lossless INT8/fused quant. PENDING
- ACCELERATION_AUDIT/runtime_manifest current-container evidence incomplete.
- B-only public readback verification receipt pending.
