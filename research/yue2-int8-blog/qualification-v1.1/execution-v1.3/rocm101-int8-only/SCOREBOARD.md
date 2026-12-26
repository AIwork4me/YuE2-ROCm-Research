# YuE2 INT8 B-only Scoreboard (execution-v1.3/rocm101-int8-only)

Updated: `2026-12-26T05:32:34Z`. **Only arm B**; A/R are historical and excluded. Missing values are `PENDING`, never zero.

## Gates

| Gate | Status |
|---|---|
| GEN_FULL | PARTIAL |
| ASR_FULL | PARTIAL |
| EXTENDED_EVAL | PARTIAL |
| STANDARD_EVAL | PARTIAL |
| NUMERICS | FAIL |
| ACCELERATION_AUDIT | PASS |
| NATIVE_PER | FAIL |
| REMOTE_VERIFIED | PENDING |
| BLOG_READY | BLOCKED |

## Coverage (formal B denominators)

- Generation: public unique B 308/384; local valid B 308/384; new A jobs 0.
- ASR repeats: 1232/1536; backends `{'transformers-rocm-fallback': 1232}`; native vLLM qualified: **False**.
- Candidate metric values: 1540/1920 — PER 308/384, SongBench 308/384, MuQ-MuLan 308/384, AllMusicCaps 308/384, Q3O 308/384.
- Selected: 153/192 rows; five-metric complete 153/192; selected values 765/960.

## Scores (B only, provisional until denominators close)

| Slice | n | PER micro % ↓ | SongBench ↑ | MuQ-MuLan ↑ | AllMusicCaps ↑ | Q3O ↑ |
|---|---:|---:|---:|---:|---:|---:|
| Selected 192 (complete rows only) | 153 | 17.247976 | 6.705260 | 0.502790 | 0.415752 | 4.696015 |
| All 384 candidates | 308 | 36.887985 | 6.705943 | 0.498189 | 0.411458 | 4.700482 |
| Chinese prompts (candidates) | 145 | 20.882800 | 6.759173 | 0.513523 | 0.402696 | 4.682508 |
| English prompts (candidates) | 163 | 49.832824 | 6.658590 | 0.484548 | 0.419252 | 4.716472 |
| Chinese prompts (selected) | 72 | 16.881363 | 6.765389 | 0.518470 | 0.401216 | 4.701643 |
| English prompts (selected) | 81 | 17.544011 | 6.651812 | 0.488852 | 0.428672 | 4.691012 |

## Per-metric coverage

| Metric | Candidates n/384 | Selected n/192 |
|---|---:|---:|
| PER | 308/384 | 153/192 |
| SongBench | 308/384 | 153/192 |
| MuQ-MuLan | 308/384 | 153/192 |
| AllMusicCaps | 308/384 | 153/192 |
| Q3O | 308/384 | 153/192 |

## Blockers / explicit claims status

- B generation 308/384 public, local 308; remaining slots PENDING.
- B ASR repeats 1232/1536 ({'transformers-rocm-fallback': 1232}); native vLLM qualified=False.
- B candidate metric values 1540/1920: PER=308/384, SongBench=308/384, MuQ-MuLan=308/384, AllMusicCaps=308/384, Q3O=308/384
- B selected rows 153/192, five-metric complete 153/192, selected values 765/960.
- Numerical lossless thresholds not met; do not claim lossless INT8/fused quant. dequant_rel_l2_max=0.002319579478353262; tolerance_check={"code_agreement_ok": true, "code_max_diff_ok": true, "dequant_rel_l2_ok": false, "edge_scale_rel_diff_ok": true, "gemv_exact_ok": true, "gemv_rel_l2_ok": true, "scale_rel_diff_ok": true}
- B-only public readback verification receipt pending.
- Claims: see `BLOG_CLAIMS.md`; numerical losslessness is **not** claimed unless thresholds pass.
- Recompute from public files only: `python3 analysis/recompute_public_B.py --root <D> --mode PARTIAL|FINAL`.
- Acceptance: `python3 scripts/validate_public_B.py --root <D> --mode PARTIAL|FINAL`.
