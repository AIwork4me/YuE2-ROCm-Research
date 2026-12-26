# YuE2 INT8 B-only Scoreboard (execution-v1.3/rocm101-int8-only)

Updated: `2026-12-26T11:41:14Z`. **Only arm B**; A/R are historical and excluded. Missing values are `PENDING`, never zero.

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

- Generation: public unique B 356/384; local valid B 356/384; new A jobs 0.
- ASR repeats: 1424/1536; backends `{'transformers-rocm-fallback': 1424}`; native vLLM qualified: **False**.
- Candidate metric values: 1780/1920 — PER 356/384, SongBench 356/384, MuQ-MuLan 356/384, AllMusicCaps 356/384, Q3O 356/384.
- Selected: 177/192 rows; five-metric complete 177/192; selected values 885/960.

## Scores (B only, provisional until denominators close)

| Slice | n | PER micro % ↓ | SongBench ↑ | MuQ-MuLan ↑ | AllMusicCaps ↑ | Q3O ↑ |
|---|---:|---:|---:|---:|---:|---:|
| Selected 192 (complete rows only) | 177 | 16.942495 | 6.705854 | 0.507267 | 0.415686 | 4.697011 |
| All 384 candidates | 356 | 34.957590 | 6.707373 | 0.501593 | 0.411716 | 4.705892 |
| Chinese prompts (candidates) | 174 | 20.425702 | 6.772988 | 0.515179 | 0.398190 | 4.699836 |
| English prompts (candidates) | 182 | 47.741636 | 6.644642 | 0.488604 | 0.424646 | 4.711682 |
| Chinese prompts (selected) | 87 | 16.478900 | 6.782811 | 0.519952 | 0.397015 | 4.701611 |
| English prompts (selected) | 90 | 17.353696 | 6.631463 | 0.495006 | 0.433735 | 4.692564 |

## Per-metric coverage

| Metric | Candidates n/384 | Selected n/192 |
|---|---:|---:|
| PER | 356/384 | 177/192 |
| SongBench | 356/384 | 177/192 |
| MuQ-MuLan | 356/384 | 177/192 |
| AllMusicCaps | 356/384 | 177/192 |
| Q3O | 356/384 | 177/192 |

## Blockers / explicit claims status

- B generation 356/384 public, local 356; remaining slots PENDING.
- B ASR repeats 1424/1536 ({'transformers-rocm-fallback': 1424}); native vLLM qualified=False.
- B candidate metric values 1780/1920: PER=356/384, SongBench=356/384, MuQ-MuLan=356/384, AllMusicCaps=356/384, Q3O=356/384
- B selected rows 177/192, five-metric complete 177/192, selected values 885/960.
- Numerical lossless thresholds not met; do not claim lossless INT8/fused quant. dequant_rel_l2_max=0.002319579478353262; tolerance_check={"code_agreement_ok": true, "code_max_diff_ok": true, "dequant_rel_l2_ok": false, "edge_scale_rel_diff_ok": true, "gemv_exact_ok": true, "gemv_rel_l2_ok": true, "scale_rel_diff_ok": true}
- B-only public readback verification receipt pending.
- Claims: see `BLOG_CLAIMS.md`; numerical losslessness is **not** claimed unless thresholds pass.
- Recompute from public files only: `python3 analysis/recompute_public_B.py --root <D> --mode PARTIAL|FINAL`.
- Acceptance: `python3 scripts/validate_public_B.py --root <D> --mode PARTIAL|FINAL`.
