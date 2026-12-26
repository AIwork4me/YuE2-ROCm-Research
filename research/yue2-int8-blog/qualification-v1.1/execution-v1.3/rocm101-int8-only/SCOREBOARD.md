# YuE2 INT8 B-only Scoreboard (execution-v1.3/rocm101-int8-only)

Updated: `2026-12-26T15:14:39Z`. **Only arm B**; A/R are historical and excluded. Missing values are `PENDING`, never zero.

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

- Generation: public unique B 380/384; local valid B 380/384; new A jobs 0.
- ASR repeats: 1520/1536; backends `{'transformers-rocm-fallback': 1520}`; native vLLM qualified: **False**.
- Candidate metric values: 1900/1920 — PER 380/384, SongBench 380/384, MuQ-MuLan 380/384, AllMusicCaps 380/384, Q3O 380/384.
- Selected: 189/192 rows; five-metric complete 189/192; selected values 945/960.

## Scores (B only, provisional until denominators close)

| Slice | n | PER micro % ↓ | SongBench ↑ | MuQ-MuLan ↑ | AllMusicCaps ↑ | Q3O ↑ |
|---|---:|---:|---:|---:|---:|---:|
| Selected 192 (complete rows only) | 189 | 17.178567 | 6.708987 | 0.509970 | 0.412556 | 4.698998 |
| All 384 candidates | 380 | 36.134884 | 6.707289 | 0.503635 | 0.409064 | 4.707543 |
| Chinese prompts (candidates) | 186 | 20.704545 | 6.775365 | 0.516575 | 0.395496 | 4.710894 |
| English prompts (candidates) | 194 | 49.725190 | 6.642021 | 0.491228 | 0.422072 | 4.704330 |
| Chinese prompts (selected) | 93 | 16.706830 | 6.792440 | 0.522767 | 0.394671 | 4.717022 |
| English prompts (selected) | 96 | 17.599007 | 6.628143 | 0.497574 | 0.429882 | 4.681537 |

## Per-metric coverage

| Metric | Candidates n/384 | Selected n/192 |
|---|---:|---:|
| PER | 380/384 | 189/192 |
| SongBench | 380/384 | 189/192 |
| MuQ-MuLan | 380/384 | 189/192 |
| AllMusicCaps | 380/384 | 189/192 |
| Q3O | 380/384 | 189/192 |

## Blockers / explicit claims status

- B generation 380/384 public, local 380; remaining slots PENDING.
- B ASR repeats 1520/1536 ({'transformers-rocm-fallback': 1520}); native vLLM qualified=False.
- B candidate metric values 1900/1920: PER=380/384, SongBench=380/384, MuQ-MuLan=380/384, AllMusicCaps=380/384, Q3O=380/384
- B selected rows 189/192, five-metric complete 189/192, selected values 945/960.
- Numerical lossless thresholds not met; do not claim lossless INT8/fused quant. dequant_rel_l2_max=0.002319579478353262; tolerance_check={"code_agreement_ok": true, "code_max_diff_ok": true, "dequant_rel_l2_ok": false, "edge_scale_rel_diff_ok": true, "gemv_exact_ok": true, "gemv_rel_l2_ok": true, "scale_rel_diff_ok": true}
- B-only public readback verification receipt pending.
- Claims: see `BLOG_CLAIMS.md`; numerical losslessness is **not** claimed unless thresholds pass.
- Recompute from public files only: `python3 analysis/recompute_public_B.py --root <D> --mode PARTIAL|FINAL`.
- Acceptance: `python3 scripts/validate_public_B.py --root <D> --mode PARTIAL|FINAL`.
