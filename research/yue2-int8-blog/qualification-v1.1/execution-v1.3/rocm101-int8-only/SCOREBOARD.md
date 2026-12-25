# YuE2 INT8 B-only Scoreboard (execution-v1.3/rocm101-int8-only)

Updated: `2026-12-25T16:40:30Z`. **Only arm B**; A/R are historical and excluded. Missing values are `PENDING`, never zero.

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

- Generation: public unique B 204/384; local valid B 204/384; new A jobs 0.
- ASR repeats: 816/1536; backends `{'transformers-rocm-fallback': 816}`; native vLLM qualified: **False**.
- Candidate metric values: 1020/1920 — PER 204/384, SongBench 204/384, MuQ-MuLan 204/384, AllMusicCaps 204/384, Q3O 204/384.
- Selected: 101/192 rows; five-metric complete 101/192; selected values 505/960.

## Scores (B only, provisional until denominators close)

| Slice | n | PER micro % ↓ | SongBench ↑ | MuQ-MuLan ↑ | AllMusicCaps ↑ | Q3O ↑ |
|---|---:|---:|---:|---:|---:|---:|
| Selected 192 (complete rows only) | 101 | 18.073703 | 6.695662 | 0.504694 | 0.419585 | 4.756279 |
| All 384 candidates | 204 | 34.477066 | 6.698039 | 0.504065 | 0.416263 | 4.729982 |
| Chinese prompts (candidates) | 99 | 19.553388 | 6.741666 | 0.515831 | 0.406446 | 4.701518 |
| English prompts (candidates) | 105 | 47.548986 | 6.656904 | 0.492971 | 0.425519 | 4.756819 |
| Chinese prompts (selected) | 49 | 15.622522 | 6.738730 | 0.519834 | 0.404543 | 4.770475 |
| English prompts (selected) | 52 | 20.222974 | 6.655079 | 0.490428 | 0.433759 | 4.742902 |

## Per-metric coverage

| Metric | Candidates n/384 | Selected n/192 |
|---|---:|---:|
| PER | 204/384 | 101/192 |
| SongBench | 204/384 | 101/192 |
| MuQ-MuLan | 204/384 | 101/192 |
| AllMusicCaps | 204/384 | 101/192 |
| Q3O | 204/384 | 101/192 |

## Blockers / explicit claims status

- B generation 204/384 public, local 204; remaining slots PENDING.
- B ASR repeats 816/1536 ({'transformers-rocm-fallback': 816}); native vLLM qualified=False.
- B candidate metric values 1020/1920: PER=204/384, SongBench=204/384, MuQ-MuLan=204/384, AllMusicCaps=204/384, Q3O=204/384
- B selected rows 101/192, five-metric complete 101/192, selected values 505/960.
- Numerical lossless thresholds not met; do not claim lossless INT8/fused quant. dequant_rel_l2_max=0.002319579478353262; tolerance_check={"code_agreement_ok": true, "code_max_diff_ok": true, "dequant_rel_l2_ok": false, "edge_scale_rel_diff_ok": true, "gemv_exact_ok": true, "gemv_rel_l2_ok": true, "scale_rel_diff_ok": true}
- B-only public readback verification receipt pending.
- Claims: see `BLOG_CLAIMS.md`; numerical losslessness is **not** claimed unless thresholds pass.
- Recompute from public files only: `python3 analysis/recompute_public_B.py --root <D> --mode PARTIAL|FINAL`.
- Acceptance: `python3 scripts/validate_public_B.py --root <D> --mode PARTIAL|FINAL`.
