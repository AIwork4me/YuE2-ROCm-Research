# YuE2 INT8 B-only Scoreboard (execution-v1.3/rocm101-int8-only)

Updated: `2026-12-25T04:06:23Z`. **Only arm B**; A/R are historical and excluded. Missing values are `PENDING`, never zero.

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

- Generation: public unique B 116/384; local valid B 116/384; new A jobs 0.
- ASR repeats: 432/1536; backends `{'transformers-rocm-fallback': 432}`; native vLLM qualified: **False**.
- Candidate metric values: 540/1920 — PER 108/384, SongBench 108/384, MuQ-MuLan 108/384, AllMusicCaps 108/384, Q3O 108/384.
- Selected: 53/192 rows; five-metric complete 53/192; selected values 265/960.

## Scores (B only, provisional until denominators close)

| Slice | n | PER micro % ↓ | SongBench ↑ | MuQ-MuLan ↑ | AllMusicCaps ↑ | Q3O ↑ |
|---|---:|---:|---:|---:|---:|---:|
| Selected 192 (complete rows only) | 53 | 17.403787 | 6.691318 | 0.510054 | 0.433519 | 4.806558 |
| All 384 candidates | 108 | 35.160163 | 6.709653 | 0.509648 | 0.431935 | 4.800191 |
| Chinese prompts (candidates) | 53 | 19.669257 | 6.792066 | 0.522448 | 0.419529 | 4.789182 |
| English prompts (candidates) | 55 | 50.142065 | 6.630236 | 0.497314 | 0.443889 | 4.810801 |
| Chinese prompts (selected) | 26 | 16.970697 | 6.758536 | 0.525647 | 0.410670 | 4.803062 |
| English prompts (selected) | 27 | 17.818334 | 6.626589 | 0.495038 | 0.455521 | 4.809925 |

## Per-metric coverage

| Metric | Candidates n/384 | Selected n/192 |
|---|---:|---:|
| PER | 108/384 | 53/192 |
| SongBench | 108/384 | 53/192 |
| MuQ-MuLan | 108/384 | 53/192 |
| AllMusicCaps | 108/384 | 53/192 |
| Q3O | 108/384 | 53/192 |

## Blockers / explicit claims status

- B generation 116/384 public, local 116; remaining slots PENDING.
- B ASR repeats 432/1536 ({'transformers-rocm-fallback': 432}); native vLLM qualified=False.
- B candidate metric values 540/1920: PER=108/384, SongBench=108/384, MuQ-MuLan=108/384, AllMusicCaps=108/384, Q3O=108/384
- B selected rows 53/192, five-metric complete 53/192, selected values 265/960.
- Numerical lossless thresholds not met; do not claim lossless INT8/fused quant. dequant_rel_l2_max=0.002319579478353262; tolerance_check={"code_agreement_ok": true, "code_max_diff_ok": true, "dequant_rel_l2_ok": false, "edge_scale_rel_diff_ok": true, "gemv_exact_ok": true, "gemv_rel_l2_ok": true, "scale_rel_diff_ok": true}
- B-only public readback verification receipt pending.
- Claims: see `BLOG_CLAIMS.md`; numerical losslessness is **not** claimed unless thresholds pass.
- Recompute from public files only: `python3 analysis/recompute_public_B.py --root <D> --mode PARTIAL|FINAL`.
- Acceptance: `python3 scripts/validate_public_B.py --root <D> --mode PARTIAL|FINAL`.
