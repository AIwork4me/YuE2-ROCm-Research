# YuE2 INT8 B-only Scoreboard (execution-v1.3/rocm101-int8-only)

Updated: `2026-12-25T05:16:49Z`. **Only arm B**; A/R are historical and excluded. Missing values are `PENDING`, never zero.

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

- Generation: public unique B 124/384; local valid B 124/384; new A jobs 0.
- ASR repeats: 496/1536; backends `{'transformers-rocm-fallback': 496}`; native vLLM qualified: **False**.
- Candidate metric values: 620/1920 — PER 124/384, SongBench 124/384, MuQ-MuLan 124/384, AllMusicCaps 124/384, Q3O 124/384.
- Selected: 61/192 rows; five-metric complete 61/192; selected values 305/960.

## Scores (B only, provisional until denominators close)

| Slice | n | PER micro % ↓ | SongBench ↑ | MuQ-MuLan ↑ | AllMusicCaps ↑ | Q3O ↑ |
|---|---:|---:|---:|---:|---:|---:|
| Selected 192 (complete rows only) | 61 | 16.769234 | 6.679033 | 0.505596 | 0.437296 | 4.776851 |
| All 384 candidates | 124 | 33.229347 | 6.702918 | 0.507089 | 0.432575 | 4.762589 |
| Chinese prompts (candidates) | 61 | 19.164388 | 6.767412 | 0.523500 | 0.418132 | 4.745360 |
| English prompts (candidates) | 63 | 46.748375 | 6.640471 | 0.491200 | 0.446561 | 4.779270 |
| Chinese prompts (selected) | 30 | 16.035899 | 6.722475 | 0.523852 | 0.410653 | 4.767332 |
| English prompts (selected) | 31 | 17.472300 | 6.636992 | 0.487928 | 0.463080 | 4.786064 |

## Per-metric coverage

| Metric | Candidates n/384 | Selected n/192 |
|---|---:|---:|
| PER | 124/384 | 61/192 |
| SongBench | 124/384 | 61/192 |
| MuQ-MuLan | 124/384 | 61/192 |
| AllMusicCaps | 124/384 | 61/192 |
| Q3O | 124/384 | 61/192 |

## Blockers / explicit claims status

- B generation 124/384 public, local 124; remaining slots PENDING.
- B ASR repeats 496/1536 ({'transformers-rocm-fallback': 496}); native vLLM qualified=False.
- B candidate metric values 620/1920: PER=124/384, SongBench=124/384, MuQ-MuLan=124/384, AllMusicCaps=124/384, Q3O=124/384
- B selected rows 61/192, five-metric complete 61/192, selected values 305/960.
- Numerical lossless thresholds not met; do not claim lossless INT8/fused quant. dequant_rel_l2_max=0.002319579478353262; tolerance_check={"code_agreement_ok": true, "code_max_diff_ok": true, "dequant_rel_l2_ok": false, "edge_scale_rel_diff_ok": true, "gemv_exact_ok": true, "gemv_rel_l2_ok": true, "scale_rel_diff_ok": true}
- B-only public readback verification receipt pending.
- Claims: see `BLOG_CLAIMS.md`; numerical losslessness is **not** claimed unless thresholds pass.
- Recompute from public files only: `python3 analysis/recompute_public_B.py --root <D> --mode PARTIAL|FINAL`.
- Acceptance: `python3 scripts/validate_public_B.py --root <D> --mode PARTIAL|FINAL`.
