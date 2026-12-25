# YuE2 INT8 B-only Scoreboard (execution-v1.3/rocm101-int8-only)

Updated: `2026-12-25T18:45:56Z`. **Only arm B**; A/R are historical and excluded. Missing values are `PENDING`, never zero.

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

- Generation: public unique B 220/384; local valid B 220/384; new A jobs 0.
- ASR repeats: 880/1536; backends `{'transformers-rocm-fallback': 880}`; native vLLM qualified: **False**.
- Candidate metric values: 1100/1920 — PER 220/384, SongBench 220/384, MuQ-MuLan 220/384, AllMusicCaps 220/384, Q3O 220/384.
- Selected: 109/192 rows; five-metric complete 109/192; selected values 545/960.

## Scores (B only, provisional until denominators close)

| Slice | n | PER micro % ↓ | SongBench ↑ | MuQ-MuLan ↑ | AllMusicCaps ↑ | Q3O ↑ |
|---|---:|---:|---:|---:|---:|---:|
| Selected 192 (complete rows only) | 109 | 17.674790 | 6.701033 | 0.505649 | 0.420908 | 4.719270 |
| All 384 candidates | 220 | 32.924410 | 6.696338 | 0.505097 | 0.417148 | 4.710400 |
| Chinese prompts (candidates) | 105 | 19.122081 | 6.735176 | 0.518500 | 0.410244 | 4.666029 |
| English prompts (candidates) | 115 | 44.446640 | 6.660877 | 0.492860 | 0.423452 | 4.750912 |
| Chinese prompts (selected) | 52 | 15.408568 | 6.733393 | 0.521539 | 0.408631 | 4.700163 |
| English prompts (selected) | 57 | 19.563443 | 6.671511 | 0.491153 | 0.432107 | 4.736702 |

## Per-metric coverage

| Metric | Candidates n/384 | Selected n/192 |
|---|---:|---:|
| PER | 220/384 | 109/192 |
| SongBench | 220/384 | 109/192 |
| MuQ-MuLan | 220/384 | 109/192 |
| AllMusicCaps | 220/384 | 109/192 |
| Q3O | 220/384 | 109/192 |

## Blockers / explicit claims status

- B generation 220/384 public, local 220; remaining slots PENDING.
- B ASR repeats 880/1536 ({'transformers-rocm-fallback': 880}); native vLLM qualified=False.
- B candidate metric values 1100/1920: PER=220/384, SongBench=220/384, MuQ-MuLan=220/384, AllMusicCaps=220/384, Q3O=220/384
- B selected rows 109/192, five-metric complete 109/192, selected values 545/960.
- Numerical lossless thresholds not met; do not claim lossless INT8/fused quant. dequant_rel_l2_max=0.002319579478353262; tolerance_check={"code_agreement_ok": true, "code_max_diff_ok": true, "dequant_rel_l2_ok": false, "edge_scale_rel_diff_ok": true, "gemv_exact_ok": true, "gemv_rel_l2_ok": true, "scale_rel_diff_ok": true}
- B-only public readback verification receipt pending.
- Claims: see `BLOG_CLAIMS.md`; numerical losslessness is **not** claimed unless thresholds pass.
- Recompute from public files only: `python3 analysis/recompute_public_B.py --root <D> --mode PARTIAL|FINAL`.
- Acceptance: `python3 scripts/validate_public_B.py --root <D> --mode PARTIAL|FINAL`.
