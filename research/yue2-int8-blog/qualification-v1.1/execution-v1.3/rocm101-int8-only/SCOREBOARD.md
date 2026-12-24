# YuE2 INT8 B-only Scoreboard (execution-v1.3/rocm101-int8-only)

Updated: `2026-12-24T21:28:15Z`. **Only arm B**; A/R are historical and excluded. Missing values are `PENDING`, never zero.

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

- Generation: public unique B 60/384; local valid B 60/384; new A jobs 0.
- ASR repeats: 240/1536; backends `{'transformers-rocm-fallback': 240}`; native vLLM qualified: **False**.
- Candidate metric values: 300/1920 — PER 60/384, SongBench 60/384, MuQ-MuLan 60/384, AllMusicCaps 60/384, Q3O 60/384.
- Selected: 29/192 rows; five-metric complete 29/192; selected values 145/960.

## Scores (B only, provisional until denominators close)

| Slice | n | PER micro % ↓ | SongBench ↑ | MuQ-MuLan ↑ | AllMusicCaps ↑ | Q3O ↑ |
|---|---:|---:|---:|---:|---:|---:|
| Selected 192 (complete rows only) | 29 | 16.155641 | 6.686699 | 0.505020 | 0.425312 | 4.823974 |
| All 384 candidates | 60 | 19.092859 | 6.727771 | 0.500541 | 0.421539 | 4.819296 |
| Chinese prompts (candidates) | 32 | 21.107842 | 6.839736 | 0.503666 | 0.418015 | 4.832473 |
| English prompts (candidates) | 28 | 16.840466 | 6.599812 | 0.496969 | 0.425566 | 4.804237 |
| Chinese prompts (selected) | 16 | 18.533715 | 6.785957 | 0.508939 | 0.416391 | 4.828413 |
| English prompts (selected) | 13 | 13.385046 | 6.564535 | 0.500196 | 0.436290 | 4.818510 |

## Per-metric coverage

| Metric | Candidates n/384 | Selected n/192 |
|---|---:|---:|
| PER | 60/384 | 29/192 |
| SongBench | 60/384 | 29/192 |
| MuQ-MuLan | 60/384 | 29/192 |
| AllMusicCaps | 60/384 | 29/192 |
| Q3O | 60/384 | 29/192 |

## Blockers / explicit claims status

- B generation 60/384 public, local 60; remaining slots PENDING.
- B ASR repeats 240/1536 ({'transformers-rocm-fallback': 240}); native vLLM qualified=False.
- B candidate metric values 300/1920: PER=60/384, SongBench=60/384, MuQ-MuLan=60/384, AllMusicCaps=60/384, Q3O=60/384
- B selected rows 29/192, five-metric complete 29/192, selected values 145/960.
- Numerical lossless thresholds not met; do not claim lossless INT8/fused quant. dequant_rel_l2_max=0.002319579478353262; tolerance_check={"code_agreement_ok": true, "code_max_diff_ok": true, "dequant_rel_l2_ok": false, "edge_scale_rel_diff_ok": true, "gemv_exact_ok": true, "gemv_rel_l2_ok": true, "scale_rel_diff_ok": true}
- B-only public readback verification receipt pending.
- Claims: see `BLOG_CLAIMS.md`; numerical losslessness is **not** claimed unless thresholds pass.
- Recompute from public files only: `python3 analysis/recompute_public_B.py --root <D> --mode PARTIAL|FINAL`.
- Acceptance: `python3 scripts/validate_public_B.py --root <D> --mode PARTIAL|FINAL`.
