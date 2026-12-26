# YuE2 INT8 B-only Scoreboard (execution-v1.3/rocm101-int8-only)

Updated: `2026-12-26T03:23:15Z`. **Only arm B**; A/R are historical and excluded. Missing values are `PENDING`, never zero.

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

- Generation: public unique B 292/384; local valid B 292/384; new A jobs 0.
- ASR repeats: 1168/1536; backends `{'transformers-rocm-fallback': 1168}`; native vLLM qualified: **False**.
- Candidate metric values: 1460/1920 — PER 292/384, SongBench 292/384, MuQ-MuLan 292/384, AllMusicCaps 292/384, Q3O 292/384.
- Selected: 145/192 rows; five-metric complete 145/192; selected values 725/960.

## Scores (B only, provisional until denominators close)

| Slice | n | PER micro % ↓ | SongBench ↑ | MuQ-MuLan ↑ | AllMusicCaps ↑ | Q3O ↑ |
|---|---:|---:|---:|---:|---:|---:|
| Selected 192 (complete rows only) | 145 | 17.496233 | 6.701480 | 0.501222 | 0.420009 | 4.683266 |
| All 384 candidates | 292 | 37.799744 | 6.708841 | 0.496287 | 0.414169 | 4.690227 |
| Chinese prompts (candidates) | 136 | 20.420872 | 6.774385 | 0.510888 | 0.401008 | 4.666750 |
| English prompts (candidates) | 156 | 51.541824 | 6.651699 | 0.483558 | 0.425642 | 4.710694 |
| Chinese prompts (selected) | 68 | 16.708244 | 6.771917 | 0.516722 | 0.401058 | 4.684093 |
| English prompts (selected) | 77 | 18.129108 | 6.639275 | 0.487533 | 0.436745 | 4.682536 |

## Per-metric coverage

| Metric | Candidates n/384 | Selected n/192 |
|---|---:|---:|
| PER | 292/384 | 145/192 |
| SongBench | 292/384 | 145/192 |
| MuQ-MuLan | 292/384 | 145/192 |
| AllMusicCaps | 292/384 | 145/192 |
| Q3O | 292/384 | 145/192 |

## Blockers / explicit claims status

- B generation 292/384 public, local 292; remaining slots PENDING.
- B ASR repeats 1168/1536 ({'transformers-rocm-fallback': 1168}); native vLLM qualified=False.
- B candidate metric values 1460/1920: PER=292/384, SongBench=292/384, MuQ-MuLan=292/384, AllMusicCaps=292/384, Q3O=292/384
- B selected rows 145/192, five-metric complete 145/192, selected values 725/960.
- Numerical lossless thresholds not met; do not claim lossless INT8/fused quant. dequant_rel_l2_max=0.002319579478353262; tolerance_check={"code_agreement_ok": true, "code_max_diff_ok": true, "dequant_rel_l2_ok": false, "edge_scale_rel_diff_ok": true, "gemv_exact_ok": true, "gemv_rel_l2_ok": true, "scale_rel_diff_ok": true}
- B-only public readback verification receipt pending.
- Claims: see `BLOG_CLAIMS.md`; numerical losslessness is **not** claimed unless thresholds pass.
- Recompute from public files only: `python3 analysis/recompute_public_B.py --root <D> --mode PARTIAL|FINAL`.
- Acceptance: `python3 scripts/validate_public_B.py --root <D> --mode PARTIAL|FINAL`.
