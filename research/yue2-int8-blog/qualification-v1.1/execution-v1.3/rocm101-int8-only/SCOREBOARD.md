# YuE2 INT8 B-only Scoreboard (execution-v1.3/rocm101-int8-only)

Updated: `2026-12-24T15:18:37Z`. **Only arm B**; A/R are historical and excluded. Missing values are `PENDING`, never zero.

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

- Generation: public unique B 12/384; local valid B 12/384; new A jobs 0.
- ASR repeats: 16/1536; backends `{'transformers-rocm-fallback': 16}`; native vLLM qualified: **False**.
- Candidate metric values: 20/1920 — PER 4/384, SongBench 4/384, MuQ-MuLan 4/384, AllMusicCaps 4/384, Q3O 4/384.
- Selected: 2/192 rows; five-metric complete 2/192; selected values 10/960.

## Scores (B only, provisional until denominators close)

| Slice | n | PER micro % ↓ | SongBench ↑ | MuQ-MuLan ↑ | AllMusicCaps ↑ | Q3O ↑ |
|---|---:|---:|---:|---:|---:|---:|
| Selected 192 (complete rows only) | 2 | 7.978364 | 6.994877 | 0.456915 | 0.332371 | 4.695652 |
| All 384 candidates | 4 | 9.803922 | 6.886432 | 0.465250 | 0.347713 | 4.804348 |
| Chinese prompts (candidates) | 4 | 9.803922 | 6.886432 | 0.465250 | 0.347713 | 4.804348 |
| English prompts (candidates) | 0 | PENDING | PENDING | PENDING | PENDING | PENDING |
| Chinese prompts (selected) | 2 | 7.978364 | 6.994877 | 0.456915 | 0.332371 | 4.695652 |
| English prompts (selected) | 0 | PENDING | PENDING | PENDING | PENDING | PENDING |

## Per-metric coverage

| Metric | Candidates n/384 | Selected n/192 |
|---|---:|---:|
| PER | 4/384 | 2/192 |
| SongBench | 4/384 | 2/192 |
| MuQ-MuLan | 4/384 | 2/192 |
| AllMusicCaps | 4/384 | 2/192 |
| Q3O | 4/384 | 2/192 |

## Blockers / explicit claims status

- B generation 12/384 public, local 12; remaining slots PENDING.
- B ASR repeats 16/1536 ({'transformers-rocm-fallback': 16}); native vLLM qualified=False.
- B candidate metric values 20/1920: PER=4/384, SongBench=4/384, MuQ-MuLan=4/384, AllMusicCaps=4/384, Q3O=4/384
- B selected rows 2/192, five-metric complete 2/192, selected values 10/960.
- Numerical lossless thresholds not met; do not claim lossless INT8/fused quant. dequant_rel_l2_max=0.002319579478353262; tolerance_check={"code_agreement_ok": true, "code_max_diff_ok": true, "dequant_rel_l2_ok": false, "edge_scale_rel_diff_ok": true, "gemv_exact_ok": true, "gemv_rel_l2_ok": true, "scale_rel_diff_ok": true}
- B-only public readback verification receipt pending.
- Claims: see `BLOG_CLAIMS.md`; numerical losslessness is **not** claimed unless thresholds pass.
- Recompute from public files only: `python3 analysis/recompute_public_B.py --root <D> --mode PARTIAL|FINAL`.
- Acceptance: `python3 scripts/validate_public_B.py --root <D> --mode PARTIAL|FINAL`.
