# YuE2 INT8 B-only Scoreboard (execution-v1.3/rocm101-int8-only)

Updated: `2026-12-26T10:13:46Z`. **Only arm B**; A/R are historical and excluded. Missing values are `PENDING`, never zero.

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

- Generation: public unique B 348/384; local valid B 348/384; new A jobs 0.
- ASR repeats: 1360/1536; backends `{'transformers-rocm-fallback': 1360}`; native vLLM qualified: **False**.
- Candidate metric values: 1700/1920 — PER 340/384, SongBench 340/384, MuQ-MuLan 340/384, AllMusicCaps 340/384, Q3O 340/384.
- Selected: 169/192 rows; five-metric complete 169/192; selected values 845/960.

## Scores (B only, provisional until denominators close)

| Slice | n | PER micro % ↓ | SongBench ↑ | MuQ-MuLan ↑ | AllMusicCaps ↑ | Q3O ↑ |
|---|---:|---:|---:|---:|---:|---:|
| Selected 192 (complete rows only) | 169 | 16.790478 | 6.712917 | 0.506235 | 0.413997 | 4.701603 |
| All 384 candidates | 340 | 35.034766 | 6.709387 | 0.501403 | 0.411179 | 4.709508 |
| Chinese prompts (candidates) | 170 | 19.858569 | 6.765899 | 0.514128 | 0.400474 | 4.698656 |
| English prompts (candidates) | 170 | 48.612747 | 6.652874 | 0.488678 | 0.421883 | 4.720361 |
| Chinese prompts (selected) | 85 | 15.898794 | 6.777065 | 0.518459 | 0.398118 | 4.706355 |
| English prompts (selected) | 84 | 17.595369 | 6.648005 | 0.493866 | 0.430066 | 4.696795 |

## Per-metric coverage

| Metric | Candidates n/384 | Selected n/192 |
|---|---:|---:|
| PER | 340/384 | 169/192 |
| SongBench | 340/384 | 169/192 |
| MuQ-MuLan | 340/384 | 169/192 |
| AllMusicCaps | 340/384 | 169/192 |
| Q3O | 340/384 | 169/192 |

## Blockers / explicit claims status

- B generation 348/384 public, local 348; remaining slots PENDING.
- B ASR repeats 1360/1536 ({'transformers-rocm-fallback': 1360}); native vLLM qualified=False.
- B candidate metric values 1700/1920: PER=340/384, SongBench=340/384, MuQ-MuLan=340/384, AllMusicCaps=340/384, Q3O=340/384
- B selected rows 169/192, five-metric complete 169/192, selected values 845/960.
- Numerical lossless thresholds not met; do not claim lossless INT8/fused quant. dequant_rel_l2_max=0.002319579478353262; tolerance_check={"code_agreement_ok": true, "code_max_diff_ok": true, "dequant_rel_l2_ok": false, "edge_scale_rel_diff_ok": true, "gemv_exact_ok": true, "gemv_rel_l2_ok": true, "scale_rel_diff_ok": true}
- B-only public readback verification receipt pending.
- Claims: see `BLOG_CLAIMS.md`; numerical losslessness is **not** claimed unless thresholds pass.
- Recompute from public files only: `python3 analysis/recompute_public_B.py --root <D> --mode PARTIAL|FINAL`.
- Acceptance: `python3 scripts/validate_public_B.py --root <D> --mode PARTIAL|FINAL`.
