# YuE2 INT8 B-only Scoreboard (execution-v1.2/int8-only)

Updated: `2026-12-24T09:53:03Z`. **Only arm B**; A/R are historical and excluded. Missing values are `PENDING`, never zero.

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

- Generation: public unique B 17/384; local valid B 13/384; new A jobs 0.
- ASR repeats: 36/1536; backends `{'transformers-rocm-fallback': 36}`; native vLLM qualified: **False**.
- Candidate metric values: 41/1920 — PER 9/384, SongBench 9/384, MuQ-MuLan 9/384, AllMusicCaps 9/384, Q3O 5/384.
- Selected: 4/192 rows; five-metric complete 2/192; selected values 18/960.

## Scores (B only, provisional until denominators close)

| Slice | n | PER micro % ↓ | SongBench ↑ | MuQ-MuLan ↑ | AllMusicCaps ↑ | Q3O ↑ |
|---|---:|---:|---:|---:|---:|---:|
| Selected 192 (complete rows only) | 4 | 12.466607 | 6.801641 | 0.481165 | 0.327413 | 4.741379 |
| All 384 candidates | 9 | 29.277357 | 6.725454 | 0.502924 | 0.343848 | 4.800000 |
| Chinese prompts (candidates) | 7 | 18.235631 | 6.789816 | 0.508340 | 0.351598 | 5.000000 |
| English prompts (candidates) | 2 | 57.790927 | 6.500189 | 0.483968 | 0.316722 | 4.500000 |
| Chinese prompts (selected) | 3 | 11.125265 | 6.923043 | 0.479861 | 0.342155 | 5.000000 |
| English prompts (selected) | 1 | 15.581854 | 6.437434 | 0.485078 | 0.283185 | 4.482759 |

## Per-metric coverage

| Metric | Candidates n/384 | Selected n/192 |
|---|---:|---:|
| PER | 9/384 | 4/192 |
| SongBench | 9/384 | 4/192 |
| MuQ-MuLan | 9/384 | 4/192 |
| AllMusicCaps | 9/384 | 4/192 |
| Q3O | 5/384 | 2/192 |

## Blockers / explicit claims status

- B generation 17/384 public, local 13; remaining slots PENDING.
- B ASR repeats 36/1536 ({'transformers-rocm-fallback': 36}); native vLLM qualified=False.
- B candidate metric values 41/1920: PER=9/384, SongBench=9/384, MuQ-MuLan=9/384, AllMusicCaps=9/384, Q3O=5/384
- B selected rows 4/192, five-metric complete 2/192, selected values 18/960.
- Numerical lossless thresholds not met; do not claim lossless INT8/fused quant. dequant_rel_l2_max=0.0016755200922489166; tolerance_check={"code_agreement_ok": true, "code_max_diff_ok": true, "dequant_rel_l2_ok": false, "edge_scale_rel_diff_ok": true, "gemv_exact_ok": true, "gemv_rel_l2_ok": true, "scale_rel_diff_ok": true}; forced_replay_R_B_top1=0.9693877551020408; relative_l2_max=0.05745270693216675; target top1>=0.99,l2<=0.01; historical_full_1154={'relative_l2_max': 0.07348810762749004, 'thresholds_pass': False, 'top1_match_rate': 0.9488734835355286}
- B-only public readback verification receipt pending.
- Claims: see `BLOG_CLAIMS.md`; numerical losslessness is **not** claimed unless thresholds pass.
- Recompute from public files only: `python3 analysis/recompute_public_B.py --root <D> --mode PARTIAL|FINAL`.
- Acceptance: `python3 scripts/validate_public_B.py --root <D> --mode PARTIAL|FINAL`.
