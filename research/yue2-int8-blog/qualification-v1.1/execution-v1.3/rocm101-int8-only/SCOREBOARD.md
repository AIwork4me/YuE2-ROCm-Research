# YuE2 INT8 B-only Scoreboard (execution-v1.3/rocm101-int8-only)

Updated: `2026-12-25T18:25:21Z`. **Only arm B**; A/R are historical and excluded. Missing values are `PENDING`, never zero.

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
- ASR repeats: 848/1536; backends `{'transformers-rocm-fallback': 848}`; native vLLM qualified: **False**.
- Candidate metric values: 1060/1920 — PER 212/384, SongBench 212/384, MuQ-MuLan 212/384, AllMusicCaps 212/384, Q3O 212/384.
- Selected: 105/192 rows; five-metric complete 105/192; selected values 525/960.

## Scores (B only, provisional until denominators close)

| Slice | n | PER micro % ↓ | SongBench ↑ | MuQ-MuLan ↑ | AllMusicCaps ↑ | Q3O ↑ |
|---|---:|---:|---:|---:|---:|---:|
| Selected 192 (complete rows only) | 105 | 17.940487 | 6.691951 | 0.505962 | 0.422673 | 4.722597 |
| All 384 candidates | 212 | 33.575644 | 6.697408 | 0.506132 | 0.420110 | 4.707464 |
| Chinese prompts (candidates) | 104 | 19.167797 | 6.739310 | 0.517970 | 0.409816 | 4.662818 |
| English prompts (candidates) | 108 | 46.232669 | 6.657058 | 0.494733 | 0.430023 | 4.750457 |
| Chinese prompts (selected) | 52 | 15.408568 | 6.733393 | 0.521539 | 0.408631 | 4.700163 |
| English prompts (selected) | 53 | 20.201363 | 6.651290 | 0.490679 | 0.436449 | 4.744608 |

## Per-metric coverage

| Metric | Candidates n/384 | Selected n/192 |
|---|---:|---:|
| PER | 212/384 | 105/192 |
| SongBench | 212/384 | 105/192 |
| MuQ-MuLan | 212/384 | 105/192 |
| AllMusicCaps | 212/384 | 105/192 |
| Q3O | 212/384 | 105/192 |

## Blockers / explicit claims status

- B generation 220/384 public, local 220; remaining slots PENDING.
- B ASR repeats 848/1536 ({'transformers-rocm-fallback': 848}); native vLLM qualified=False.
- B candidate metric values 1060/1920: PER=212/384, SongBench=212/384, MuQ-MuLan=212/384, AllMusicCaps=212/384, Q3O=212/384
- B selected rows 105/192, five-metric complete 105/192, selected values 525/960.
- Numerical lossless thresholds not met; do not claim lossless INT8/fused quant. dequant_rel_l2_max=0.002319579478353262; tolerance_check={"code_agreement_ok": true, "code_max_diff_ok": true, "dequant_rel_l2_ok": false, "edge_scale_rel_diff_ok": true, "gemv_exact_ok": true, "gemv_rel_l2_ok": true, "scale_rel_diff_ok": true}
- B-only public readback verification receipt pending.
- Claims: see `BLOG_CLAIMS.md`; numerical losslessness is **not** claimed unless thresholds pass.
- Recompute from public files only: `python3 analysis/recompute_public_B.py --root <D> --mode PARTIAL|FINAL`.
- Acceptance: `python3 scripts/validate_public_B.py --root <D> --mode PARTIAL|FINAL`.
