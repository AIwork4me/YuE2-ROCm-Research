# YuE2 INT8 B-only Scoreboard (execution-v1.3/rocm101-int8-only)

Updated: `2026-12-25T21:20:08Z`. **Only arm B**; A/R are historical and excluded. Missing values are `PENDING`, never zero.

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

- Generation: public unique B 244/384; local valid B 244/384; new A jobs 0.
- ASR repeats: 976/1536; backends `{'transformers-rocm-fallback': 976}`; native vLLM qualified: **False**.
- Candidate metric values: 1220/1920 — PER 244/384, SongBench 244/384, MuQ-MuLan 244/384, AllMusicCaps 244/384, Q3O 244/384.
- Selected: 121/192 rows; five-metric complete 121/192; selected values 605/960.

## Scores (B only, provisional until denominators close)

| Slice | n | PER micro % ↓ | SongBench ↑ | MuQ-MuLan ↑ | AllMusicCaps ↑ | Q3O ↑ |
|---|---:|---:|---:|---:|---:|---:|
| Selected 192 (complete rows only) | 121 | 17.607300 | 6.711739 | 0.501411 | 0.419928 | 4.680592 |
| All 384 candidates | 244 | 31.918613 | 6.709656 | 0.499108 | 0.411799 | 4.685221 |
| Chinese prompts (candidates) | 117 | 20.061698 | 6.752682 | 0.515172 | 0.403420 | 4.645625 |
| English prompts (candidates) | 127 | 42.193892 | 6.670018 | 0.484308 | 0.419518 | 4.721699 |
| Chinese prompts (selected) | 58 | 16.102902 | 6.750629 | 0.520523 | 0.403503 | 4.668457 |
| English prompts (selected) | 63 | 18.900666 | 6.675935 | 0.483816 | 0.435050 | 4.691763 |

## Per-metric coverage

| Metric | Candidates n/384 | Selected n/192 |
|---|---:|---:|
| PER | 244/384 | 121/192 |
| SongBench | 244/384 | 121/192 |
| MuQ-MuLan | 244/384 | 121/192 |
| AllMusicCaps | 244/384 | 121/192 |
| Q3O | 244/384 | 121/192 |

## Blockers / explicit claims status

- B generation 244/384 public, local 244; remaining slots PENDING.
- B ASR repeats 976/1536 ({'transformers-rocm-fallback': 976}); native vLLM qualified=False.
- B candidate metric values 1220/1920: PER=244/384, SongBench=244/384, MuQ-MuLan=244/384, AllMusicCaps=244/384, Q3O=244/384
- B selected rows 121/192, five-metric complete 121/192, selected values 605/960.
- Numerical lossless thresholds not met; do not claim lossless INT8/fused quant. dequant_rel_l2_max=0.002319579478353262; tolerance_check={"code_agreement_ok": true, "code_max_diff_ok": true, "dequant_rel_l2_ok": false, "edge_scale_rel_diff_ok": true, "gemv_exact_ok": true, "gemv_rel_l2_ok": true, "scale_rel_diff_ok": true}
- B-only public readback verification receipt pending.
- Claims: see `BLOG_CLAIMS.md`; numerical losslessness is **not** claimed unless thresholds pass.
- Recompute from public files only: `python3 analysis/recompute_public_B.py --root <D> --mode PARTIAL|FINAL`.
- Acceptance: `python3 scripts/validate_public_B.py --root <D> --mode PARTIAL|FINAL`.
