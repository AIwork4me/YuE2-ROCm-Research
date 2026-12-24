# YuE2 INT8 B-only Scoreboard (execution-v1.3/rocm101-int8-only)

Updated: `2026-12-24T18:17:19Z`. **Only arm B**; A/R are historical and excluded. Missing values are `PENDING`, never zero.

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

- Generation: public unique B 36/384; local valid B 36/384; new A jobs 0.
- ASR repeats: 112/1536; backends `{'transformers-rocm-fallback': 112}`; native vLLM qualified: **False**.
- Candidate metric values: 140/1920 — PER 28/384, SongBench 28/384, MuQ-MuLan 28/384, AllMusicCaps 28/384, Q3O 28/384.
- Selected: 13/192 rows; five-metric complete 13/192; selected values 65/960.

## Scores (B only, provisional until denominators close)

| Slice | n | PER micro % ↓ | SongBench ↑ | MuQ-MuLan ↑ | AllMusicCaps ↑ | Q3O ↑ |
|---|---:|---:|---:|---:|---:|---:|
| Selected 192 (complete rows only) | 13 | 17.517053 | 6.716396 | 0.494852 | 0.415677 | 4.818120 |
| All 384 candidates | 28 | 21.407903 | 6.734924 | 0.489843 | 0.384202 | 4.812200 |
| Chinese prompts (candidates) | 17 | 22.626908 | 6.873907 | 0.479720 | 0.400409 | 4.782058 |
| English prompts (candidates) | 11 | 19.514884 | 6.520132 | 0.505487 | 0.359156 | 4.858785 |
| Chinese prompts (selected) | 8 | 19.668001 | 6.873586 | 0.471702 | 0.412870 | 4.746111 |
| English prompts (selected) | 5 | 14.100753 | 6.464893 | 0.531892 | 0.420168 | 4.933333 |

## Per-metric coverage

| Metric | Candidates n/384 | Selected n/192 |
|---|---:|---:|
| PER | 28/384 | 13/192 |
| SongBench | 28/384 | 13/192 |
| MuQ-MuLan | 28/384 | 13/192 |
| AllMusicCaps | 28/384 | 13/192 |
| Q3O | 28/384 | 13/192 |

## Blockers / explicit claims status

- B generation 36/384 public, local 36; remaining slots PENDING.
- B ASR repeats 112/1536 ({'transformers-rocm-fallback': 112}); native vLLM qualified=False.
- B candidate metric values 140/1920: PER=28/384, SongBench=28/384, MuQ-MuLan=28/384, AllMusicCaps=28/384, Q3O=28/384
- B selected rows 13/192, five-metric complete 13/192, selected values 65/960.
- Numerical lossless thresholds not met; do not claim lossless INT8/fused quant. dequant_rel_l2_max=0.002319579478353262; tolerance_check={"code_agreement_ok": true, "code_max_diff_ok": true, "dequant_rel_l2_ok": false, "edge_scale_rel_diff_ok": true, "gemv_exact_ok": true, "gemv_rel_l2_ok": true, "scale_rel_diff_ok": true}
- B-only public readback verification receipt pending.
- Claims: see `BLOG_CLAIMS.md`; numerical losslessness is **not** claimed unless thresholds pass.
- Recompute from public files only: `python3 analysis/recompute_public_B.py --root <D> --mode PARTIAL|FINAL`.
- Acceptance: `python3 scripts/validate_public_B.py --root <D> --mode PARTIAL|FINAL`.
