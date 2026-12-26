# YuE2 INT8 B-only Scoreboard (execution-v1.3/rocm101-int8-only)

Updated: `2026-12-26T04:59:43Z`. **Only arm B**; A/R are historical and excluded. Missing values are `PENDING`, never zero.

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

- Generation: public unique B 308/384; local valid B 308/384; new A jobs 0.
- ASR repeats: 1200/1536; backends `{'transformers-rocm-fallback': 1200}`; native vLLM qualified: **False**.
- Candidate metric values: 1500/1920 — PER 300/384, SongBench 300/384, MuQ-MuLan 300/384, AllMusicCaps 300/384, Q3O 300/384.
- Selected: 149/192 rows; five-metric complete 149/192; selected values 745/960.

## Scores (B only, provisional until denominators close)

| Slice | n | PER micro % ↓ | SongBench ↑ | MuQ-MuLan ↑ | AllMusicCaps ↑ | Q3O ↑ |
|---|---:|---:|---:|---:|---:|---:|
| Selected 192 (complete rows only) | 149 | 17.156959 | 6.705424 | 0.500636 | 0.416910 | 4.691769 |
| All 384 candidates | 300 | 37.096283 | 6.711187 | 0.496082 | 0.412441 | 4.696821 |
| Chinese prompts (candidates) | 139 | 20.254393 | 6.778827 | 0.512674 | 0.402699 | 4.673942 |
| English prompts (candidates) | 161 | 50.280777 | 6.652790 | 0.481757 | 0.420852 | 4.716573 |
| Chinese prompts (selected) | 69 | 16.549198 | 6.775048 | 0.517418 | 0.400810 | 4.688671 |
| English prompts (selected) | 80 | 17.631927 | 6.645373 | 0.486161 | 0.430796 | 4.694441 |

## Per-metric coverage

| Metric | Candidates n/384 | Selected n/192 |
|---|---:|---:|
| PER | 300/384 | 149/192 |
| SongBench | 300/384 | 149/192 |
| MuQ-MuLan | 300/384 | 149/192 |
| AllMusicCaps | 300/384 | 149/192 |
| Q3O | 300/384 | 149/192 |

## Blockers / explicit claims status

- B generation 308/384 public, local 308; remaining slots PENDING.
- B ASR repeats 1200/1536 ({'transformers-rocm-fallback': 1200}); native vLLM qualified=False.
- B candidate metric values 1500/1920: PER=300/384, SongBench=300/384, MuQ-MuLan=300/384, AllMusicCaps=300/384, Q3O=300/384
- B selected rows 149/192, five-metric complete 149/192, selected values 745/960.
- Numerical lossless thresholds not met; do not claim lossless INT8/fused quant. dequant_rel_l2_max=0.002319579478353262; tolerance_check={"code_agreement_ok": true, "code_max_diff_ok": true, "dequant_rel_l2_ok": false, "edge_scale_rel_diff_ok": true, "gemv_exact_ok": true, "gemv_rel_l2_ok": true, "scale_rel_diff_ok": true}
- B-only public readback verification receipt pending.
- Claims: see `BLOG_CLAIMS.md`; numerical losslessness is **not** claimed unless thresholds pass.
- Recompute from public files only: `python3 analysis/recompute_public_B.py --root <D> --mode PARTIAL|FINAL`.
- Acceptance: `python3 scripts/validate_public_B.py --root <D> --mode PARTIAL|FINAL`.
