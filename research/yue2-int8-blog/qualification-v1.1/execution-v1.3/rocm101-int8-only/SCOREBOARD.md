# YuE2 INT8 B-only Scoreboard (execution-v1.3/rocm101-int8-only)

Updated: `2026-12-26T08:29:33Z`. **Only arm B**; A/R are historical and excluded. Missing values are `PENDING`, never zero.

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

- Generation: public unique B 332/384; local valid B 332/384; new A jobs 0.
- ASR repeats: 1328/1536; backends `{'transformers-rocm-fallback': 1328}`; native vLLM qualified: **False**.
- Candidate metric values: 1660/1920 — PER 332/384, SongBench 332/384, MuQ-MuLan 332/384, AllMusicCaps 332/384, Q3O 332/384.
- Selected: 165/192 rows; five-metric complete 165/192; selected values 825/960.

## Scores (B only, provisional until denominators close)

| Slice | n | PER micro % ↓ | SongBench ↑ | MuQ-MuLan ↑ | AllMusicCaps ↑ | Q3O ↑ |
|---|---:|---:|---:|---:|---:|---:|
| Selected 192 (complete rows only) | 165 | 17.085427 | 6.718788 | 0.504805 | 0.415814 | 4.700598 |
| All 384 candidates | 332 | 35.599096 | 6.713648 | 0.500037 | 0.411915 | 4.706975 |
| Chinese prompts (candidates) | 165 | 20.136435 | 6.764790 | 0.513282 | 0.402846 | 4.698511 |
| English prompts (candidates) | 167 | 49.203015 | 6.663118 | 0.486951 | 0.420875 | 4.715338 |
| Chinese prompts (selected) | 82 | 16.325977 | 6.779051 | 0.517731 | 0.401047 | 4.708145 |
| English prompts (selected) | 83 | 17.750562 | 6.659250 | 0.492034 | 0.430404 | 4.693142 |

## Per-metric coverage

| Metric | Candidates n/384 | Selected n/192 |
|---|---:|---:|
| PER | 332/384 | 165/192 |
| SongBench | 332/384 | 165/192 |
| MuQ-MuLan | 332/384 | 165/192 |
| AllMusicCaps | 332/384 | 165/192 |
| Q3O | 332/384 | 165/192 |

## Blockers / explicit claims status

- B generation 332/384 public, local 332; remaining slots PENDING.
- B ASR repeats 1328/1536 ({'transformers-rocm-fallback': 1328}); native vLLM qualified=False.
- B candidate metric values 1660/1920: PER=332/384, SongBench=332/384, MuQ-MuLan=332/384, AllMusicCaps=332/384, Q3O=332/384
- B selected rows 165/192, five-metric complete 165/192, selected values 825/960.
- Numerical lossless thresholds not met; do not claim lossless INT8/fused quant. dequant_rel_l2_max=0.002319579478353262; tolerance_check={"code_agreement_ok": true, "code_max_diff_ok": true, "dequant_rel_l2_ok": false, "edge_scale_rel_diff_ok": true, "gemv_exact_ok": true, "gemv_rel_l2_ok": true, "scale_rel_diff_ok": true}
- B-only public readback verification receipt pending.
- Claims: see `BLOG_CLAIMS.md`; numerical losslessness is **not** claimed unless thresholds pass.
- Recompute from public files only: `python3 analysis/recompute_public_B.py --root <D> --mode PARTIAL|FINAL`.
- Acceptance: `python3 scripts/validate_public_B.py --root <D> --mode PARTIAL|FINAL`.
