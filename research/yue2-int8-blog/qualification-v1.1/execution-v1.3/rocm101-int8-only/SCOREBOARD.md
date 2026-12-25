# YuE2 INT8 B-only Scoreboard (execution-v1.3/rocm101-int8-only)

Updated: `2026-12-25T07:13:33Z`. **Only arm B**; A/R are historical and excluded. Missing values are `PENDING`, never zero.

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

- Generation: public unique B 140/384; local valid B 140/384; new A jobs 0.
- ASR repeats: 560/1536; backends `{'transformers-rocm-fallback': 560}`; native vLLM qualified: **False**.
- Candidate metric values: 700/1920 — PER 140/384, SongBench 140/384, MuQ-MuLan 140/384, AllMusicCaps 140/384, Q3O 140/384.
- Selected: 69/192 rows; five-metric complete 69/192; selected values 345/960.

## Scores (B only, provisional until denominators close)

| Slice | n | PER micro % ↓ | SongBench ↑ | MuQ-MuLan ↑ | AllMusicCaps ↑ | Q3O ↑ |
|---|---:|---:|---:|---:|---:|---:|
| Selected 192 (complete rows only) | 69 | 16.477820 | 6.690488 | 0.505817 | 0.425021 | 4.741911 |
| All 384 candidates | 140 | 31.691662 | 6.706217 | 0.506848 | 0.421119 | 4.727992 |
| Chinese prompts (candidates) | 69 | 19.825040 | 6.769436 | 0.523315 | 0.407515 | 4.691550 |
| English prompts (candidates) | 71 | 43.132655 | 6.644779 | 0.490845 | 0.434340 | 4.763407 |
| Chinese prompts (selected) | 34 | 16.465102 | 6.744770 | 0.524818 | 0.401021 | 4.721175 |
| English prompts (selected) | 35 | 16.489958 | 6.637756 | 0.487358 | 0.448335 | 4.762054 |

## Per-metric coverage

| Metric | Candidates n/384 | Selected n/192 |
|---|---:|---:|
| PER | 140/384 | 69/192 |
| SongBench | 140/384 | 69/192 |
| MuQ-MuLan | 140/384 | 69/192 |
| AllMusicCaps | 140/384 | 69/192 |
| Q3O | 140/384 | 69/192 |

## Blockers / explicit claims status

- B generation 140/384 public, local 140; remaining slots PENDING.
- B ASR repeats 560/1536 ({'transformers-rocm-fallback': 560}); native vLLM qualified=False.
- B candidate metric values 700/1920: PER=140/384, SongBench=140/384, MuQ-MuLan=140/384, AllMusicCaps=140/384, Q3O=140/384
- B selected rows 69/192, five-metric complete 69/192, selected values 345/960.
- Numerical lossless thresholds not met; do not claim lossless INT8/fused quant. dequant_rel_l2_max=0.002319579478353262; tolerance_check={"code_agreement_ok": true, "code_max_diff_ok": true, "dequant_rel_l2_ok": false, "edge_scale_rel_diff_ok": true, "gemv_exact_ok": true, "gemv_rel_l2_ok": true, "scale_rel_diff_ok": true}
- B-only public readback verification receipt pending.
- Claims: see `BLOG_CLAIMS.md`; numerical losslessness is **not** claimed unless thresholds pass.
- Recompute from public files only: `python3 analysis/recompute_public_B.py --root <D> --mode PARTIAL|FINAL`.
- Acceptance: `python3 scripts/validate_public_B.py --root <D> --mode PARTIAL|FINAL`.
