# YuE2 INT8 B-only Scoreboard (execution-v1.3/rocm101-int8-only)

Updated: `2026-12-25T19:37:06Z`. **Only arm B**; A/R are historical and excluded. Missing values are `PENDING`, never zero.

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

- Generation: public unique B 228/384; local valid B 228/384; new A jobs 0.
- ASR repeats: 912/1536; backends `{'transformers-rocm-fallback': 912}`; native vLLM qualified: **False**.
- Candidate metric values: 1140/1920 — PER 228/384, SongBench 228/384, MuQ-MuLan 228/384, AllMusicCaps 228/384, Q3O 228/384.
- Selected: 113/192 rows; five-metric complete 113/192; selected values 565/960.

## Scores (B only, provisional until denominators close)

| Slice | n | PER micro % ↓ | SongBench ↑ | MuQ-MuLan ↑ | AllMusicCaps ↑ | Q3O ↑ |
|---|---:|---:|---:|---:|---:|---:|
| Selected 192 (complete rows only) | 113 | 17.420082 | 6.701710 | 0.504749 | 0.422715 | 4.684273 |
| All 384 candidates | 228 | 32.409119 | 6.702166 | 0.503547 | 0.418119 | 4.688889 |
| Chinese prompts (candidates) | 109 | 19.095213 | 6.743141 | 0.520155 | 0.409854 | 4.661466 |
| English prompts (candidates) | 119 | 43.637702 | 6.664634 | 0.488335 | 0.425690 | 4.714008 |
| Chinese prompts (selected) | 54 | 15.120033 | 6.732564 | 0.523871 | 0.407249 | 4.683490 |
| English prompts (selected) | 59 | 19.342015 | 6.673471 | 0.487248 | 0.436871 | 4.684990 |

## Per-metric coverage

| Metric | Candidates n/384 | Selected n/192 |
|---|---:|---:|
| PER | 228/384 | 113/192 |
| SongBench | 228/384 | 113/192 |
| MuQ-MuLan | 228/384 | 113/192 |
| AllMusicCaps | 228/384 | 113/192 |
| Q3O | 228/384 | 113/192 |

## Blockers / explicit claims status

- B generation 228/384 public, local 228; remaining slots PENDING.
- B ASR repeats 912/1536 ({'transformers-rocm-fallback': 912}); native vLLM qualified=False.
- B candidate metric values 1140/1920: PER=228/384, SongBench=228/384, MuQ-MuLan=228/384, AllMusicCaps=228/384, Q3O=228/384
- B selected rows 113/192, five-metric complete 113/192, selected values 565/960.
- Numerical lossless thresholds not met; do not claim lossless INT8/fused quant. dequant_rel_l2_max=0.002319579478353262; tolerance_check={"code_agreement_ok": true, "code_max_diff_ok": true, "dequant_rel_l2_ok": false, "edge_scale_rel_diff_ok": true, "gemv_exact_ok": true, "gemv_rel_l2_ok": true, "scale_rel_diff_ok": true}
- B-only public readback verification receipt pending.
- Claims: see `BLOG_CLAIMS.md`; numerical losslessness is **not** claimed unless thresholds pass.
- Recompute from public files only: `python3 analysis/recompute_public_B.py --root <D> --mode PARTIAL|FINAL`.
- Acceptance: `python3 scripts/validate_public_B.py --root <D> --mode PARTIAL|FINAL`.
