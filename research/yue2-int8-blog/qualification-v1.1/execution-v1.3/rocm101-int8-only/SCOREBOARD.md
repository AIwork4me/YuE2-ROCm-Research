# YuE2 INT8 B-only Scoreboard (execution-v1.3/rocm101-int8-only)

Updated: `2026-12-24T22:30:08Z`. **Only arm B**; A/R are historical and excluded. Missing values are `PENDING`, never zero.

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

- Generation: public unique B 68/384; local valid B 68/384; new A jobs 0.
- ASR repeats: 272/1536; backends `{'transformers-rocm-fallback': 272}`; native vLLM qualified: **False**.
- Candidate metric values: 340/1920 — PER 68/384, SongBench 68/384, MuQ-MuLan 68/384, AllMusicCaps 68/384, Q3O 68/384.
- Selected: 33/192 rows; five-metric complete 33/192; selected values 165/960.

## Scores (B only, provisional until denominators close)

| Slice | n | PER micro % ↓ | SongBench ↑ | MuQ-MuLan ↑ | AllMusicCaps ↑ | Q3O ↑ |
|---|---:|---:|---:|---:|---:|---:|
| Selected 192 (complete rows only) | 33 | 15.244766 | 6.672253 | 0.505549 | 0.433642 | 4.777259 |
| All 384 candidates | 68 | 19.226921 | 6.717520 | 0.500992 | 0.432501 | 4.791906 |
| Chinese prompts (candidates) | 34 | 20.418088 | 6.845746 | 0.504909 | 0.418299 | 4.777989 |
| English prompts (candidates) | 34 | 18.029977 | 6.589295 | 0.497075 | 0.446703 | 4.805822 |
| Chinese prompts (selected) | 17 | 17.971982 | 6.789446 | 0.512204 | 0.417219 | 4.757624 |
| English prompts (selected) | 16 | 12.368925 | 6.547737 | 0.498479 | 0.451091 | 4.798122 |

## Per-metric coverage

| Metric | Candidates n/384 | Selected n/192 |
|---|---:|---:|
| PER | 68/384 | 33/192 |
| SongBench | 68/384 | 33/192 |
| MuQ-MuLan | 68/384 | 33/192 |
| AllMusicCaps | 68/384 | 33/192 |
| Q3O | 68/384 | 33/192 |

## Blockers / explicit claims status

- B generation 68/384 public, local 68; remaining slots PENDING.
- B ASR repeats 272/1536 ({'transformers-rocm-fallback': 272}); native vLLM qualified=False.
- B candidate metric values 340/1920: PER=68/384, SongBench=68/384, MuQ-MuLan=68/384, AllMusicCaps=68/384, Q3O=68/384
- B selected rows 33/192, five-metric complete 33/192, selected values 165/960.
- Numerical lossless thresholds not met; do not claim lossless INT8/fused quant. dequant_rel_l2_max=0.002319579478353262; tolerance_check={"code_agreement_ok": true, "code_max_diff_ok": true, "dequant_rel_l2_ok": false, "edge_scale_rel_diff_ok": true, "gemv_exact_ok": true, "gemv_rel_l2_ok": true, "scale_rel_diff_ok": true}
- B-only public readback verification receipt pending.
- Claims: see `BLOG_CLAIMS.md`; numerical losslessness is **not** claimed unless thresholds pass.
- Recompute from public files only: `python3 analysis/recompute_public_B.py --root <D> --mode PARTIAL|FINAL`.
- Acceptance: `python3 scripts/validate_public_B.py --root <D> --mode PARTIAL|FINAL`.
