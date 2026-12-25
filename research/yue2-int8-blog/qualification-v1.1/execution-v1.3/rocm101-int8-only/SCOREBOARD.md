# YuE2 INT8 B-only Scoreboard (execution-v1.3/rocm101-int8-only)

Updated: `2026-12-25T21:01:42Z`. **Only arm B**; A/R are historical and excluded. Missing values are `PENDING`, never zero.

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
- ASR repeats: 944/1536; backends `{'transformers-rocm-fallback': 944}`; native vLLM qualified: **False**.
- Candidate metric values: 1180/1920 — PER 236/384, SongBench 236/384, MuQ-MuLan 236/384, AllMusicCaps 236/384, Q3O 236/384.
- Selected: 117/192 rows; five-metric complete 117/192; selected values 585/960.

## Scores (B only, provisional until denominators close)

| Slice | n | PER micro % ↓ | SongBench ↑ | MuQ-MuLan ↑ | AllMusicCaps ↑ | Q3O ↑ |
|---|---:|---:|---:|---:|---:|---:|
| Selected 192 (complete rows only) | 117 | 17.914373 | 6.712675 | 0.504461 | 0.420797 | 4.677973 |
| All 384 candidates | 236 | 32.434564 | 6.709566 | 0.502037 | 0.414387 | 4.680428 |
| Chinese prompts (candidates) | 114 | 20.012427 | 6.749695 | 0.518477 | 0.407256 | 4.638720 |
| English prompts (candidates) | 122 | 43.254386 | 6.672069 | 0.486675 | 0.421050 | 4.719401 |
| Chinese prompts (selected) | 57 | 16.238138 | 6.748975 | 0.522770 | 0.407404 | 4.665061 |
| English prompts (selected) | 60 | 19.397198 | 6.678189 | 0.487068 | 0.433519 | 4.690240 |

## Per-metric coverage

| Metric | Candidates n/384 | Selected n/192 |
|---|---:|---:|
| PER | 236/384 | 117/192 |
| SongBench | 236/384 | 117/192 |
| MuQ-MuLan | 236/384 | 117/192 |
| AllMusicCaps | 236/384 | 117/192 |
| Q3O | 236/384 | 117/192 |

## Blockers / explicit claims status

- B generation 244/384 public, local 244; remaining slots PENDING.
- B ASR repeats 944/1536 ({'transformers-rocm-fallback': 944}); native vLLM qualified=False.
- B candidate metric values 1180/1920: PER=236/384, SongBench=236/384, MuQ-MuLan=236/384, AllMusicCaps=236/384, Q3O=236/384
- B selected rows 117/192, five-metric complete 117/192, selected values 585/960.
- Numerical lossless thresholds not met; do not claim lossless INT8/fused quant. dequant_rel_l2_max=0.002319579478353262; tolerance_check={"code_agreement_ok": true, "code_max_diff_ok": true, "dequant_rel_l2_ok": false, "edge_scale_rel_diff_ok": true, "gemv_exact_ok": true, "gemv_rel_l2_ok": true, "scale_rel_diff_ok": true}
- B-only public readback verification receipt pending.
- Claims: see `BLOG_CLAIMS.md`; numerical losslessness is **not** claimed unless thresholds pass.
- Recompute from public files only: `python3 analysis/recompute_public_B.py --root <D> --mode PARTIAL|FINAL`.
- Acceptance: `python3 scripts/validate_public_B.py --root <D> --mode PARTIAL|FINAL`.
