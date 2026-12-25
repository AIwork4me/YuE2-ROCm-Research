# YuE2 INT8 B-only Scoreboard (execution-v1.3/rocm101-int8-only)

Updated: `2026-12-25T12:23:17Z`. **Only arm B**; A/R are historical and excluded. Missing values are `PENDING`, never zero.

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

- Generation: public unique B 180/384; local valid B 180/384; new A jobs 0.
- ASR repeats: 720/1536; backends `{'transformers-rocm-fallback': 720}`; native vLLM qualified: **False**.
- Candidate metric values: 900/1920 — PER 180/384, SongBench 180/384, MuQ-MuLan 180/384, AllMusicCaps 180/384, Q3O 180/384.
- Selected: 89/192 rows; five-metric complete 89/192; selected values 445/960.

## Scores (B only, provisional until denominators close)

| Slice | n | PER micro % ↓ | SongBench ↑ | MuQ-MuLan ↑ | AllMusicCaps ↑ | Q3O ↑ |
|---|---:|---:|---:|---:|---:|---:|
| Selected 192 (complete rows only) | 89 | 18.001412 | 6.700161 | 0.504628 | 0.420460 | 4.759185 |
| All 384 candidates | 180 | 35.726215 | 6.700861 | 0.506693 | 0.420587 | 4.755906 |
| Chinese prompts (candidates) | 87 | 19.521105 | 6.739949 | 0.517600 | 0.403316 | 4.749347 |
| English prompts (candidates) | 93 | 50.021043 | 6.664296 | 0.496489 | 0.436743 | 4.762041 |
| Chinese prompts (selected) | 43 | 16.023586 | 6.733215 | 0.517723 | 0.396174 | 4.771782 |
| English prompts (selected) | 46 | 19.734959 | 6.669263 | 0.492388 | 0.443163 | 4.747411 |

## Per-metric coverage

| Metric | Candidates n/384 | Selected n/192 |
|---|---:|---:|
| PER | 180/384 | 89/192 |
| SongBench | 180/384 | 89/192 |
| MuQ-MuLan | 180/384 | 89/192 |
| AllMusicCaps | 180/384 | 89/192 |
| Q3O | 180/384 | 89/192 |

## Blockers / explicit claims status

- B generation 180/384 public, local 180; remaining slots PENDING.
- B ASR repeats 720/1536 ({'transformers-rocm-fallback': 720}); native vLLM qualified=False.
- B candidate metric values 900/1920: PER=180/384, SongBench=180/384, MuQ-MuLan=180/384, AllMusicCaps=180/384, Q3O=180/384
- B selected rows 89/192, five-metric complete 89/192, selected values 445/960.
- Numerical lossless thresholds not met; do not claim lossless INT8/fused quant. dequant_rel_l2_max=0.002319579478353262; tolerance_check={"code_agreement_ok": true, "code_max_diff_ok": true, "dequant_rel_l2_ok": false, "edge_scale_rel_diff_ok": true, "gemv_exact_ok": true, "gemv_rel_l2_ok": true, "scale_rel_diff_ok": true}
- B-only public readback verification receipt pending.
- Claims: see `BLOG_CLAIMS.md`; numerical losslessness is **not** claimed unless thresholds pass.
- Recompute from public files only: `python3 analysis/recompute_public_B.py --root <D> --mode PARTIAL|FINAL`.
- Acceptance: `python3 scripts/validate_public_B.py --root <D> --mode PARTIAL|FINAL`.
