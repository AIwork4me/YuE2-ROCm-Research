# YuE2 INT8 B-only Scoreboard (execution-v1.3/rocm101-int8-only)

Updated: `2026-12-26T08:08:19Z`. **Only arm B**; A/R are historical and excluded. Missing values are `PENDING`, never zero.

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
- ASR repeats: 1296/1536; backends `{'transformers-rocm-fallback': 1296}`; native vLLM qualified: **False**.
- Candidate metric values: 1620/1920 — PER 324/384, SongBench 324/384, MuQ-MuLan 324/384, AllMusicCaps 324/384, Q3O 324/384.
- Selected: 161/192 rows; five-metric complete 161/192; selected values 805/960.

## Scores (B only, provisional until denominators close)

| Slice | n | PER micro % ↓ | SongBench ↑ | MuQ-MuLan ↑ | AllMusicCaps ↑ | Q3O ↑ |
|---|---:|---:|---:|---:|---:|---:|
| Selected 192 (complete rows only) | 161 | 17.280331 | 6.715144 | 0.504645 | 0.416990 | 4.697042 |
| All 384 candidates | 324 | 36.177103 | 6.712509 | 0.499548 | 0.412606 | 4.705555 |
| Chinese prompts (candidates) | 157 | 20.640056 | 6.765046 | 0.512947 | 0.403811 | 4.695148 |
| English prompts (candidates) | 167 | 49.203015 | 6.663118 | 0.486951 | 0.420875 | 4.715338 |
| Chinese prompts (selected) | 78 | 16.719416 | 6.774622 | 0.518063 | 0.402716 | 4.701191 |
| English prompts (selected) | 83 | 17.750562 | 6.659250 | 0.492034 | 0.430404 | 4.693142 |

## Per-metric coverage

| Metric | Candidates n/384 | Selected n/192 |
|---|---:|---:|
| PER | 324/384 | 161/192 |
| SongBench | 324/384 | 161/192 |
| MuQ-MuLan | 324/384 | 161/192 |
| AllMusicCaps | 324/384 | 161/192 |
| Q3O | 324/384 | 161/192 |

## Blockers / explicit claims status

- B generation 332/384 public, local 332; remaining slots PENDING.
- B ASR repeats 1296/1536 ({'transformers-rocm-fallback': 1296}); native vLLM qualified=False.
- B candidate metric values 1620/1920: PER=324/384, SongBench=324/384, MuQ-MuLan=324/384, AllMusicCaps=324/384, Q3O=324/384
- B selected rows 161/192, five-metric complete 161/192, selected values 805/960.
- Numerical lossless thresholds not met; do not claim lossless INT8/fused quant. dequant_rel_l2_max=0.002319579478353262; tolerance_check={"code_agreement_ok": true, "code_max_diff_ok": true, "dequant_rel_l2_ok": false, "edge_scale_rel_diff_ok": true, "gemv_exact_ok": true, "gemv_rel_l2_ok": true, "scale_rel_diff_ok": true}
- B-only public readback verification receipt pending.
- Claims: see `BLOG_CLAIMS.md`; numerical losslessness is **not** claimed unless thresholds pass.
- Recompute from public files only: `python3 analysis/recompute_public_B.py --root <D> --mode PARTIAL|FINAL`.
- Acceptance: `python3 scripts/validate_public_B.py --root <D> --mode PARTIAL|FINAL`.
