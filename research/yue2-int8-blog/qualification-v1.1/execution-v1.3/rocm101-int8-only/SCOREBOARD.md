# YuE2 INT8 B-only Scoreboard (execution-v1.3/rocm101-int8-only)

Updated: `2026-12-26T12:37:24Z`. **Only arm B**; A/R are historical and excluded. Missing values are `PENDING`, never zero.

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

- Generation: public unique B 364/384; local valid B 364/384; new A jobs 0.
- ASR repeats: 1456/1536; backends `{'transformers-rocm-fallback': 1456}`; native vLLM qualified: **False**.
- Candidate metric values: 1820/1920 — PER 364/384, SongBench 364/384, MuQ-MuLan 364/384, AllMusicCaps 364/384, Q3O 364/384.
- Selected: 181/192 rows; five-metric complete 181/192; selected values 905/960.

## Scores (B only, provisional until denominators close)

| Slice | n | PER micro % ↓ | SongBench ↑ | MuQ-MuLan ↑ | AllMusicCaps ↑ | Q3O ↑ |
|---|---:|---:|---:|---:|---:|---:|
| Selected 192 (complete rows only) | 181 | 16.856115 | 6.710890 | 0.508077 | 0.412621 | 4.691357 |
| All 384 candidates | 364 | 34.568867 | 6.710385 | 0.501958 | 0.408533 | 4.700768 |
| Chinese prompts (candidates) | 178 | 20.458544 | 6.776879 | 0.514214 | 0.395815 | 4.706581 |
| English prompts (candidates) | 186 | 46.976031 | 6.646750 | 0.490229 | 0.420704 | 4.695204 |
| Chinese prompts (selected) | 89 | 16.573863 | 6.787194 | 0.519192 | 0.394758 | 4.708317 |
| English prompts (selected) | 92 | 17.106844 | 6.637074 | 0.497324 | 0.429902 | 4.674951 |

## Per-metric coverage

| Metric | Candidates n/384 | Selected n/192 |
|---|---:|---:|
| PER | 364/384 | 181/192 |
| SongBench | 364/384 | 181/192 |
| MuQ-MuLan | 364/384 | 181/192 |
| AllMusicCaps | 364/384 | 181/192 |
| Q3O | 364/384 | 181/192 |

## Blockers / explicit claims status

- B generation 364/384 public, local 364; remaining slots PENDING.
- B ASR repeats 1456/1536 ({'transformers-rocm-fallback': 1456}); native vLLM qualified=False.
- B candidate metric values 1820/1920: PER=364/384, SongBench=364/384, MuQ-MuLan=364/384, AllMusicCaps=364/384, Q3O=364/384
- B selected rows 181/192, five-metric complete 181/192, selected values 905/960.
- Numerical lossless thresholds not met; do not claim lossless INT8/fused quant. dequant_rel_l2_max=0.002319579478353262; tolerance_check={"code_agreement_ok": true, "code_max_diff_ok": true, "dequant_rel_l2_ok": false, "edge_scale_rel_diff_ok": true, "gemv_exact_ok": true, "gemv_rel_l2_ok": true, "scale_rel_diff_ok": true}
- B-only public readback verification receipt pending.
- Claims: see `BLOG_CLAIMS.md`; numerical losslessness is **not** claimed unless thresholds pass.
- Recompute from public files only: `python3 analysis/recompute_public_B.py --root <D> --mode PARTIAL|FINAL`.
- Acceptance: `python3 scripts/validate_public_B.py --root <D> --mode PARTIAL|FINAL`.
