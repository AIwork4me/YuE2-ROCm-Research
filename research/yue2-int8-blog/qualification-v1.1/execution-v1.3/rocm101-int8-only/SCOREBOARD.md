# YuE2 INT8 B-only Scoreboard (execution-v1.3/rocm101-int8-only)

Updated: `2026-12-25T04:58:08Z`. **Only arm B**; A/R are historical and excluded. Missing values are `PENDING`, never zero.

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

- Generation: public unique B 124/384; local valid B 124/384; new A jobs 0.
- ASR repeats: 464/1536; backends `{'transformers-rocm-fallback': 464}`; native vLLM qualified: **False**.
- Candidate metric values: 580/1920 — PER 116/384, SongBench 116/384, MuQ-MuLan 116/384, AllMusicCaps 116/384, Q3O 116/384.
- Selected: 57/192 rows; five-metric complete 57/192; selected values 285/960.

## Scores (B only, provisional until denominators close)

| Slice | n | PER micro % ↓ | SongBench ↑ | MuQ-MuLan ↑ | AllMusicCaps ↑ | Q3O ↑ |
|---|---:|---:|---:|---:|---:|---:|
| Selected 192 (complete rows only) | 57 | 17.059792 | 6.691522 | 0.506701 | 0.437231 | 4.814285 |
| All 384 candidates | 116 | 34.147688 | 6.711389 | 0.506357 | 0.434901 | 4.798167 |
| Chinese prompts (candidates) | 54 | 19.371643 | 6.790765 | 0.521864 | 0.418493 | 4.786913 |
| English prompts (candidates) | 62 | 47.121483 | 6.642254 | 0.492852 | 0.449191 | 4.807968 |
| Chinese prompts (selected) | 27 | 16.466012 | 6.752639 | 0.523646 | 0.409373 | 4.798010 |
| English prompts (selected) | 30 | 17.594562 | 6.636517 | 0.491450 | 0.462304 | 4.828933 |

## Per-metric coverage

| Metric | Candidates n/384 | Selected n/192 |
|---|---:|---:|
| PER | 116/384 | 57/192 |
| SongBench | 116/384 | 57/192 |
| MuQ-MuLan | 116/384 | 57/192 |
| AllMusicCaps | 116/384 | 57/192 |
| Q3O | 116/384 | 57/192 |

## Blockers / explicit claims status

- B generation 124/384 public, local 124; remaining slots PENDING.
- B ASR repeats 464/1536 ({'transformers-rocm-fallback': 464}); native vLLM qualified=False.
- B candidate metric values 580/1920: PER=116/384, SongBench=116/384, MuQ-MuLan=116/384, AllMusicCaps=116/384, Q3O=116/384
- B selected rows 57/192, five-metric complete 57/192, selected values 285/960.
- Numerical lossless thresholds not met; do not claim lossless INT8/fused quant. dequant_rel_l2_max=0.002319579478353262; tolerance_check={"code_agreement_ok": true, "code_max_diff_ok": true, "dequant_rel_l2_ok": false, "edge_scale_rel_diff_ok": true, "gemv_exact_ok": true, "gemv_rel_l2_ok": true, "scale_rel_diff_ok": true}
- B-only public readback verification receipt pending.
- Claims: see `BLOG_CLAIMS.md`; numerical losslessness is **not** claimed unless thresholds pass.
- Recompute from public files only: `python3 analysis/recompute_public_B.py --root <D> --mode PARTIAL|FINAL`.
- Acceptance: `python3 scripts/validate_public_B.py --root <D> --mode PARTIAL|FINAL`.
