# YuE2 INT8 B-only Scoreboard (execution-v1.3/rocm101-int8-only)

Updated: `2026-12-25T00:18:55Z`. **Only arm B**; A/R are historical and excluded. Missing values are `PENDING`, never zero.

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

- Generation: public unique B 84/384; local valid B 84/384; new A jobs 0.
- ASR repeats: 336/1536; backends `{'transformers-rocm-fallback': 336}`; native vLLM qualified: **False**.
- Candidate metric values: 420/1920 — PER 84/384, SongBench 84/384, MuQ-MuLan 84/384, AllMusicCaps 84/384, Q3O 84/384.
- Selected: 41/192 rows; five-metric complete 41/192; selected values 205/960.

## Scores (B only, provisional until denominators close)

| Slice | n | PER micro % ↓ | SongBench ↑ | MuQ-MuLan ↑ | AllMusicCaps ↑ | Q3O ↑ |
|---|---:|---:|---:|---:|---:|---:|
| Selected 192 (complete rows only) | 41 | 16.714428 | 6.712824 | 0.506960 | 0.430271 | 4.816656 |
| All 384 candidates | 84 | 19.890900 | 6.731220 | 0.501254 | 0.430929 | 4.819638 |
| Chinese prompts (candidates) | 44 | 20.169352 | 6.830381 | 0.510691 | 0.417435 | 4.813295 |
| English prompts (candidates) | 40 | 19.591346 | 6.622144 | 0.490874 | 0.445772 | 4.826615 |
| Chinese prompts (selected) | 22 | 16.982242 | 6.788523 | 0.517202 | 0.409531 | 4.812709 |
| English prompts (selected) | 19 | 16.412770 | 6.625172 | 0.495101 | 0.454285 | 4.821225 |

## Per-metric coverage

| Metric | Candidates n/384 | Selected n/192 |
|---|---:|---:|
| PER | 84/384 | 41/192 |
| SongBench | 84/384 | 41/192 |
| MuQ-MuLan | 84/384 | 41/192 |
| AllMusicCaps | 84/384 | 41/192 |
| Q3O | 84/384 | 41/192 |

## Blockers / explicit claims status

- B generation 84/384 public, local 84; remaining slots PENDING.
- B ASR repeats 336/1536 ({'transformers-rocm-fallback': 336}); native vLLM qualified=False.
- B candidate metric values 420/1920: PER=84/384, SongBench=84/384, MuQ-MuLan=84/384, AllMusicCaps=84/384, Q3O=84/384
- B selected rows 41/192, five-metric complete 41/192, selected values 205/960.
- Numerical lossless thresholds not met; do not claim lossless INT8/fused quant. dequant_rel_l2_max=0.002319579478353262; tolerance_check={"code_agreement_ok": true, "code_max_diff_ok": true, "dequant_rel_l2_ok": false, "edge_scale_rel_diff_ok": true, "gemv_exact_ok": true, "gemv_rel_l2_ok": true, "scale_rel_diff_ok": true}
- B-only public readback verification receipt pending.
- Claims: see `BLOG_CLAIMS.md`; numerical losslessness is **not** claimed unless thresholds pass.
- Recompute from public files only: `python3 analysis/recompute_public_B.py --root <D> --mode PARTIAL|FINAL`.
- Acceptance: `python3 scripts/validate_public_B.py --root <D> --mode PARTIAL|FINAL`.
