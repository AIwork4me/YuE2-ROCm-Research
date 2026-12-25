# YuE2 INT8 B-only Scoreboard (execution-v1.3/rocm101-int8-only)

Updated: `2026-12-25T06:10:59Z`. **Only arm B**; A/R are historical and excluded. Missing values are `PENDING`, never zero.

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

- Generation: public unique B 132/384; local valid B 132/384; new A jobs 0.
- ASR repeats: 528/1536; backends `{'transformers-rocm-fallback': 528}`; native vLLM qualified: **False**.
- Candidate metric values: 660/1920 — PER 132/384, SongBench 132/384, MuQ-MuLan 132/384, AllMusicCaps 132/384, Q3O 132/384.
- Selected: 65/192 rows; five-metric complete 65/192; selected values 325/960.

## Scores (B only, provisional until denominators close)

| Slice | n | PER micro % ↓ | SongBench ↑ | MuQ-MuLan ↑ | AllMusicCaps ↑ | Q3O ↑ |
|---|---:|---:|---:|---:|---:|---:|
| Selected 192 (complete rows only) | 65 | 16.932031 | 6.682576 | 0.504361 | 0.428110 | 4.736738 |
| All 384 candidates | 132 | 33.099120 | 6.700367 | 0.504746 | 0.422930 | 4.722053 |
| Chinese prompts (candidates) | 65 | 20.306914 | 6.766006 | 0.520306 | 0.409879 | 4.672569 |
| English prompts (candidates) | 67 | 45.559831 | 6.636688 | 0.489650 | 0.435591 | 4.770060 |
| Chinese prompts (selected) | 32 | 16.784085 | 6.734664 | 0.521091 | 0.402524 | 4.703749 |
| English prompts (selected) | 33 | 17.075828 | 6.632066 | 0.488138 | 0.452920 | 4.768727 |

## Per-metric coverage

| Metric | Candidates n/384 | Selected n/192 |
|---|---:|---:|
| PER | 132/384 | 65/192 |
| SongBench | 132/384 | 65/192 |
| MuQ-MuLan | 132/384 | 65/192 |
| AllMusicCaps | 132/384 | 65/192 |
| Q3O | 132/384 | 65/192 |

## Blockers / explicit claims status

- B generation 132/384 public, local 132; remaining slots PENDING.
- B ASR repeats 528/1536 ({'transformers-rocm-fallback': 528}); native vLLM qualified=False.
- B candidate metric values 660/1920: PER=132/384, SongBench=132/384, MuQ-MuLan=132/384, AllMusicCaps=132/384, Q3O=132/384
- B selected rows 65/192, five-metric complete 65/192, selected values 325/960.
- Numerical lossless thresholds not met; do not claim lossless INT8/fused quant. dequant_rel_l2_max=0.002319579478353262; tolerance_check={"code_agreement_ok": true, "code_max_diff_ok": true, "dequant_rel_l2_ok": false, "edge_scale_rel_diff_ok": true, "gemv_exact_ok": true, "gemv_rel_l2_ok": true, "scale_rel_diff_ok": true}
- B-only public readback verification receipt pending.
- Claims: see `BLOG_CLAIMS.md`; numerical losslessness is **not** claimed unless thresholds pass.
- Recompute from public files only: `python3 analysis/recompute_public_B.py --root <D> --mode PARTIAL|FINAL`.
- Acceptance: `python3 scripts/validate_public_B.py --root <D> --mode PARTIAL|FINAL`.
