# YuE2 INT8 B-only Scoreboard (execution-v1.3/rocm101-int8-only)

Updated: `2026-12-26T06:28:05Z`. **Only arm B**; A/R are historical and excluded. Missing values are `PENDING`, never zero.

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

- Generation: public unique B 316/384; local valid B 316/384; new A jobs 0.
- ASR repeats: 1264/1536; backends `{'transformers-rocm-fallback': 1264}`; native vLLM qualified: **False**.
- Candidate metric values: 1580/1920 — PER 316/384, SongBench 316/384, MuQ-MuLan 316/384, AllMusicCaps 316/384, Q3O 316/384.
- Selected: 157/192 rows; five-metric complete 157/192; selected values 785/960.

## Scores (B only, provisional until denominators close)

| Slice | n | PER micro % ↓ | SongBench ↑ | MuQ-MuLan ↑ | AllMusicCaps ↑ | Q3O ↑ |
|---|---:|---:|---:|---:|---:|---:|
| Selected 192 (complete rows only) | 157 | 17.250307 | 6.710289 | 0.502951 | 0.416104 | 4.689323 |
| All 384 candidates | 316 | 36.528402 | 6.706838 | 0.498853 | 0.412100 | 4.698100 |
| Chinese prompts (candidates) | 150 | 20.650558 | 6.759282 | 0.513540 | 0.403140 | 4.680922 |
| English prompts (candidates) | 166 | 49.381921 | 6.659448 | 0.485581 | 0.420197 | 4.713623 |
| Chinese prompts (selected) | 75 | 16.654568 | 6.772629 | 0.517947 | 0.401504 | 4.689239 |
| English prompts (selected) | 82 | 17.737422 | 6.653270 | 0.489236 | 0.429458 | 4.689400 |

## Per-metric coverage

| Metric | Candidates n/384 | Selected n/192 |
|---|---:|---:|
| PER | 316/384 | 157/192 |
| SongBench | 316/384 | 157/192 |
| MuQ-MuLan | 316/384 | 157/192 |
| AllMusicCaps | 316/384 | 157/192 |
| Q3O | 316/384 | 157/192 |

## Blockers / explicit claims status

- B generation 316/384 public, local 316; remaining slots PENDING.
- B ASR repeats 1264/1536 ({'transformers-rocm-fallback': 1264}); native vLLM qualified=False.
- B candidate metric values 1580/1920: PER=316/384, SongBench=316/384, MuQ-MuLan=316/384, AllMusicCaps=316/384, Q3O=316/384
- B selected rows 157/192, five-metric complete 157/192, selected values 785/960.
- Numerical lossless thresholds not met; do not claim lossless INT8/fused quant. dequant_rel_l2_max=0.002319579478353262; tolerance_check={"code_agreement_ok": true, "code_max_diff_ok": true, "dequant_rel_l2_ok": false, "edge_scale_rel_diff_ok": true, "gemv_exact_ok": true, "gemv_rel_l2_ok": true, "scale_rel_diff_ok": true}
- B-only public readback verification receipt pending.
- Claims: see `BLOG_CLAIMS.md`; numerical losslessness is **not** claimed unless thresholds pass.
- Recompute from public files only: `python3 analysis/recompute_public_B.py --root <D> --mode PARTIAL|FINAL`.
- Acceptance: `python3 scripts/validate_public_B.py --root <D> --mode PARTIAL|FINAL`.
