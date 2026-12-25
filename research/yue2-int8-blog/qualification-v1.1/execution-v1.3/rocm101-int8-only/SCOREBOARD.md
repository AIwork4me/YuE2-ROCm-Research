# YuE2 INT8 B-only Scoreboard (execution-v1.3/rocm101-int8-only)

Updated: `2026-12-25T10:15:27Z`. **Only arm B**; A/R are historical and excluded. Missing values are `PENDING`, never zero.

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

- Generation: public unique B 164/384; local valid B 164/384; new A jobs 0.
- ASR repeats: 656/1536; backends `{'transformers-rocm-fallback': 656}`; native vLLM qualified: **False**.
- Candidate metric values: 820/1920 — PER 164/384, SongBench 164/384, MuQ-MuLan 164/384, AllMusicCaps 164/384, Q3O 164/384.
- Selected: 81/192 rows; five-metric complete 81/192; selected values 405/960.

## Scores (B only, provisional until denominators close)

| Slice | n | PER micro % ↓ | SongBench ↑ | MuQ-MuLan ↑ | AllMusicCaps ↑ | Q3O ↑ |
|---|---:|---:|---:|---:|---:|---:|
| Selected 192 (complete rows only) | 81 | 16.911627 | 6.693743 | 0.507772 | 0.432266 | 4.760093 |
| All 384 candidates | 164 | 30.726782 | 6.701065 | 0.508553 | 0.429834 | 4.751546 |
| Chinese prompts (candidates) | 77 | 19.682513 | 6.756998 | 0.524618 | 0.407601 | 4.719268 |
| English prompts (candidates) | 87 | 39.908257 | 6.651561 | 0.494335 | 0.449511 | 4.780113 |
| Chinese prompts (selected) | 38 | 16.435201 | 6.744204 | 0.527314 | 0.399548 | 4.741753 |
| English prompts (selected) | 43 | 17.306050 | 6.649150 | 0.490502 | 0.461179 | 4.776300 |

## Per-metric coverage

| Metric | Candidates n/384 | Selected n/192 |
|---|---:|---:|
| PER | 164/384 | 81/192 |
| SongBench | 164/384 | 81/192 |
| MuQ-MuLan | 164/384 | 81/192 |
| AllMusicCaps | 164/384 | 81/192 |
| Q3O | 164/384 | 81/192 |

## Blockers / explicit claims status

- B generation 164/384 public, local 164; remaining slots PENDING.
- B ASR repeats 656/1536 ({'transformers-rocm-fallback': 656}); native vLLM qualified=False.
- B candidate metric values 820/1920: PER=164/384, SongBench=164/384, MuQ-MuLan=164/384, AllMusicCaps=164/384, Q3O=164/384
- B selected rows 81/192, five-metric complete 81/192, selected values 405/960.
- Numerical lossless thresholds not met; do not claim lossless INT8/fused quant. dequant_rel_l2_max=0.002319579478353262; tolerance_check={"code_agreement_ok": true, "code_max_diff_ok": true, "dequant_rel_l2_ok": false, "edge_scale_rel_diff_ok": true, "gemv_exact_ok": true, "gemv_rel_l2_ok": true, "scale_rel_diff_ok": true}
- B-only public readback verification receipt pending.
- Claims: see `BLOG_CLAIMS.md`; numerical losslessness is **not** claimed unless thresholds pass.
- Recompute from public files only: `python3 analysis/recompute_public_B.py --root <D> --mode PARTIAL|FINAL`.
- Acceptance: `python3 scripts/validate_public_B.py --root <D> --mode PARTIAL|FINAL`.
