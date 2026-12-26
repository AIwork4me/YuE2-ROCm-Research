# YuE2 INT8 B-only Scoreboard (execution-v1.3/rocm101-int8-only)

Updated: `2026-12-26T10:36:56Z`. **Only arm B**; A/R are historical and excluded. Missing values are `PENDING`, never zero.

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

- Generation: public unique B 348/384; local valid B 348/384; new A jobs 0.
- ASR repeats: 1392/1536; backends `{'transformers-rocm-fallback': 1392}`; native vLLM qualified: **False**.
- Candidate metric values: 1740/1920 — PER 348/384, SongBench 348/384, MuQ-MuLan 348/384, AllMusicCaps 348/384, Q3O 348/384.
- Selected: 173/192 rows; five-metric complete 173/192; selected values 865/960.

## Scores (B only, provisional until denominators close)

| Slice | n | PER micro % ↓ | SongBench ↑ | MuQ-MuLan ↑ | AllMusicCaps ↑ | Q3O ↑ |
|---|---:|---:|---:|---:|---:|---:|
| Selected 192 (complete rows only) | 173 | 16.750004 | 6.707770 | 0.506329 | 0.415123 | 4.708503 |
| All 384 candidates | 348 | 34.912238 | 6.708158 | 0.501165 | 0.412618 | 4.716186 |
| Chinese prompts (candidates) | 172 | 20.059849 | 6.770206 | 0.514768 | 0.400045 | 4.702160 |
| English prompts (candidates) | 176 | 48.121309 | 6.647520 | 0.487871 | 0.424904 | 4.729894 |
| Chinese prompts (selected) | 86 | 16.061145 | 6.780446 | 0.519081 | 0.397817 | 4.709770 |
| English prompts (selected) | 87 | 17.367000 | 6.635930 | 0.493724 | 0.432231 | 4.707250 |

## Per-metric coverage

| Metric | Candidates n/384 | Selected n/192 |
|---|---:|---:|
| PER | 348/384 | 173/192 |
| SongBench | 348/384 | 173/192 |
| MuQ-MuLan | 348/384 | 173/192 |
| AllMusicCaps | 348/384 | 173/192 |
| Q3O | 348/384 | 173/192 |

## Blockers / explicit claims status

- B generation 348/384 public, local 348; remaining slots PENDING.
- B ASR repeats 1392/1536 ({'transformers-rocm-fallback': 1392}); native vLLM qualified=False.
- B candidate metric values 1740/1920: PER=348/384, SongBench=348/384, MuQ-MuLan=348/384, AllMusicCaps=348/384, Q3O=348/384
- B selected rows 173/192, five-metric complete 173/192, selected values 865/960.
- Numerical lossless thresholds not met; do not claim lossless INT8/fused quant. dequant_rel_l2_max=0.002319579478353262; tolerance_check={"code_agreement_ok": true, "code_max_diff_ok": true, "dequant_rel_l2_ok": false, "edge_scale_rel_diff_ok": true, "gemv_exact_ok": true, "gemv_rel_l2_ok": true, "scale_rel_diff_ok": true}
- B-only public readback verification receipt pending.
- Claims: see `BLOG_CLAIMS.md`; numerical losslessness is **not** claimed unless thresholds pass.
- Recompute from public files only: `python3 analysis/recompute_public_B.py --root <D> --mode PARTIAL|FINAL`.
- Acceptance: `python3 scripts/validate_public_B.py --root <D> --mode PARTIAL|FINAL`.
