# YuE2 INT8 B-only Scoreboard (execution-v1.3/rocm101-int8-only)

Updated: `2026-12-26T16:19:14Z`. **Only arm B**; A/R are historical and excluded. Missing values are `PENDING`, never zero.

## Gates

| Gate | Status |
|---|---|
| GEN_FULL | PASS |
| ASR_FULL | PASS |
| EXTENDED_EVAL | PASS |
| STANDARD_EVAL | PASS |
| NUMERICS | FAIL |
| ACCELERATION_AUDIT | PASS |
| NATIVE_PER | FAIL |
| REMOTE_VERIFIED | PASS |
| BLOG_READY | BLOCKED |

## Coverage (formal B denominators)

- Generation: public unique B 384/384; local valid B 384/384; new A jobs 0.
- ASR repeats: 1536/1536; backends `{'transformers-rocm-fallback': 1536}`; native vLLM qualified: **False**.
- Candidate metric values: 1920/1920 — PER 384/384, SongBench 384/384, MuQ-MuLan 384/384, AllMusicCaps 384/384, Q3O 384/384.
- Selected: 192/192 rows; five-metric complete 192/192; selected values 960/960.

## Scores (B only, provisional until denominators close)

| Slice | n | PER micro % ↓ | SongBench ↑ | MuQ-MuLan ↑ | AllMusicCaps ↑ | Q3O ↑ |
|---|---:|---:|---:|---:|---:|---:|
| Selected 192 (complete rows only) | 192 | 17.043279 | 6.709322 | 0.511163 | 0.412424 | 4.683389 |
| All 384 candidates | 384 | 35.881401 | 6.708498 | 0.504284 | 0.409287 | 4.690017 |
| Chinese prompts (candidates) | 188 | 20.586737 | 6.778382 | 0.516618 | 0.395574 | 4.674608 |
| English prompts (candidates) | 196 | 49.352508 | 6.641467 | 0.492453 | 0.422440 | 4.704796 |
| Chinese prompts (selected) | 94 | 16.608158 | 6.794657 | 0.522869 | 0.395167 | 4.683862 |
| English prompts (selected) | 98 | 17.426521 | 6.627471 | 0.499935 | 0.428978 | 4.682934 |

## Per-metric coverage

| Metric | Candidates n/384 | Selected n/192 |
|---|---:|---:|
| PER | 384/384 | 192/192 |
| SongBench | 384/384 | 192/192 |
| MuQ-MuLan | 384/384 | 192/192 |
| AllMusicCaps | 384/384 | 192/192 |
| Q3O | 384/384 | 192/192 |

## Blockers / explicit claims status

- Native ROCm vLLM PER not qualified; primary ASR table is explicitly labeled transformers-rocm-fallback and is never claimed as native vLLM.
- Numerical lossless thresholds not met; do not claim lossless INT8/fused quant. dequant_rel_l2_max=0.002319579478353262; tolerance_check={"code_agreement_ok": true, "code_max_diff_ok": true, "dequant_rel_l2_ok": false, "edge_scale_rel_diff_ok": true, "gemv_exact_ok": true, "gemv_rel_l2_ok": true, "scale_rel_diff_ok": true}
- Claims: see `BLOG_CLAIMS.md`; numerical losslessness is **not** claimed unless thresholds pass.
- Recompute from public files only: `python3 analysis/recompute_public_B.py --root <D> --mode PARTIAL|FINAL`.
- Acceptance: `python3 scripts/validate_public_B.py --root <D> --mode PARTIAL|FINAL`.
