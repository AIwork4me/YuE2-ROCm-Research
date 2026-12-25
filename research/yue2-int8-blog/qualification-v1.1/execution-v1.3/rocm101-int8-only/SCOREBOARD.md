# YuE2 INT8 B-only Scoreboard (execution-v1.3/rocm101-int8-only)

Updated: `2026-12-25T08:49:19Z`. **Only arm B**; A/R are historical and excluded. Missing values are `PENDING`, never zero.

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

- Generation: public unique B 156/384; local valid B 156/384; new A jobs 0.
- ASR repeats: 592/1536; backends `{'transformers-rocm-fallback': 592}`; native vLLM qualified: **False**.
- Candidate metric values: 740/1920 — PER 148/384, SongBench 148/384, MuQ-MuLan 148/384, AllMusicCaps 148/384, Q3O 148/384.
- Selected: 73/192 rows; five-metric complete 73/192; selected values 365/960.

## Scores (B only, provisional until denominators close)

| Slice | n | PER micro % ↓ | SongBench ↑ | MuQ-MuLan ↑ | AllMusicCaps ↑ | Q3O ↑ |
|---|---:|---:|---:|---:|---:|---:|
| Selected 192 (complete rows only) | 73 | 16.719756 | 6.689015 | 0.505671 | 0.431493 | 4.745577 |
| All 384 candidates | 148 | 31.188568 | 6.696673 | 0.508303 | 0.427122 | 4.734050 |
| Chinese prompts (candidates) | 71 | 19.859049 | 6.770405 | 0.526004 | 0.408655 | 4.700239 |
| English prompts (candidates) | 77 | 41.489849 | 6.628687 | 0.491981 | 0.444150 | 4.765227 |
| Chinese prompts (selected) | 35 | 16.454267 | 6.753785 | 0.526143 | 0.402329 | 4.729142 |
| English prompts (selected) | 38 | 16.960396 | 6.629358 | 0.486815 | 0.458354 | 4.760716 |

## Per-metric coverage

| Metric | Candidates n/384 | Selected n/192 |
|---|---:|---:|
| PER | 148/384 | 73/192 |
| SongBench | 148/384 | 73/192 |
| MuQ-MuLan | 148/384 | 73/192 |
| AllMusicCaps | 148/384 | 73/192 |
| Q3O | 148/384 | 73/192 |

## Blockers / explicit claims status

- B generation 156/384 public, local 156; remaining slots PENDING.
- B ASR repeats 592/1536 ({'transformers-rocm-fallback': 592}); native vLLM qualified=False.
- B candidate metric values 740/1920: PER=148/384, SongBench=148/384, MuQ-MuLan=148/384, AllMusicCaps=148/384, Q3O=148/384
- B selected rows 73/192, five-metric complete 73/192, selected values 365/960.
- Numerical lossless thresholds not met; do not claim lossless INT8/fused quant. dequant_rel_l2_max=0.002319579478353262; tolerance_check={"code_agreement_ok": true, "code_max_diff_ok": true, "dequant_rel_l2_ok": false, "edge_scale_rel_diff_ok": true, "gemv_exact_ok": true, "gemv_rel_l2_ok": true, "scale_rel_diff_ok": true}
- B-only public readback verification receipt pending.
- Claims: see `BLOG_CLAIMS.md`; numerical losslessness is **not** claimed unless thresholds pass.
- Recompute from public files only: `python3 analysis/recompute_public_B.py --root <D> --mode PARTIAL|FINAL`.
- Acceptance: `python3 scripts/validate_public_B.py --root <D> --mode PARTIAL|FINAL`.
