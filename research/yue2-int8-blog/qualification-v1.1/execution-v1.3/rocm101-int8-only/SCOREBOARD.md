# YuE2 INT8 B-only Scoreboard (execution-v1.3/rocm101-int8-only)

Updated: `2026-12-26T13:46:49Z`. **Only arm B**; A/R are historical and excluded. Missing values are `PENDING`, never zero.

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

- Generation: public unique B 372/384; local valid B 372/384; new A jobs 0.
- ASR repeats: 1488/1536; backends `{'transformers-rocm-fallback': 1488}`; native vLLM qualified: **False**.
- Candidate metric values: 1860/1920 — PER 372/384, SongBench 372/384, MuQ-MuLan 372/384, AllMusicCaps 372/384, Q3O 372/384.
- Selected: 185/192 rows; five-metric complete 185/192; selected values 925/960.

## Scores (B only, provisional until denominators close)

| Slice | n | PER micro % ↓ | SongBench ↑ | MuQ-MuLan ↑ | AllMusicCaps ↑ | Q3O ↑ |
|---|---:|---:|---:|---:|---:|---:|
| Selected 192 (complete rows only) | 185 | 16.804312 | 6.712139 | 0.508183 | 0.410931 | 4.694420 |
| All 384 candidates | 372 | 34.441093 | 6.709071 | 0.502296 | 0.408012 | 4.704134 |
| Chinese prompts (candidates) | 183 | 20.284864 | 6.776761 | 0.516393 | 0.395482 | 4.712010 |
| English prompts (candidates) | 189 | 47.040756 | 6.643529 | 0.488647 | 0.420145 | 4.696508 |
| Chinese prompts (selected) | 91 | 16.449149 | 6.793046 | 0.521123 | 0.393881 | 4.714727 |
| English prompts (selected) | 94 | 17.119889 | 6.633815 | 0.495657 | 0.427437 | 4.674761 |

## Per-metric coverage

| Metric | Candidates n/384 | Selected n/192 |
|---|---:|---:|
| PER | 372/384 | 185/192 |
| SongBench | 372/384 | 185/192 |
| MuQ-MuLan | 372/384 | 185/192 |
| AllMusicCaps | 372/384 | 185/192 |
| Q3O | 372/384 | 185/192 |

## Blockers / explicit claims status

- B generation 372/384 public, local 372; remaining slots PENDING.
- B ASR repeats 1488/1536 ({'transformers-rocm-fallback': 1488}); native vLLM qualified=False.
- B candidate metric values 1860/1920: PER=372/384, SongBench=372/384, MuQ-MuLan=372/384, AllMusicCaps=372/384, Q3O=372/384
- B selected rows 185/192, five-metric complete 185/192, selected values 925/960.
- Numerical lossless thresholds not met; do not claim lossless INT8/fused quant. dequant_rel_l2_max=0.002319579478353262; tolerance_check={"code_agreement_ok": true, "code_max_diff_ok": true, "dequant_rel_l2_ok": false, "edge_scale_rel_diff_ok": true, "gemv_exact_ok": true, "gemv_rel_l2_ok": true, "scale_rel_diff_ok": true}
- B-only public readback verification receipt pending.
- Claims: see `BLOG_CLAIMS.md`; numerical losslessness is **not** claimed unless thresholds pass.
- Recompute from public files only: `python3 analysis/recompute_public_B.py --root <D> --mode PARTIAL|FINAL`.
- Acceptance: `python3 scripts/validate_public_B.py --root <D> --mode PARTIAL|FINAL`.
