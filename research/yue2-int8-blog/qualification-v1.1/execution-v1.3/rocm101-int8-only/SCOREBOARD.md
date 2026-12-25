# YuE2 INT8 B-only Scoreboard (execution-v1.3/rocm101-int8-only)

Updated: `2026-12-25T13:44:32Z`. **Only arm B**; A/R are historical and excluded. Missing values are `PENDING`, never zero.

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

- Generation: public unique B 188/384; local valid B 188/384; new A jobs 0.
- ASR repeats: 752/1536; backends `{'transformers-rocm-fallback': 752}`; native vLLM qualified: **False**.
- Candidate metric values: 940/1920 — PER 188/384, SongBench 188/384, MuQ-MuLan 188/384, AllMusicCaps 188/384, Q3O 188/384.
- Selected: 93/192 rows; five-metric complete 93/192; selected values 465/960.

## Scores (B only, provisional until denominators close)

| Slice | n | PER micro % ↓ | SongBench ↑ | MuQ-MuLan ↑ | AllMusicCaps ↑ | Q3O ↑ |
|---|---:|---:|---:|---:|---:|---:|
| Selected 192 (complete rows only) | 93 | 17.664784 | 6.695616 | 0.506789 | 0.423212 | 4.758611 |
| All 384 candidates | 188 | 34.969995 | 6.696531 | 0.508392 | 0.421814 | 4.755566 |
| Chinese prompts (candidates) | 92 | 19.621212 | 6.733387 | 0.518899 | 0.408979 | 4.745578 |
| English prompts (candidates) | 96 | 48.991388 | 6.661210 | 0.498323 | 0.434114 | 4.765137 |
| Chinese prompts (selected) | 46 | 15.721100 | 6.729346 | 0.520775 | 0.404499 | 4.773622 |
| English prompts (selected) | 47 | 19.470364 | 6.662604 | 0.493100 | 0.441526 | 4.743920 |

## Per-metric coverage

| Metric | Candidates n/384 | Selected n/192 |
|---|---:|---:|
| PER | 188/384 | 93/192 |
| SongBench | 188/384 | 93/192 |
| MuQ-MuLan | 188/384 | 93/192 |
| AllMusicCaps | 188/384 | 93/192 |
| Q3O | 188/384 | 93/192 |

## Blockers / explicit claims status

- B generation 188/384 public, local 188; remaining slots PENDING.
- B ASR repeats 752/1536 ({'transformers-rocm-fallback': 752}); native vLLM qualified=False.
- B candidate metric values 940/1920: PER=188/384, SongBench=188/384, MuQ-MuLan=188/384, AllMusicCaps=188/384, Q3O=188/384
- B selected rows 93/192, five-metric complete 93/192, selected values 465/960.
- Numerical lossless thresholds not met; do not claim lossless INT8/fused quant. dequant_rel_l2_max=0.002319579478353262; tolerance_check={"code_agreement_ok": true, "code_max_diff_ok": true, "dequant_rel_l2_ok": false, "edge_scale_rel_diff_ok": true, "gemv_exact_ok": true, "gemv_rel_l2_ok": true, "scale_rel_diff_ok": true}
- B-only public readback verification receipt pending.
- Claims: see `BLOG_CLAIMS.md`; numerical losslessness is **not** claimed unless thresholds pass.
- Recompute from public files only: `python3 analysis/recompute_public_B.py --root <D> --mode PARTIAL|FINAL`.
- Acceptance: `python3 scripts/validate_public_B.py --root <D> --mode PARTIAL|FINAL`.
