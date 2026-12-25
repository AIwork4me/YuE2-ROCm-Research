# YuE2 INT8 B-only Scoreboard (execution-v1.3/rocm101-int8-only)

Updated: `2026-12-25T22:16:53Z`. **Only arm B**; A/R are historical and excluded. Missing values are `PENDING`, never zero.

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

- Generation: public unique B 252/384; local valid B 252/384; new A jobs 0.
- ASR repeats: 1008/1536; backends `{'transformers-rocm-fallback': 1008}`; native vLLM qualified: **False**.
- Candidate metric values: 1260/1920 — PER 252/384, SongBench 252/384, MuQ-MuLan 252/384, AllMusicCaps 252/384, Q3O 252/384.
- Selected: 125/192 rows; five-metric complete 125/192; selected values 625/960.

## Scores (B only, provisional until denominators close)

| Slice | n | PER micro % ↓ | SongBench ↑ | MuQ-MuLan ↑ | AllMusicCaps ↑ | Q3O ↑ |
|---|---:|---:|---:|---:|---:|---:|
| Selected 192 (complete rows only) | 125 | 17.759493 | 6.719708 | 0.500900 | 0.416599 | 4.681480 |
| All 384 candidates | 252 | 31.564006 | 6.719586 | 0.498486 | 0.409032 | 4.686377 |
| Chinese prompts (candidates) | 123 | 20.438435 | 6.761788 | 0.512519 | 0.398594 | 4.652936 |
| English prompts (candidates) | 129 | 41.503766 | 6.679346 | 0.485107 | 0.418984 | 4.718262 |
| Chinese prompts (selected) | 61 | 16.673646 | 6.758948 | 0.517198 | 0.397515 | 4.676566 |
| English prompts (selected) | 64 | 18.729197 | 6.682308 | 0.485366 | 0.434788 | 4.686163 |

## Per-metric coverage

| Metric | Candidates n/384 | Selected n/192 |
|---|---:|---:|
| PER | 252/384 | 125/192 |
| SongBench | 252/384 | 125/192 |
| MuQ-MuLan | 252/384 | 125/192 |
| AllMusicCaps | 252/384 | 125/192 |
| Q3O | 252/384 | 125/192 |

## Blockers / explicit claims status

- B generation 252/384 public, local 252; remaining slots PENDING.
- B ASR repeats 1008/1536 ({'transformers-rocm-fallback': 1008}); native vLLM qualified=False.
- B candidate metric values 1260/1920: PER=252/384, SongBench=252/384, MuQ-MuLan=252/384, AllMusicCaps=252/384, Q3O=252/384
- B selected rows 125/192, five-metric complete 125/192, selected values 625/960.
- Numerical lossless thresholds not met; do not claim lossless INT8/fused quant. dequant_rel_l2_max=0.002319579478353262; tolerance_check={"code_agreement_ok": true, "code_max_diff_ok": true, "dequant_rel_l2_ok": false, "edge_scale_rel_diff_ok": true, "gemv_exact_ok": true, "gemv_rel_l2_ok": true, "scale_rel_diff_ok": true}
- B-only public readback verification receipt pending.
- Claims: see `BLOG_CLAIMS.md`; numerical losslessness is **not** claimed unless thresholds pass.
- Recompute from public files only: `python3 analysis/recompute_public_B.py --root <D> --mode PARTIAL|FINAL`.
- Acceptance: `python3 scripts/validate_public_B.py --root <D> --mode PARTIAL|FINAL`.
