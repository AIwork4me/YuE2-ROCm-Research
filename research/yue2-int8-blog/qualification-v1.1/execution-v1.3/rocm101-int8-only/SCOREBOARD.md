# YuE2 INT8 B-only Scoreboard (execution-v1.3/rocm101-int8-only)

Updated: `2026-12-26T02:29:01Z`. **Only arm B**; A/R are historical and excluded. Missing values are `PENDING`, never zero.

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

- Generation: public unique B 284/384; local valid B 284/384; new A jobs 0.
- ASR repeats: 1136/1536; backends `{'transformers-rocm-fallback': 1136}`; native vLLM qualified: **False**.
- Candidate metric values: 1420/1920 — PER 284/384, SongBench 284/384, MuQ-MuLan 284/384, AllMusicCaps 284/384, Q3O 284/384.
- Selected: 141/192 rows; five-metric complete 141/192; selected values 705/960.

## Scores (B only, provisional until denominators close)

| Slice | n | PER micro % ↓ | SongBench ↑ | MuQ-MuLan ↑ | AllMusicCaps ↑ | Q3O ↑ |
|---|---:|---:|---:|---:|---:|---:|
| Selected 192 (complete rows only) | 141 | 17.699873 | 6.707117 | 0.498946 | 0.417451 | 4.684286 |
| All 384 candidates | 284 | 38.651439 | 6.710192 | 0.495299 | 0.411689 | 4.690304 |
| Chinese prompts (candidates) | 134 | 20.461142 | 6.769328 | 0.510308 | 0.400894 | 4.672437 |
| English prompts (candidates) | 150 | 53.388775 | 6.657363 | 0.481890 | 0.421334 | 4.706264 |
| Chinese prompts (selected) | 67 | 16.692617 | 6.769026 | 0.516184 | 0.400958 | 4.690039 |
| English prompts (selected) | 74 | 18.523935 | 6.651064 | 0.483339 | 0.432383 | 4.679077 |

## Per-metric coverage

| Metric | Candidates n/384 | Selected n/192 |
|---|---:|---:|
| PER | 284/384 | 141/192 |
| SongBench | 284/384 | 141/192 |
| MuQ-MuLan | 284/384 | 141/192 |
| AllMusicCaps | 284/384 | 141/192 |
| Q3O | 284/384 | 141/192 |

## Blockers / explicit claims status

- B generation 284/384 public, local 284; remaining slots PENDING.
- B ASR repeats 1136/1536 ({'transformers-rocm-fallback': 1136}); native vLLM qualified=False.
- B candidate metric values 1420/1920: PER=284/384, SongBench=284/384, MuQ-MuLan=284/384, AllMusicCaps=284/384, Q3O=284/384
- B selected rows 141/192, five-metric complete 141/192, selected values 705/960.
- Numerical lossless thresholds not met; do not claim lossless INT8/fused quant. dequant_rel_l2_max=0.002319579478353262; tolerance_check={"code_agreement_ok": true, "code_max_diff_ok": true, "dequant_rel_l2_ok": false, "edge_scale_rel_diff_ok": true, "gemv_exact_ok": true, "gemv_rel_l2_ok": true, "scale_rel_diff_ok": true}
- B-only public readback verification receipt pending.
- Claims: see `BLOG_CLAIMS.md`; numerical losslessness is **not** claimed unless thresholds pass.
- Recompute from public files only: `python3 analysis/recompute_public_B.py --root <D> --mode PARTIAL|FINAL`.
- Acceptance: `python3 scripts/validate_public_B.py --root <D> --mode PARTIAL|FINAL`.
