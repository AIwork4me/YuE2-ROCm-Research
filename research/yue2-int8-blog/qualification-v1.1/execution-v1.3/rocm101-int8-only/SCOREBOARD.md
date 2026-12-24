# YuE2 INT8 B-only Scoreboard (execution-v1.3/rocm101-int8-only)

Updated: `2026-12-24T20:36:25Z`. **Only arm B**; A/R are historical and excluded. Missing values are `PENDING`, never zero.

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

- Generation: public unique B 52/384; local valid B 52/384; new A jobs 0.
- ASR repeats: 208/1536; backends `{'transformers-rocm-fallback': 208}`; native vLLM qualified: **False**.
- Candidate metric values: 260/1920 — PER 52/384, SongBench 52/384, MuQ-MuLan 52/384, AllMusicCaps 52/384, Q3O 52/384.
- Selected: 25/192 rows; five-metric complete 25/192; selected values 125/960.

## Scores (B only, provisional until denominators close)

| Slice | n | PER micro % ↓ | SongBench ↑ | MuQ-MuLan ↑ | AllMusicCaps ↑ | Q3O ↑ |
|---|---:|---:|---:|---:|---:|---:|
| Selected 192 (complete rows only) | 25 | 17.180572 | 6.696299 | 0.494620 | 0.418257 | 4.809143 |
| All 384 candidates | 52 | 19.804448 | 6.744330 | 0.493479 | 0.415010 | 4.810726 |
| Chinese prompts (candidates) | 30 | 21.792865 | 6.838231 | 0.501199 | 0.411519 | 4.821304 |
| English prompts (candidates) | 22 | 17.039074 | 6.616282 | 0.482953 | 0.419770 | 4.796302 |
| Chinese prompts (selected) | 15 | 19.131581 | 6.794759 | 0.506201 | 0.409713 | 4.816974 |
| English prompts (selected) | 10 | 14.109713 | 6.548610 | 0.477248 | 0.431074 | 4.797397 |

## Per-metric coverage

| Metric | Candidates n/384 | Selected n/192 |
|---|---:|---:|
| PER | 52/384 | 25/192 |
| SongBench | 52/384 | 25/192 |
| MuQ-MuLan | 52/384 | 25/192 |
| AllMusicCaps | 52/384 | 25/192 |
| Q3O | 52/384 | 25/192 |

## Blockers / explicit claims status

- B generation 52/384 public, local 52; remaining slots PENDING.
- B ASR repeats 208/1536 ({'transformers-rocm-fallback': 208}); native vLLM qualified=False.
- B candidate metric values 260/1920: PER=52/384, SongBench=52/384, MuQ-MuLan=52/384, AllMusicCaps=52/384, Q3O=52/384
- B selected rows 25/192, five-metric complete 25/192, selected values 125/960.
- Numerical lossless thresholds not met; do not claim lossless INT8/fused quant. dequant_rel_l2_max=0.002319579478353262; tolerance_check={"code_agreement_ok": true, "code_max_diff_ok": true, "dequant_rel_l2_ok": false, "edge_scale_rel_diff_ok": true, "gemv_exact_ok": true, "gemv_rel_l2_ok": true, "scale_rel_diff_ok": true}
- B-only public readback verification receipt pending.
- Claims: see `BLOG_CLAIMS.md`; numerical losslessness is **not** claimed unless thresholds pass.
- Recompute from public files only: `python3 analysis/recompute_public_B.py --root <D> --mode PARTIAL|FINAL`.
- Acceptance: `python3 scripts/validate_public_B.py --root <D> --mode PARTIAL|FINAL`.
