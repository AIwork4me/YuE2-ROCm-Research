# YuE2 INT8 B-only Scoreboard (execution-v1.3/rocm101-int8-only)

Updated: `2026-12-25T01:56:43Z`. **Only arm B**; A/R are historical and excluded. Missing values are `PENDING`, never zero.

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

- Generation: public unique B 100/384; local valid B 100/384; new A jobs 0.
- ASR repeats: 368/1536; backends `{'transformers-rocm-fallback': 368}`; native vLLM qualified: **False**.
- Candidate metric values: 460/1920 — PER 92/384, SongBench 92/384, MuQ-MuLan 92/384, AllMusicCaps 92/384, Q3O 92/384.
- Selected: 45/192 rows; five-metric complete 45/192; selected values 225/960.

## Scores (B only, provisional until denominators close)

| Slice | n | PER micro % ↓ | SongBench ↑ | MuQ-MuLan ↑ | AllMusicCaps ↑ | Q3O ↑ |
|---|---:|---:|---:|---:|---:|---:|
| Selected 192 (complete rows only) | 45 | 16.570840 | 6.707080 | 0.508333 | 0.432458 | 4.832953 |
| All 384 candidates | 92 | 20.129370 | 6.712743 | 0.506277 | 0.431653 | 4.828528 |
| Chinese prompts (candidates) | 48 | 19.804482 | 6.801205 | 0.515032 | 0.413507 | 4.815833 |
| English prompts (candidates) | 44 | 20.467335 | 6.616238 | 0.496727 | 0.451449 | 4.842378 |
| Chinese prompts (selected) | 24 | 16.701450 | 6.769213 | 0.518044 | 0.405135 | 4.828317 |
| English prompts (selected) | 21 | 16.428870 | 6.636071 | 0.497235 | 0.463684 | 4.838251 |

## Per-metric coverage

| Metric | Candidates n/384 | Selected n/192 |
|---|---:|---:|
| PER | 92/384 | 45/192 |
| SongBench | 92/384 | 45/192 |
| MuQ-MuLan | 92/384 | 45/192 |
| AllMusicCaps | 92/384 | 45/192 |
| Q3O | 92/384 | 45/192 |

## Blockers / explicit claims status

- B generation 100/384 public, local 100; remaining slots PENDING.
- B ASR repeats 368/1536 ({'transformers-rocm-fallback': 368}); native vLLM qualified=False.
- B candidate metric values 460/1920: PER=92/384, SongBench=92/384, MuQ-MuLan=92/384, AllMusicCaps=92/384, Q3O=92/384
- B selected rows 45/192, five-metric complete 45/192, selected values 225/960.
- Numerical lossless thresholds not met; do not claim lossless INT8/fused quant. dequant_rel_l2_max=0.002319579478353262; tolerance_check={"code_agreement_ok": true, "code_max_diff_ok": true, "dequant_rel_l2_ok": false, "edge_scale_rel_diff_ok": true, "gemv_exact_ok": true, "gemv_rel_l2_ok": true, "scale_rel_diff_ok": true}
- B-only public readback verification receipt pending.
- Claims: see `BLOG_CLAIMS.md`; numerical losslessness is **not** claimed unless thresholds pass.
- Recompute from public files only: `python3 analysis/recompute_public_B.py --root <D> --mode PARTIAL|FINAL`.
- Acceptance: `python3 scripts/validate_public_B.py --root <D> --mode PARTIAL|FINAL`.
