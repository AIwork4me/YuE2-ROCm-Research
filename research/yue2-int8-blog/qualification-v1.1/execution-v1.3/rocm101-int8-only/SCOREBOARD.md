# YuE2 INT8 B-only Scoreboard (execution-v1.3/rocm101-int8-only)

Updated: `2026-12-25T09:44:44Z`. **Only arm B**; A/R are historical and excluded. Missing values are `PENDING`, never zero.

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
- ASR repeats: 624/1536; backends `{'transformers-rocm-fallback': 624}`; native vLLM qualified: **False**.
- Candidate metric values: 780/1920 — PER 156/384, SongBench 156/384, MuQ-MuLan 156/384, AllMusicCaps 156/384, Q3O 156/384.
- Selected: 77/192 rows; five-metric complete 77/192; selected values 385/960.

## Scores (B only, provisional until denominators close)

| Slice | n | PER micro % ↓ | SongBench ↑ | MuQ-MuLan ↑ | AllMusicCaps ↑ | Q3O ↑ |
|---|---:|---:|---:|---:|---:|---:|
| Selected 192 (complete rows only) | 77 | 16.566909 | 6.690155 | 0.508529 | 0.427772 | 4.758794 |
| All 384 candidates | 156 | 30.286962 | 6.697509 | 0.510322 | 0.424974 | 4.744315 |
| Chinese prompts (candidates) | 74 | 20.050628 | 6.761549 | 0.526624 | 0.403825 | 4.712392 |
| English prompts (candidates) | 82 | 39.188122 | 6.639716 | 0.495611 | 0.444059 | 4.773124 |
| Chinese prompts (selected) | 37 | 16.658520 | 6.750014 | 0.528325 | 0.397993 | 4.743783 |
| English prompts (selected) | 40 | 16.485361 | 6.634786 | 0.490219 | 0.455317 | 4.772680 |

## Per-metric coverage

| Metric | Candidates n/384 | Selected n/192 |
|---|---:|---:|
| PER | 156/384 | 77/192 |
| SongBench | 156/384 | 77/192 |
| MuQ-MuLan | 156/384 | 77/192 |
| AllMusicCaps | 156/384 | 77/192 |
| Q3O | 156/384 | 77/192 |

## Blockers / explicit claims status

- B generation 164/384 public, local 164; remaining slots PENDING.
- B ASR repeats 624/1536 ({'transformers-rocm-fallback': 624}); native vLLM qualified=False.
- B candidate metric values 780/1920: PER=156/384, SongBench=156/384, MuQ-MuLan=156/384, AllMusicCaps=156/384, Q3O=156/384
- B selected rows 77/192, five-metric complete 77/192, selected values 385/960.
- Numerical lossless thresholds not met; do not claim lossless INT8/fused quant. dequant_rel_l2_max=0.002319579478353262; tolerance_check={"code_agreement_ok": true, "code_max_diff_ok": true, "dequant_rel_l2_ok": false, "edge_scale_rel_diff_ok": true, "gemv_exact_ok": true, "gemv_rel_l2_ok": true, "scale_rel_diff_ok": true}
- B-only public readback verification receipt pending.
- Claims: see `BLOG_CLAIMS.md`; numerical losslessness is **not** claimed unless thresholds pass.
- Recompute from public files only: `python3 analysis/recompute_public_B.py --root <D> --mode PARTIAL|FINAL`.
- Acceptance: `python3 scripts/validate_public_B.py --root <D> --mode PARTIAL|FINAL`.
