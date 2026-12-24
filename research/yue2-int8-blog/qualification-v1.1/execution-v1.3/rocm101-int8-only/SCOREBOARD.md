# YuE2 INT8 B-only Scoreboard (execution-v1.3/rocm101-int8-only)

Updated: `2026-12-24T23:25:59Z`. **Only arm B**; A/R are historical and excluded. Missing values are `PENDING`, never zero.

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

- Generation: public unique B 76/384; local valid B 76/384; new A jobs 0.
- ASR repeats: 304/1536; backends `{'transformers-rocm-fallback': 304}`; native vLLM qualified: **False**.
- Candidate metric values: 380/1920 — PER 76/384, SongBench 76/384, MuQ-MuLan 76/384, AllMusicCaps 76/384, Q3O 76/384.
- Selected: 37/192 rows; five-metric complete 37/192; selected values 185/960.

## Scores (B only, provisional until denominators close)

| Slice | n | PER micro % ↓ | SongBench ↑ | MuQ-MuLan ↑ | AllMusicCaps ↑ | Q3O ↑ |
|---|---:|---:|---:|---:|---:|---:|
| Selected 192 (complete rows only) | 37 | 17.067128 | 6.684430 | 0.504048 | 0.436595 | 4.801339 |
| All 384 candidates | 76 | 19.747361 | 6.718793 | 0.498734 | 0.432701 | 4.802845 |
| Chinese prompts (candidates) | 38 | 19.987356 | 6.820816 | 0.500742 | 0.417544 | 4.783815 |
| English prompts (candidates) | 38 | 19.507821 | 6.616770 | 0.496725 | 0.447859 | 4.821876 |
| Chinese prompts (selected) | 19 | 17.495175 | 6.771964 | 0.506156 | 0.415531 | 4.783137 |
| English prompts (selected) | 18 | 16.621650 | 6.592033 | 0.501824 | 0.458830 | 4.820553 |

## Per-metric coverage

| Metric | Candidates n/384 | Selected n/192 |
|---|---:|---:|
| PER | 76/384 | 37/192 |
| SongBench | 76/384 | 37/192 |
| MuQ-MuLan | 76/384 | 37/192 |
| AllMusicCaps | 76/384 | 37/192 |
| Q3O | 76/384 | 37/192 |

## Blockers / explicit claims status

- B generation 76/384 public, local 76; remaining slots PENDING.
- B ASR repeats 304/1536 ({'transformers-rocm-fallback': 304}); native vLLM qualified=False.
- B candidate metric values 380/1920: PER=76/384, SongBench=76/384, MuQ-MuLan=76/384, AllMusicCaps=76/384, Q3O=76/384
- B selected rows 37/192, five-metric complete 37/192, selected values 185/960.
- Numerical lossless thresholds not met; do not claim lossless INT8/fused quant. dequant_rel_l2_max=0.002319579478353262; tolerance_check={"code_agreement_ok": true, "code_max_diff_ok": true, "dequant_rel_l2_ok": false, "edge_scale_rel_diff_ok": true, "gemv_exact_ok": true, "gemv_rel_l2_ok": true, "scale_rel_diff_ok": true}
- B-only public readback verification receipt pending.
- Claims: see `BLOG_CLAIMS.md`; numerical losslessness is **not** claimed unless thresholds pass.
- Recompute from public files only: `python3 analysis/recompute_public_B.py --root <D> --mode PARTIAL|FINAL`.
- Acceptance: `python3 scripts/validate_public_B.py --root <D> --mode PARTIAL|FINAL`.
