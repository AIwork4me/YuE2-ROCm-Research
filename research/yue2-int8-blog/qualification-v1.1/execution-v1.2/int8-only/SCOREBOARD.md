# YuE2 INT8 B-only Scoreboard (execution-v1.2/int8-only)

Updated: `2026-12-24T11:27:00Z`. **Only arm B**; A/R are historical and excluded. Missing values are `PENDING`, never zero.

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

- Generation: public unique B 17/384; local valid B 20/384; new A jobs 0.
- ASR repeats: 68/1536; backends `{'transformers-rocm-fallback': 68}`; native vLLM qualified: **False**.
- Candidate metric values: 81/1920 — PER 17/384, SongBench 17/384, MuQ-MuLan 17/384, AllMusicCaps 17/384, Q3O 13/384.
- Selected: 8/192 rows; five-metric complete 6/192; selected values 38/960.

## Scores (B only, provisional until denominators close)

| Slice | n | PER micro % ↓ | SongBench ↑ | MuQ-MuLan ↑ | AllMusicCaps ↑ | Q3O ↑ |
|---|---:|---:|---:|---:|---:|---:|
| Selected 192 (complete rows only) | 8 | 17.267615 | 6.684780 | 0.500815 | 0.375671 | 4.794745 |
| All 384 candidates | 17 | 27.484291 | 6.673544 | 0.506905 | 0.365939 | 4.813187 |
| Chinese prompts (candidates) | 12 | 24.236684 | 6.767802 | 0.525777 | 0.390499 | 4.821429 |
| English prompts (candidates) | 5 | 34.924687 | 6.447326 | 0.461614 | 0.306995 | 4.800000 |
| Chinese prompts (selected) | 6 | 18.698462 | 6.797716 | 0.508751 | 0.392229 | 4.821429 |
| English prompts (selected) | 2 | 13.149455 | 6.345970 | 0.477008 | 0.325998 | 4.741379 |

## Per-metric coverage

| Metric | Candidates n/384 | Selected n/192 |
|---|---:|---:|
| PER | 17/384 | 8/192 |
| SongBench | 17/384 | 8/192 |
| MuQ-MuLan | 17/384 | 8/192 |
| AllMusicCaps | 17/384 | 8/192 |
| Q3O | 13/384 | 6/192 |

## Blockers / explicit claims status

- B generation 17/384 public, local 20; remaining slots PENDING.
- B ASR repeats 68/1536 ({'transformers-rocm-fallback': 68}); native vLLM qualified=False.
- B candidate metric values 81/1920: PER=17/384, SongBench=17/384, MuQ-MuLan=17/384, AllMusicCaps=17/384, Q3O=13/384
- B selected rows 8/192, five-metric complete 6/192, selected values 38/960.
- Numerical lossless thresholds not met; do not claim lossless INT8/fused quant. dequant_rel_l2_max=0.0016755200922489166; tolerance_check={"code_agreement_ok": true, "code_max_diff_ok": true, "dequant_rel_l2_ok": false, "edge_scale_rel_diff_ok": true, "gemv_exact_ok": true, "gemv_rel_l2_ok": true, "scale_rel_diff_ok": true}; forced_replay_R_B_top1=0.9693877551020408; relative_l2_max=0.05745270693216675; target top1>=0.99,l2<=0.01; historical_full_1154={'relative_l2_max': 0.07348810762749004, 'thresholds_pass': False, 'top1_match_rate': 0.9488734835355286}
- B-only public readback verification receipt pending.
- Claims: see `BLOG_CLAIMS.md`; numerical losslessness is **not** claimed unless thresholds pass.
- Recompute from public files only: `python3 analysis/recompute_public_B.py --root <D> --mode PARTIAL|FINAL`.
- Acceptance: `python3 scripts/validate_public_B.py --root <D> --mode PARTIAL|FINAL`.
