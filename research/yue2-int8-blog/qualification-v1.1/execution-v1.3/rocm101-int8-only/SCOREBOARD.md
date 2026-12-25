# YuE2 INT8 B-only Scoreboard (execution-v1.3/rocm101-int8-only)

Updated: `2026-12-25T02:17:02Z`. **Only arm B**; A/R are historical and excluded. Missing values are `PENDING`, never zero.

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
- ASR repeats: 400/1536; backends `{'transformers-rocm-fallback': 400}`; native vLLM qualified: **False**.
- Candidate metric values: 500/1920 — PER 100/384, SongBench 100/384, MuQ-MuLan 100/384, AllMusicCaps 100/384, Q3O 100/384.
- Selected: 49/192 rows; five-metric complete 49/192; selected values 245/960.

## Scores (B only, provisional until denominators close)

| Slice | n | PER micro % ↓ | SongBench ↑ | MuQ-MuLan ↑ | AllMusicCaps ↑ | Q3O ↑ |
|---|---:|---:|---:|---:|---:|---:|
| Selected 192 (complete rows only) | 49 | 17.152440 | 6.697912 | 0.507800 | 0.428697 | 4.805773 |
| All 384 candidates | 100 | 20.559887 | 6.718826 | 0.508343 | 0.427464 | 4.802246 |
| Chinese prompts (candidates) | 51 | 19.739443 | 6.794292 | 0.520740 | 0.419096 | 4.787450 |
| English prompts (candidates) | 49 | 21.372953 | 6.640279 | 0.495440 | 0.436172 | 4.817645 |
| Chinese prompts (selected) | 25 | 16.654283 | 6.761057 | 0.520263 | 0.413252 | 4.795184 |
| English prompts (selected) | 24 | 17.630868 | 6.632135 | 0.494818 | 0.444786 | 4.816803 |

## Per-metric coverage

| Metric | Candidates n/384 | Selected n/192 |
|---|---:|---:|
| PER | 100/384 | 49/192 |
| SongBench | 100/384 | 49/192 |
| MuQ-MuLan | 100/384 | 49/192 |
| AllMusicCaps | 100/384 | 49/192 |
| Q3O | 100/384 | 49/192 |

## Blockers / explicit claims status

- B generation 100/384 public, local 100; remaining slots PENDING.
- B ASR repeats 400/1536 ({'transformers-rocm-fallback': 400}); native vLLM qualified=False.
- B candidate metric values 500/1920: PER=100/384, SongBench=100/384, MuQ-MuLan=100/384, AllMusicCaps=100/384, Q3O=100/384
- B selected rows 49/192, five-metric complete 49/192, selected values 245/960.
- Numerical lossless thresholds not met; do not claim lossless INT8/fused quant. dequant_rel_l2_max=0.002319579478353262; tolerance_check={"code_agreement_ok": true, "code_max_diff_ok": true, "dequant_rel_l2_ok": false, "edge_scale_rel_diff_ok": true, "gemv_exact_ok": true, "gemv_rel_l2_ok": true, "scale_rel_diff_ok": true}
- B-only public readback verification receipt pending.
- Claims: see `BLOG_CLAIMS.md`; numerical losslessness is **not** claimed unless thresholds pass.
- Recompute from public files only: `python3 analysis/recompute_public_B.py --root <D> --mode PARTIAL|FINAL`.
- Acceptance: `python3 scripts/validate_public_B.py --root <D> --mode PARTIAL|FINAL`.
