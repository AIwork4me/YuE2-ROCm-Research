# YuE2 INT8 B-only Scoreboard (execution-v1.3/rocm101-int8-only)

Updated: `2026-12-25T23:12:28Z`. **Only arm B**; A/R are historical and excluded. Missing values are `PENDING`, never zero.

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

- Generation: public unique B 260/384; local valid B 260/384; new A jobs 0.
- ASR repeats: 1040/1536; backends `{'transformers-rocm-fallback': 1040}`; native vLLM qualified: **False**.
- Candidate metric values: 1300/1920 — PER 260/384, SongBench 260/384, MuQ-MuLan 260/384, AllMusicCaps 260/384, Q3O 260/384.
- Selected: 129/192 rows; five-metric complete 129/192; selected values 645/960.

## Scores (B only, provisional until denominators close)

| Slice | n | PER micro % ↓ | SongBench ↑ | MuQ-MuLan ↑ | AllMusicCaps ↑ | Q3O ↑ |
|---|---:|---:|---:|---:|---:|---:|
| Selected 192 (complete rows only) | 129 | 17.574633 | 6.720803 | 0.500262 | 0.415061 | 4.681795 |
| All 384 candidates | 260 | 31.045858 | 6.719557 | 0.497948 | 0.409152 | 4.689664 |
| Chinese prompts (candidates) | 126 | 20.184883 | 6.765347 | 0.510973 | 0.397597 | 4.656702 |
| English prompts (candidates) | 134 | 40.601970 | 6.676500 | 0.485700 | 0.420017 | 4.720658 |
| Chinese prompts (selected) | 63 | 16.420838 | 6.759417 | 0.516451 | 0.396889 | 4.677839 |
| English prompts (selected) | 66 | 18.599797 | 6.683945 | 0.484808 | 0.432406 | 4.685572 |

## Per-metric coverage

| Metric | Candidates n/384 | Selected n/192 |
|---|---:|---:|
| PER | 260/384 | 129/192 |
| SongBench | 260/384 | 129/192 |
| MuQ-MuLan | 260/384 | 129/192 |
| AllMusicCaps | 260/384 | 129/192 |
| Q3O | 260/384 | 129/192 |

## Blockers / explicit claims status

- B generation 260/384 public, local 260; remaining slots PENDING.
- B ASR repeats 1040/1536 ({'transformers-rocm-fallback': 1040}); native vLLM qualified=False.
- B candidate metric values 1300/1920: PER=260/384, SongBench=260/384, MuQ-MuLan=260/384, AllMusicCaps=260/384, Q3O=260/384
- B selected rows 129/192, five-metric complete 129/192, selected values 645/960.
- Numerical lossless thresholds not met; do not claim lossless INT8/fused quant. dequant_rel_l2_max=0.002319579478353262; tolerance_check={"code_agreement_ok": true, "code_max_diff_ok": true, "dequant_rel_l2_ok": false, "edge_scale_rel_diff_ok": true, "gemv_exact_ok": true, "gemv_rel_l2_ok": true, "scale_rel_diff_ok": true}
- B-only public readback verification receipt pending.
- Claims: see `BLOG_CLAIMS.md`; numerical losslessness is **not** claimed unless thresholds pass.
- Recompute from public files only: `python3 analysis/recompute_public_B.py --root <D> --mode PARTIAL|FINAL`.
- Acceptance: `python3 scripts/validate_public_B.py --root <D> --mode PARTIAL|FINAL`.
