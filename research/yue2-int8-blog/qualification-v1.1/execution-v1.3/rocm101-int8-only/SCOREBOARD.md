# YuE2 INT8 B-only Scoreboard (execution-v1.3/rocm101-int8-only)

Updated: `2026-12-25T11:11:45Z`. **Only arm B**; A/R are historical and excluded. Missing values are `PENDING`, never zero.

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

- Generation: public unique B 172/384; local valid B 172/384; new A jobs 0.
- ASR repeats: 688/1536; backends `{'transformers-rocm-fallback': 688}`; native vLLM qualified: **False**.
- Candidate metric values: 860/1920 — PER 172/384, SongBench 172/384, MuQ-MuLan 172/384, AllMusicCaps 172/384, Q3O 172/384.
- Selected: 85/192 rows; five-metric complete 85/192; selected values 425/960.

## Scores (B only, provisional until denominators close)

| Slice | n | PER micro % ↓ | SongBench ↑ | MuQ-MuLan ↑ | AllMusicCaps ↑ | Q3O ↑ |
|---|---:|---:|---:|---:|---:|---:|
| Selected 192 (complete rows only) | 85 | 16.645327 | 6.693104 | 0.506528 | 0.430892 | 4.771382 |
| All 384 candidates | 172 | 30.243917 | 6.695467 | 0.506681 | 0.427118 | 4.761994 |
| Chinese prompts (candidates) | 85 | 19.725644 | 6.740407 | 0.519317 | 0.404199 | 4.743449 |
| English prompts (candidates) | 87 | 39.908257 | 6.651561 | 0.494335 | 0.449511 | 4.780113 |
| Chinese prompts (selected) | 42 | 15.920445 | 6.738105 | 0.522936 | 0.399883 | 4.766348 |
| English prompts (selected) | 43 | 17.306050 | 6.649150 | 0.490502 | 0.461179 | 4.776300 |

## Per-metric coverage

| Metric | Candidates n/384 | Selected n/192 |
|---|---:|---:|
| PER | 172/384 | 85/192 |
| SongBench | 172/384 | 85/192 |
| MuQ-MuLan | 172/384 | 85/192 |
| AllMusicCaps | 172/384 | 85/192 |
| Q3O | 172/384 | 85/192 |

## Blockers / explicit claims status

- B generation 172/384 public, local 172; remaining slots PENDING.
- B ASR repeats 688/1536 ({'transformers-rocm-fallback': 688}); native vLLM qualified=False.
- B candidate metric values 860/1920: PER=172/384, SongBench=172/384, MuQ-MuLan=172/384, AllMusicCaps=172/384, Q3O=172/384
- B selected rows 85/192, five-metric complete 85/192, selected values 425/960.
- Numerical lossless thresholds not met; do not claim lossless INT8/fused quant. dequant_rel_l2_max=0.002319579478353262; tolerance_check={"code_agreement_ok": true, "code_max_diff_ok": true, "dequant_rel_l2_ok": false, "edge_scale_rel_diff_ok": true, "gemv_exact_ok": true, "gemv_rel_l2_ok": true, "scale_rel_diff_ok": true}
- B-only public readback verification receipt pending.
- Claims: see `BLOG_CLAIMS.md`; numerical losslessness is **not** claimed unless thresholds pass.
- Recompute from public files only: `python3 analysis/recompute_public_B.py --root <D> --mode PARTIAL|FINAL`.
- Acceptance: `python3 scripts/validate_public_B.py --root <D> --mode PARTIAL|FINAL`.
