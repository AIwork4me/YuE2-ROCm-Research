# YuE2 INT8 B-only Scoreboard (execution-v1.3/rocm101-int8-only)

Updated: `2026-12-26T00:14:20Z`. **Only arm B**; A/R are historical and excluded. Missing values are `PENDING`, never zero.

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

- Generation: public unique B 268/384; local valid B 268/384; new A jobs 0.
- ASR repeats: 1072/1536; backends `{'transformers-rocm-fallback': 1072}`; native vLLM qualified: **False**.
- Candidate metric values: 1340/1920 — PER 268/384, SongBench 268/384, MuQ-MuLan 268/384, AllMusicCaps 268/384, Q3O 268/384.
- Selected: 133/192 rows; five-metric complete 133/192; selected values 665/960.

## Scores (B only, provisional until denominators close)

| Slice | n | PER micro % ↓ | SongBench ↑ | MuQ-MuLan ↑ | AllMusicCaps ↑ | Q3O ↑ |
|---|---:|---:|---:|---:|---:|---:|
| Selected 192 (complete rows only) | 133 | 17.465517 | 6.721770 | 0.501690 | 0.417972 | 4.687163 |
| All 384 candidates | 268 | 30.802460 | 6.719259 | 0.498281 | 0.412026 | 4.698020 |
| Chinese prompts (candidates) | 130 | 20.264453 | 6.763054 | 0.510680 | 0.399635 | 4.666204 |
| English prompts (candidates) | 138 | 39.989623 | 6.678003 | 0.486601 | 0.423699 | 4.727992 |
| Chinese prompts (selected) | 65 | 16.430584 | 6.762135 | 0.515723 | 0.398322 | 4.685630 |
| English prompts (selected) | 68 | 18.384789 | 6.683185 | 0.488276 | 0.436755 | 4.688628 |

## Per-metric coverage

| Metric | Candidates n/384 | Selected n/192 |
|---|---:|---:|
| PER | 268/384 | 133/192 |
| SongBench | 268/384 | 133/192 |
| MuQ-MuLan | 268/384 | 133/192 |
| AllMusicCaps | 268/384 | 133/192 |
| Q3O | 268/384 | 133/192 |

## Blockers / explicit claims status

- B generation 268/384 public, local 268; remaining slots PENDING.
- B ASR repeats 1072/1536 ({'transformers-rocm-fallback': 1072}); native vLLM qualified=False.
- B candidate metric values 1340/1920: PER=268/384, SongBench=268/384, MuQ-MuLan=268/384, AllMusicCaps=268/384, Q3O=268/384
- B selected rows 133/192, five-metric complete 133/192, selected values 665/960.
- Numerical lossless thresholds not met; do not claim lossless INT8/fused quant. dequant_rel_l2_max=0.002319579478353262; tolerance_check={"code_agreement_ok": true, "code_max_diff_ok": true, "dequant_rel_l2_ok": false, "edge_scale_rel_diff_ok": true, "gemv_exact_ok": true, "gemv_rel_l2_ok": true, "scale_rel_diff_ok": true}
- B-only public readback verification receipt pending.
- Claims: see `BLOG_CLAIMS.md`; numerical losslessness is **not** claimed unless thresholds pass.
- Recompute from public files only: `python3 analysis/recompute_public_B.py --root <D> --mode PARTIAL|FINAL`.
- Acceptance: `python3 scripts/validate_public_B.py --root <D> --mode PARTIAL|FINAL`.
