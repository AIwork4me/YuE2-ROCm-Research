# YuE2 INT8 B-only Scoreboard (execution-v1.3/rocm101-int8-only)

Updated: `2026-12-24T20:16:59Z`. **Only arm B**; A/R are historical and excluded. Missing values are `PENDING`, never zero.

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
- ASR repeats: 176/1536; backends `{'transformers-rocm-fallback': 176}`; native vLLM qualified: **False**.
- Candidate metric values: 220/1920 — PER 44/384, SongBench 44/384, MuQ-MuLan 44/384, AllMusicCaps 44/384, Q3O 44/384.
- Selected: 21/192 rows; five-metric complete 21/192; selected values 105/960.

## Scores (B only, provisional until denominators close)

| Slice | n | PER micro % ↓ | SongBench ↑ | MuQ-MuLan ↑ | AllMusicCaps ↑ | Q3O ↑ |
|---|---:|---:|---:|---:|---:|---:|
| Selected 192 (complete rows only) | 21 | 18.247263 | 6.690270 | 0.491321 | 0.423768 | 4.838616 |
| All 384 candidates | 44 | 22.013082 | 6.753283 | 0.485685 | 0.408113 | 4.835805 |
| Chinese prompts (candidates) | 27 | 22.155501 | 6.842317 | 0.497414 | 0.418698 | 4.801449 |
| English prompts (candidates) | 17 | 21.762760 | 6.611875 | 0.467057 | 0.391301 | 4.890370 |
| Chinese prompts (selected) | 13 | 18.944822 | 6.792936 | 0.499820 | 0.418622 | 4.788816 |
| English prompts (selected) | 8 | 17.010394 | 6.523439 | 0.477510 | 0.432131 | 4.919540 |

## Per-metric coverage

| Metric | Candidates n/384 | Selected n/192 |
|---|---:|---:|
| PER | 44/384 | 21/192 |
| SongBench | 44/384 | 21/192 |
| MuQ-MuLan | 44/384 | 21/192 |
| AllMusicCaps | 44/384 | 21/192 |
| Q3O | 44/384 | 21/192 |

## Blockers / explicit claims status

- B generation 52/384 public, local 52; remaining slots PENDING.
- B ASR repeats 176/1536 ({'transformers-rocm-fallback': 176}); native vLLM qualified=False.
- B candidate metric values 220/1920: PER=44/384, SongBench=44/384, MuQ-MuLan=44/384, AllMusicCaps=44/384, Q3O=44/384
- B selected rows 21/192, five-metric complete 21/192, selected values 105/960.
- Numerical lossless thresholds not met; do not claim lossless INT8/fused quant. dequant_rel_l2_max=0.002319579478353262; tolerance_check={"code_agreement_ok": true, "code_max_diff_ok": true, "dequant_rel_l2_ok": false, "edge_scale_rel_diff_ok": true, "gemv_exact_ok": true, "gemv_rel_l2_ok": true, "scale_rel_diff_ok": true}
- B-only public readback verification receipt pending.
- Claims: see `BLOG_CLAIMS.md`; numerical losslessness is **not** claimed unless thresholds pass.
- Recompute from public files only: `python3 analysis/recompute_public_B.py --root <D> --mode PARTIAL|FINAL`.
- Acceptance: `python3 scripts/validate_public_B.py --root <D> --mode PARTIAL|FINAL`.
