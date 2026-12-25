# YuE2 INT8 B-only Scoreboard (execution-v1.3/rocm101-int8-only)

Updated: `2026-12-25T15:06:28Z`. **Only arm B**; A/R are historical and excluded. Missing values are `PENDING`, never zero.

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

- Generation: public unique B 196/384; local valid B 196/384; new A jobs 0.
- ASR repeats: 784/1536; backends `{'transformers-rocm-fallback': 784}`; native vLLM qualified: **False**.
- Candidate metric values: 980/1920 — PER 196/384, SongBench 196/384, MuQ-MuLan 196/384, AllMusicCaps 196/384, Q3O 196/384.
- Selected: 97/192 rows; five-metric complete 97/192; selected values 485/960.

## Scores (B only, provisional until denominators close)

| Slice | n | PER micro % ↓ | SongBench ↑ | MuQ-MuLan ↑ | AllMusicCaps ↑ | Q3O ↑ |
|---|---:|---:|---:|---:|---:|---:|
| Selected 192 (complete rows only) | 97 | 17.254861 | 6.696265 | 0.508647 | 0.423434 | 4.761693 |
| All 384 candidates | 196 | 34.527746 | 6.693735 | 0.506187 | 0.420802 | 4.752787 |
| Chinese prompts (candidates) | 94 | 19.392977 | 6.737901 | 0.518480 | 0.410826 | 4.743899 |
| English prompts (candidates) | 102 | 47.758266 | 6.653032 | 0.494858 | 0.429996 | 4.760979 |
| Chinese prompts (selected) | 47 | 15.555981 | 6.734829 | 0.522751 | 0.407089 | 4.771347 |
| English prompts (selected) | 50 | 18.779943 | 6.660016 | 0.495390 | 0.438798 | 4.752618 |

## Per-metric coverage

| Metric | Candidates n/384 | Selected n/192 |
|---|---:|---:|
| PER | 196/384 | 97/192 |
| SongBench | 196/384 | 97/192 |
| MuQ-MuLan | 196/384 | 97/192 |
| AllMusicCaps | 196/384 | 97/192 |
| Q3O | 196/384 | 97/192 |

## Blockers / explicit claims status

- B generation 196/384 public, local 196; remaining slots PENDING.
- B ASR repeats 784/1536 ({'transformers-rocm-fallback': 784}); native vLLM qualified=False.
- B candidate metric values 980/1920: PER=196/384, SongBench=196/384, MuQ-MuLan=196/384, AllMusicCaps=196/384, Q3O=196/384
- B selected rows 97/192, five-metric complete 97/192, selected values 485/960.
- Numerical lossless thresholds not met; do not claim lossless INT8/fused quant. dequant_rel_l2_max=0.002319579478353262; tolerance_check={"code_agreement_ok": true, "code_max_diff_ok": true, "dequant_rel_l2_ok": false, "edge_scale_rel_diff_ok": true, "gemv_exact_ok": true, "gemv_rel_l2_ok": true, "scale_rel_diff_ok": true}
- B-only public readback verification receipt pending.
- Claims: see `BLOG_CLAIMS.md`; numerical losslessness is **not** claimed unless thresholds pass.
- Recompute from public files only: `python3 analysis/recompute_public_B.py --root <D> --mode PARTIAL|FINAL`.
- Acceptance: `python3 scripts/validate_public_B.py --root <D> --mode PARTIAL|FINAL`.
