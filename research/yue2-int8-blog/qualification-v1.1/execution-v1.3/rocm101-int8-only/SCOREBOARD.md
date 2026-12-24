# YuE2 INT8 B-only Scoreboard (execution-v1.3/rocm101-int8-only)

Updated: `2026-12-24T14:24:17Z`. **Only arm B**; A/R are historical and excluded. Missing values are `PENDING`, never zero.

## Gates

| Gate | Status |
|---|---|
| GEN_FULL | PARTIAL |
| ASR_FULL | BLOCKED |
| EXTENDED_EVAL | BLOCKED |
| STANDARD_EVAL | BLOCKED |
| NUMERICS | FAIL |
| ACCELERATION_AUDIT | PENDING |
| NATIVE_PER | FAIL |
| REMOTE_VERIFIED | PENDING |
| BLOG_READY | BLOCKED |

## Coverage (formal B denominators)

- Generation: public unique B 4/384; local valid B 4/384; new A jobs 0.
- ASR repeats: 0/1536; backends `{}`; native vLLM qualified: **False**.
- Candidate metric values: 0/1920 — PER 0/384, SongBench 0/384, MuQ-MuLan 0/384, AllMusicCaps 0/384, Q3O 0/384.
- Selected: 0/192 rows; five-metric complete 0/192; selected values 0/960.

## Scores (B only, provisional until denominators close)

| Slice | n | PER micro % ↓ | SongBench ↑ | MuQ-MuLan ↑ | AllMusicCaps ↑ | Q3O ↑ |
|---|---:|---:|---:|---:|---:|---:|
| Selected 192 (complete rows only) | 0 | PENDING | PENDING | PENDING | PENDING | PENDING |
| All 384 candidates | 0 | PENDING | PENDING | PENDING | PENDING | PENDING |
| Chinese prompts (candidates) | 0 | PENDING | PENDING | PENDING | PENDING | PENDING |
| English prompts (candidates) | 0 | PENDING | PENDING | PENDING | PENDING | PENDING |
| Chinese prompts (selected) | 0 | PENDING | PENDING | PENDING | PENDING | PENDING |
| English prompts (selected) | 0 | PENDING | PENDING | PENDING | PENDING | PENDING |

## Per-metric coverage

| Metric | Candidates n/384 | Selected n/192 |
|---|---:|---:|
| PER | 0/384 | 0/192 |
| SongBench | 0/384 | 0/192 |
| MuQ-MuLan | 0/384 | 0/192 |
| AllMusicCaps | 0/384 | 0/192 |
| Q3O | 0/384 | 0/192 |

## Blockers / explicit claims status

- B generation 4/384 public, local 4; remaining slots PENDING.
- B ASR repeats 0/1536 ({}); native vLLM qualified=False.
- B candidate metric values 0/1920: PER=0/384, SongBench=0/384, MuQ-MuLan=0/384, AllMusicCaps=0/384, Q3O=0/384
- B selected rows 0/192, five-metric complete 0/192, selected values 0/960.
- Numerical lossless thresholds not met; do not claim lossless INT8/fused quant. PENDING
- ACCELERATION_AUDIT/runtime_manifest current-container evidence incomplete.
- B-only public readback verification receipt pending.
- Claims: see `BLOG_CLAIMS.md`; numerical losslessness is **not** claimed unless thresholds pass.
- Recompute from public files only: `python3 analysis/recompute_public_B.py --root <D> --mode PARTIAL|FINAL`.
- Acceptance: `python3 scripts/validate_public_B.py --root <D> --mode PARTIAL|FINAL`.
