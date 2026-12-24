# YuE2 INT8 1.2 — Task Book (execution-v1.2)

Scope: complete the frozen WildSongBench (WSB) qualification for
A = BF16 JIT optimized baseline and B = published INT8 H128 + AMD HIP fused
activation quantization, on AMD Radeon PRO W7900D (gfx1100), keeping the
frozen protocol (`protocol/PREREGISTRATION.json`) unchanged.

## Frozen acceptance denominators (no reductions allowed)

| Item | Target |
|---|---:|
| WSB generation (192 prompts × 2 candidates × 2 arms) | 768/768 |
| Matched candidate pairs | 384/384 |
| Native ASR repeats (4 per candidate) | 3072/3072 |
| PER / SongBench / MuQ-MuLan / AllMusicCaps / Q3O | 768/768 each |
| Extended metric values | 3840/3840 |
| Selected A / B | 192/192 each |
| Selected metric values | 1920/1920 |
| Matched selected prompts | 192/192 |

Rules:
- No dataset/prompt/candidate/ASR-repeat reduction, no step/duration shortcut,
  no evaluator substitution, no failure-sample dropping, no seed shopping.
- Missing values stay `PENDING`, never zero-filled.
- Every attempt/failure is logged; per-slot technical retry ≤ 2, then isolate
  and continue; root cause fixed → resume same slot/params/seed.
- Generation must never wait for Q3O download, evaluator rebuild, WMMA studies
  or report writing. Those proceed in parallel.
- Public repo carries numeric evidence, hashes and sanitized status only; no
  lyrics, transcripts, audio binaries, weights, tokens or private host paths.

## Frozen protocol references

- Protocol: `protocol/PREREGISTRATION.json` (SHA-256 pinned)
- Prompt roster: `protocol/wsb_slots.csv` (12 blocks × 64 slots)
- WSB manifest hash `859e5225…`; prompts hash `1b554a82…`; upstream song hash
  `6b590fc4…` (restricted inputs stay outside public Git)
- Model pins: YuE2-3B `8f24312f…`, INT8-H128 delta `039ec60a…`,
  YuE2-Vae `9a63959a…`, YuE2-Vae-legacy `b54118f0…`
- Evaluator bundle `2026.09.09.2` SHA-256 `bd550b36…d1fc4fd` with reviewed
  ROCm patch chain gated in `scripts/rebuild_evaluator_rocm.sh`.

## Execution artifacts

See `EXECUTION_PLAN.md`, `RECOVERY_RUNBOOK.md`, `DELIVERY_INDEX.md` and the
live files `../LIVE_PROGRESS.md`, `../CAMPAIGN_STATE.json`,
`../FAILURE_LEDGER.jsonl`, `../RECOVERY_LOG.md`.
