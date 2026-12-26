# Execution Plan (execution-v1.2)

## Top-level loop

`scripts/full_campaign_supervisor.py` runs continuously under a single-instance
`flock` lock and a physical-GPU mutex (one YuE2 server at a time). Each cycle:

1. Read persistent ledgers; detect completed candidates from both
   `candidates/{A,B}/<slot>/{result.json,public_record.json}` and
   `ledger/completed.jsonl` (crash-window reconciliation; no double counting).
2. Pick the next bounded batch (default 8 slots) of missing slots from
   `protocol/wsb_slots.csv`, preferring never-published slots first, then
   regenerating previously public slots whose local audio was not preserved
   (same parameters/seed; disclosed in `RECOVERY_LOG.md`).
3. Run `scripts/run_wsb_full.py --slot-list-file <batch>`: it starts the arm
   server, validates live identity, performs one warmup, generates with the
   frozen ODE32/ABC4096/SEM9000/legacy-VAE protocol, finalizes PCM24 FLAC,
   writes `public_record.json`, atomically promotes the candidate, appends the
   durable ledger and publish requests.
4. Publish to GitHub: `scripts/publisher.py` drains all unpublished records
   (immutable shards of ≤16 rows, local-minus-remote set difference must be
   empty), pushes, reads back the remote bytes by fixed commit SHA and verifies
   SHA-256 + row counts + unique slot keys.
5. Incremental scoring runs after batches only when the frozen evaluator
   virtualenvs/assets are ready, so Q3O/vLLM/asset work never blocks GPU
   generation. Evaluator per-candidate score reuse is hash-gated.
6. Refresh `LIVE_PROGRESS.md`, `CAMPAIGN_STATE.json` and runtime heartbeat
   every ~10 s; the heartbeat thread continues during long generations.

## Generation protocol (unchanged)

- A: BF16 YuE2-3B, JIT GEMV, Flash Float sampler, DeepSelect/fast-topk
  sampler path, fast NAR, context 24576, ODE32 midpoint, cot=full, CFG=1,
  ABC max 4096, semantic max 9000, VAE YuE2-Vae-legacy core 1024/halo 16.
- B: same + INT8 H128 delta, scope=all, LM head BF16, keep-BF16
  `*.v,17.down,9.down,16.down`, fused HIP `quantize_act_h128` kernel.
- 192 prompts × 2 candidates × 2 arms = 768 slots, seeds per frozen plan.
- Two attempts max per slot per run; failures recorded; batch-level watchdog
  (default 8 h) kills hung process groups; repeated no-progress failures
  quarantine the offending first slot after 3 batch attempts and continue.

## Storage strategy

- High priority (Git-tracked + local): ledgers, candidate identity/hash
  records, configuration hashes, scoring tables, recovery state.
- Medium priority: FLAC candidates + evaluation inputs/adapters (local overlay
  volume; resumable).
- Low priority: re-downloadable model caches, compiled extension caches,
  temporary files. Model downloads are resumable (chunked ranges + SHA-256).
- Host-specific paths come from `YUE2_QUAL_STATE/env.sh`; public files never
  contain them.

## Stage acceptance

`CAMPAIGN_EXECUTION`, `GEN_FULL`, `STANDARD_EVAL`, `EXTENDED_EVAL`,
`NUMERICS`, `QUALITY_NONINFERIORITY`, `PERFORMANCE`, `REMOTE_VERIFIED`,
`BLOG_READY` are judged separately; research completion and scientific
non-inferiority verdict are independent.


## Active focus override (execution-v1.2-R3, 2026-12-24)

`YUE2_ARMS=B` selects INT8 arm B only for generation batches and automatic
scoring. BF16 baseline A generation is paused; all existing A evidence remains
immutable and published. Live counts report both focus-arm coverage (B/384)
and unique public evidence across both arms.
