# Supplementary Protocol — Execution v1.2 / INT8 B-only

This supplement does not change the frozen generation, model, VAE, evaluator,
selection, or tolerance definitions in Q. It narrows the **execution scope** to
arm B only and fixes persistent mode enforcement.

## Persistent B-only Mode

- Authoritative file: `execution-v1.2/int8-only/campaign_mode.json`
  (copied to the local state root after `env.sh` is sourced).
- Session start/resume scripts source `env.sh`, then explicitly override:
  `YUE2_ARMS=B`,
  `YUE2_SCORE_METRICS=per,songbench,mulan,allmusiccaps,q3o`,
  `YUE2_CAMPAIGN_MODE_FILE=<state>/campaign_mode.json`, then run a fail-closed
  schema check. An inherited or stale `A,B` value cannot re-enable A jobs.
- Positive whitelist assertions are applied to scheduled slots, server/warmup
  arm, generated slot IDs, evaluator inputs and scoring arms. Any non-B arm or
  slot is rejected before GPU work starts.
- `run_wsb_full.py`, `score_and_collect.py`, and the supervisor refuse A/R
  inputs in this mode. Historical A/R files remain immutable on disk.

## Scoring Completion Rule

- Pending work is recomputed as missing `(candidate, metric, evaluator identity)`
  jobs, independently of candidate-count changes. Five metric families are
  requested in every production scoring cycle; missing Q3O is never treated as
  complete.
- Existing valid receipts are reused by exact audio/target/code/config identity.
  Partial valid sub-results are preserved; one metric failure does not erase
  other metrics.
- The primary B-only table must bind each metric to the same winning full audio
  hash; mixing audio versions or ASR backends within the primary table is
  rejected by the B-only validator.

## Public-only Acceptance

- `protocol/wsb_slots_B_384.csv` is the sole expected B roster.
- `generation_runs_B.jsonl`, `candidate_scores_B.csv`, `asr_repeats_B.jsonl`,
  `metric_results_B.jsonl`, `selected_192_B.csv` are B-only public projections.
- `validate_public_B.py` and `analysis/recompute_public_B.py` require no A data.
- FINAL requires exact set equality of 384 B slots, 1,536 ASR repeats, 1,920
  candidate metric values, 192 selected prompts and 960 selected values, plus
  an independent remote clean-checkout verification receipt.
