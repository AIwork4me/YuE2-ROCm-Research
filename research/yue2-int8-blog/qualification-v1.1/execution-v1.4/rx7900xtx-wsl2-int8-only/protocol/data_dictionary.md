# Data dictionary

All public records use anonymous identifiers and numeric values/hashes only.
Forbidden in public files: lyrics, generation prompts, ASR transcript text,
phoneme sequences, audio paths, restricted audio bytes.

## Plan and protocol

- `protocol/PREREGISTRATION.json`: frozen protocol; `mechanism_specs` (31
  specs), `variants` (A/R/B env), `wsb_generation`, `evaluation`,
  `inclusion_rules`.
- `protocol/mechanism_slots.csv`: 93 rows; columns ordinal, arm, spec_id,
  group, prompt_file, language, seed, ode_steps, abc_max_tokens,
  semantic_max_tokens, order_tag (AB/BA).
- `protocol/wsb_slots.csv`: 768 rows; columns ordinal, block(1–12), arm(A/B),
  prompt_index(0–191), candidate_index(0/1), seed, pair_id, slot_id. Plan has
  no execution/success semantics.
- `protocol/prompts/`: pinned prompt inputs used by mechanism specs;
  `upstream_song.json` sha `6b590fc4...`.

## Generation evidence (`evidence/generation/`)

- `slots.csv`: one row per planned slot with current state, run identity,
  audio hash, timing and artifact hashes.
- `attempts.jsonl`: every HTTP attempt including failures, retries,
  quarantines, exit/OOM/timeout class; append-only.
- `runs.jsonl`: formal accepted runs (one per valid slot) with response
  timings, stage times, peak VRAM, audio properties, server identity digest,
  stop reasons (ABC/semantic EOS vs cap), content token counts and artifact
  checksums.
- `shard_receipts.jsonl`: atomic shard completion receipts.
- `identity_<arm>.json`: server-reported identity for each independent server
  process (hashes of base/delta/VAE weights, runtime source digest, dispatch
  mode, extension symbols, env profile); no host paths in public projection.

## Scoring evidence (`evidence/scoring/`)

- `asr_repeats.jsonl`: target 3,072 lines (768 candidates × 4 repeats).
  Required fields: arm, prompt_index, candidate_index, seed, audio_sha256,
  evaluator_id, repeat_index, status, finish_reason, eos, generated_tokens,
  valid_tokens, edits, reference_phonemes, hyp_phonemes, per, empty,
  truncated, error_class. No transcript/phoneme text.
- `candidate_scores.csv`: 768 rows. Columns: arm, prompt_index,
  candidate_index, seed, slot_id, audio_sha256, audio_seconds, asr_best_repeat,
  asr_edits, asr_ref_phonemes, asr_hyp_phonemes, per, songbench, mulan,
  allmusiccaps, q3o, selected, selection_id, evaluator_id, config_id, status,
  missing_reason.
- `metric_results.jsonl`: target 3,840 lines (768 × 5 metrics), one line per
  candidate-metric; fields: arm, prompt_index, candidate_index, slot_id,
  audio_sha256, metric, value, unit, numerator, denominator, sub_scores,
  status, evaluator_id, config_id, attempt, content_identity.
- `selected_192_A.csv`, `selected_192_B.csv`: 192 rows each; candidate 0/1
  PER tuples, winner, selection tuple, selection_id, five metric values.
- `coverage.csv`: planned/completed/missing/selected/missing_reason per arm
  and metric.
- `failures.jsonl`: failure/retry records with classification and evaluator
  identity; never silently dropped.

## Kernel / VAE / performance (`evidence/kernel/`, `evidence/vae/`, `evidence/performance/`)

- Kernel: request id, stage timeline, profiler source (torch.profiler /
  rocprofv3), correlation id, kernel symbol, launch count, duration, stream
  alias; GPU busy time computed as union of intervals; raw line/filter/export/
  summary reconciliation counts.
- VAE: candidate (V0/V1/V2), VAE sha, latent id, frames, cold/steady timings,
  decode/D2H/write/peak VRAM; waveform comparison metrics (NRMSE, SNR, max
  error, STFT multires), PCM24 hashes and paired evaluator deltas.
- Performance: per-slot client/server/stage timing, VRAM board and torch
  peaks, RTF, warmups, retries, order tags; scoring throughput before/after.

## Public shards (`evidence/shards/`)

Immutable JSONL/CSV fragments with SHA-256 manifest; each uploaded shard must
contain new candidate-level numeric results or verifiable progress evidence.
The full CSV/JSONL tables are deterministically reconstructed from shards.
