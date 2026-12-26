# Evidence Index — B-only (`execution-v1.2/int8-only`)

All links are relative to this directory unless noted; public files contain no
audio binaries, lyrics, raw transcripts, phoneme strings, weights, credentials
or private infrastructure paths. Per-candidate audio, raw ASR transcripts and
restricted source lyrics stay in authorized local storage and are bound by
SHA-256 receipts.

## Scope, Protocol and Roster

- [`SCOPE.md`](SCOPE.md) — B-only scope, denominators, reuse/exclusion rules.
- [`SUPPLEMENTARY_PROTOCOL.md`](SUPPLEMENTARY_PROTOCOL.md) — persistent mode and scoring acceptance rules.
- [`campaign_mode.json`](campaign_mode.json) — authoritative B-only mode file.
- [`protocol/wsb_slots_B_384.csv`](protocol/wsb_slots_B_384.csv) — projected 384 B rows in frozen relative order.
- [`protocol/roster_projection.json`](protocol/roster_projection.json) — frozen 768-row source hash + projection hash.

## Live Status and Scoreboards

- [`LIVE_PROGRESS.md`](LIVE_PROGRESS.md) — B-only live coverage/ETA/blockers.
- [`STATUS.json`](STATUS.json) — machine-readable B-only gates and coverage.
- [`SCOREBOARD.md`](SCOREBOARD.md) · [`SCOREBOARD.csv`](SCOREBOARD.csv) — B-only 192 selected / 384 all / language slices.
- [`SUMMARY_B.json`](SUMMARY_B.json) — aggregate summary and blockers.

## Per-candidate and Selection Data

- [`generation_runs_B.jsonl`](generation_runs_B.jsonl) — B-only generation projection (public records from Q).
- [`candidate_scores_B.csv`](candidate_scores_B.csv) — 384 projected B slots, `PENDING` where missing.
- [`selected_192_B.csv`](selected_192_B.csv) — B-only best-of-2 selection from the same winning audio.
- [`metric_results_B.jsonl`](metric_results_B.jsonl) — B-only five-metric results.
- [`asr_repeats_B.jsonl`](asr_repeats_B.jsonl) — B-only four-repeat ASR receipts with backend binding.
- [`formal_config_fingerprints_B.json`](formal_config_fingerprints_B.json) — stable B config fingerprint check.

## Acceleration / Identity / Reproducibility

- [`ACCELERATION_AUDIT.md`](ACCELERATION_AUDIT.md) — item-by-item optimization verdict and evidence links.
- [`runtime_manifest.json`](runtime_manifest.json) — pinned revisions, current-container build/extension identity, CPU/GPU/ROCm/PyTorch, patch hashes.
- [`EFFICIENCY_B.md`](EFFICIENCY_B.md) · [`EFFICIENCY_B.json`](EFFICIENCY_B.json) — measured generation RTF/P50/P95/VRAM and separate evaluator receipt timings.
- [`evidence/isa_current/static_isa.json`](evidence/isa_current/static_isa.json) — current-container extracted gfx1100 object, symbols, DOT4/WMMA counts.
- [`evidence/current/trace_B_summary.json`](evidence/current/trace_B_summary.json) · [`trace_B_identity.json`](evidence/current/trace_B_identity.json) · [`trace_B_gpu_events.jsonl.gz`](evidence/current/trace_B_gpu_events.jsonl.gz) — current rocprofv3 real B HTTP dispatch evidence.
- [`evidence/current/activation_numerics_current.json`](evidence/current/activation_numerics_current.json) — current legacy-VAE activation quantization numeric recheck (FAIL dequant L2 threshold).
- [`evidence/current/forced_replay_R_B_current.json`](evidence/current/forced_replay_R_B_current.json) · [`forced_replay_R_B_current_meta.json`](evidence/current/forced_replay_R_B_current_meta.json) — current R/B trajectory recheck (FAIL frozen thresholds; no A run).
- [`evidence/current/vae_v1_current.json`](evidence/current/vae_v1_current.json) — current legacy VAE V1 bit-exact PCM24 replay.
- [`patches/current-container-sglang-vs-5a105f03.patch`](patches/current-container-sglang-vs-5a105f03.patch) · [`patches/current-container-flash-float-vs-ce4bdb51.patch`](patches/current-container-flash-float-vs-ce4bdb51.patch) — reproducible current-container source deltas (sanitized).
- [`analysis/recomputed_public_B.json`](analysis/recomputed_public_B.json) — independent public-only recomputation output.
- [`PARTIAL_READBACK_RECEIPT.json`](PARTIAL_READBACK_RECEIPT.json) — fixed-commit (`d64e3773…`) GitHub readback and clean-checkout PARTIAL validation/recompute receipt (`passed_final=false`).
- [`REMOTE_VERIFICATION_B.json`](REMOTE_VERIFICATION_B.json) — final fixed-commit GitHub readback and clean-checkout acceptance receipt (only written when FINAL passes; currently PENDING).
- [`FINAL_REPORT_ZH.md`](FINAL_REPORT_ZH.md) — Chinese B-only report with explicit partial-coverage and claim-status limits.

## Historical Q Material (not B-only denominators)

The Q root (`../..`) retains historical two-arm reports and A/R evidence for
traceability only. Links to Q history are explicitly labeled historical; they
do not enter B-only coverage, ETA, final verdict or Blog claims.
