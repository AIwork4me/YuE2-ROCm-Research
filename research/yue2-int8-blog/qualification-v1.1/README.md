# YuE2 INT8 1.1 — AMD Blog Scientific Qualification (W7900D)

Root: `research/yue2-int8-blog/qualification-v1.1/` (Q). This is the
pre-registered qualification of the YuE2 BF16 / published INT8 H128 / fused
INT8 stack on one AMD Radeon PRO W7900D (gfx1100, 48 GB, ROCm 10.1.0,
PyTorch 2.14.0+rocm10.1.0).

**Current stage:** pre-registration and PR #55 critical fixes committed;
formal experiments and full-scale WildSongBench generation/scoring are being
executed. See [`STATUS.json`](STATUS.json) for live coverage and ETA.

## Direct entry points

| What | Link |
|---|---|
| Live status, coverage, failures, ETA | [`STATUS.json`](STATUS.json) |
| One-page scoreboard | [`SCOREBOARD.md`](SCOREBOARD.md) · [`SCOREBOARD.csv`](SCOREBOARD.csv) |
| Frozen protocol and matrices | [`protocol/PREREGISTRATION.json`](protocol/PREREGISTRATION.json) · [`PREREGISTRATION.md`](PREREGISTRATION.md) |
| 93-slot mechanism roster | [`protocol/mechanism_slots.csv`](protocol/mechanism_slots.csv) |
| 768-slot WildSongBench roster | [`protocol/wsb_slots.csv`](protocol/wsb_slots.csv) |
| Data dictionary / inclusion rules | [`protocol/data_dictionary.md`](protocol/data_dictionary.md) · [`protocol/inclusion_failure_rules.md`](protocol/inclusion_failure_rules.md) |
| Environment and storage | [`environment/environment.json`](environment/environment.json) |
| Candidate scores (768 rows) | [`evidence/scoring/candidate_scores.csv`](evidence/scoring/candidate_scores.csv) |
| ASR repeats (3,072 rows) | [`evidence/scoring/asr_repeats.jsonl`](evidence/scoring/asr_repeats.jsonl) |
| Metric results (3,840 rows) | [`evidence/scoring/metric_results.jsonl`](evidence/scoring/metric_results.jsonl) |
| Standard selection A/B | [`evidence/scoring/selected_192_A.csv`](evidence/scoring/selected_192_A.csv) · [`evidence/scoring/selected_192_B.csv`](evidence/scoring/selected_192_B.csv) |
| Coverage / failures | [`evidence/scoring/coverage.csv`](evidence/scoring/coverage.csv) · [`evidence/scoring/failures.jsonl`](evidence/scoring/failures.jsonl) |
| Kernel mechanism evidence | [`evidence/kernel/`](evidence/kernel/) |
| VAE optimization evidence | [`evidence/vae/`](evidence/vae/) |
| Performance evidence | [`evidence/performance/`](evidence/performance/) |
| Incremental immutable shards | [`evidence/shards/`](evidence/shards/) |
| Analysis and reports | [`analysis/`](analysis/) · [`blog/`](blog/) |

## Live partial mechanism results (provisional, from pushed ledger)

Completed groups (each 10 repeats, same upstream prompt/seed, default VAE, ABC128/semantic 1024; repeats are run-to-run not independent lyrics):

| Group | A BF16 median | R INT8-Python median | B INT8-fused median | A/R | R/B | A/B |
|---|---:|---:|---:|---:|---:|---:|
| Main ODE32 | 28.01 s | 31.17 s | 25.60 s | 0.899× | 1.218× | 1.094× |
| Aux ODE2 | 21.69 s | 24.88 s | 19.31 s | 0.872× | 1.289× | 1.124× |

Full rows and all groups: [`evidence/performance/mechanism_runs.jsonl`](evidence/performance/mechanism_runs.jsonl) ·
[`mechanism_summary.json`](evidence/performance/mechanism_summary.json) ·
[`mechanism_pairs.csv`](evidence/performance/mechanism_pairs.csv).
Formal mechanism coverage at this commit: 60/93 slots (main + aux groups
complete; length/natural groups continuing). The historical 1.277× is
superseded by this frozen measurement (aux R/B 1.289×, main R/B 1.218×) and
will be discussed with its changed context.

## Scope and non-negotiables

- Mechanism/perf: 31 specs × arms A (BF16), R (published INT8 delta + author
  Python activation quantization), B (same delta + fused HIP activation
  quantization) = **93 formal slots**, with warmups/diagnostics/failures
  logged separately.
- WildSongBench: 192 inputs × 2 candidates × 2 arms A/B = **768 fresh formal
  candidates** (384 pairs), legacy VAE, frozen seeds and official budgets.
- Evaluation: 4 real ASR repeats per candidate (**3,072** records), independent
  best-of-2 selection per arm (192 + 192), five metrics across selected
  (**1,920**) and all candidates (**3,840** extended results).
- No sample filtering by quality/score/length/latency. Early EOS and caps are
  retained and reported separately.
- Public repo contains only numeric results, hashes, code and redacted
  configuration; no lyrics, transcripts, phoneme sequences, weights or audio.
- Historical PR #55 62-request data and ablations remain as historical
  exploration only. The old 1.277× result is marked **pending re-verification**
  until replaced by this qualification's frozen evidence.
- W7900D is reported as W7900D, never abbreviated as W7900.

## PR #55 critical fixes landed before formal runs

1. `SGLANG_YUE2_INT8_FUSED_QUANT=0/1` now selects and freezes one dispatch
   before graph capture; disabled mode never warms/launches fused symbols;
   enabled mode fails closed if the compiled extension lacks
   `quantize_act_h128`; extension build names are source/contract-versioned;
   activation cache is invalidated on mode change.
2. HIP and Python activation scales share `max(amax, 1e-8) / 127`.
3. Server VAE writes explicit FLOAT WAV; WSB finalizer clamps native FP32 and
   emits true PCM24 FLAC (no PCM16 intermediate); server reports decode vs
   write timing and real per-process identity (base/delta/VAE hashes, runtime
   source digest, dispatch state, extension symbols).
4. Public environment/NFS/archive evidence and the archive manifest tool no
   longer publish mount lines, private DNS/IP/PVC, hostnames or internal
   absolute paths; old public JSON was retrospectively redacted with numeric
   fields preserved. Historical Git blobs require owner-level history risk
   handling (documented in [`protocol/redaction_change_log.md`](protocol/redaction_change_log.md)).
5. Historical hard-coded model revisions, `quantization: none` finalizer and
   cross-arm score substitution are not reused; Q has independent identity,
   scoring, selection and evidence pipelines.
