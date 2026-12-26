# YuE2 INT8 1.2 — AMD Blog Scientific Qualification (W7900D)

> **ACTIVE B-ONLY CAMPAIGN (`execution-v1.2/int8-only`)** — only arm **B**
> (YuE2-3B + published INT8 H128 delta + fused HIP activation quantization) is
> generated/scored; **new A/R jobs = 0**. Frozen B roster: 384 slots; ASR
> 1,536 repeats; candidate metric values 1,920; selected 192 / 960 values.
> Entry points:
> [`SCOPE.md`](execution-v1.2/int8-only/SCOPE.md) ·
> [`LIVE_PROGRESS.md`](execution-v1.2/int8-only/LIVE_PROGRESS.md) ·
> [`STATUS.json`](execution-v1.2/int8-only/STATUS.json) ·
> [`SCOREBOARD.md`](execution-v1.2/int8-only/SCOREBOARD.md) ·
> [`candidate_scores_B.csv`](execution-v1.2/int8-only/candidate_scores_B.csv) ·
> [`selected_192_B.csv`](execution-v1.2/int8-only/selected_192_B.csv) ·
> [`BLOG_CLAIMS.md`](execution-v1.2/int8-only/BLOG_CLAIMS.md) ·
> [`ACCELERATION_AUDIT.md`](execution-v1.2/int8-only/ACCELERATION_AUDIT.md) ·
> [`EVIDENCE_INDEX.md`](execution-v1.2/int8-only/EVIDENCE_INDEX.md).
> Public-only B acceptance: `python3 scripts/validate_public_B.py --mode PARTIAL|FINAL`.
>
> **Historical two-arm material below** is retained for traceability only. It
> does not enter B-only denominators, ETA, final verdict or Blog claims.

Root: `research/yue2-int8-blog/qualification-v1.1/` (Q). Hardware:
**AMD Radeon PRO W7900D** (gfx1100, 48 GB). The frozen protocol/report numbers
below refer to the original ROCm 10.1 / PyTorch 2.14 qualification host; the
execution-v1.2 resume host runs ROCm 7.2.4 / PyTorch 2.10.0 with disclosed
platform adaptations in [`RECOVERY_LOG.md`](RECOVERY_LOG.md). ROCm internal
comparison only; no NVIDIA/CUDA equivalence claimed. Branch
`validation/yue2-int8-blog-w7900`, Draft PR #55.

**Historical two-arm note:** earlier two-arm Q reports below are frozen history;
the active B-only campaign is under `execution-v1.2/int8-only/` and overrides
all progress/ETA/verdict views. Missing scores are `PENDING`, never zero.

## Historical two-arm Q coverage and scores (not B-only denominators)

| Area | Completed / planned | Key numbers (latest verified state) |
|---|---|---|
| Mechanism A/R/B formal slots | 93/93 | Main ODE32 medians A/R/B: 28.01 / 31.17 / 25.60 s; R/B 1.218× |
| WSB generation A/B (unique public) | 12/768 | A 8/384, B 4/384, pairs 4/384; 10 historical public slots retained + 2 newly generated additional slots (A_p175_c0/c1); supervisor continues missing slots |
| ASR repeats (4/candidate) | 48/3072 | all completed repeats EOS/non-truncated flags recorded; see asr_repeats.jsonl |
| Candidate scores (4 metrics) | 12/768 | PER, SongBench, MuQ-MuLan, AllMusicCaps complete for all 12 public candidates |
| Q3O full-audio scores | 2/768 | 2 newly scored candidates complete (full audio 259.92s/248.12s, no truncation, 0 invalid); 10 historical candidates pending |
| Metric results (extended) | 50/3840 | Q3O 2 complete; missing=PENDING |
| Selected per arm | A 4/192 · B 2/192 | provisional best-of-2 per arm; selection_id frozen per merged public set |
| Kernel attribution | A/R/B complete | INT8 GEMV A=0, R=16500, B=16500; fused quant A=0, R=0, B=10900 |
| VAE optimization | V0/V1/V2 complete | V1 selected for default and legacy VAE; V0 anchor + parity disclosed |

Gates: `{"GEN_FULL": "PARTIAL", "STANDARD_EVAL": "PARTIAL", "EXTENDED_EVAL": "PARTIAL", "KERNEL_ATTRIBUTION": "PASS", "REMOTE_VERIFIED": "PASS", "BLOG_READY": "BLOCKED", "NUMERICS": "FAIL"}`.

## Direct entry points

| What | Link |
|---|---|
| One-page scoreboard | [`SCOREBOARD.md`](SCOREBOARD.md) · [`SCOREBOARD.csv`](SCOREBOARD.csv) |
| Live status/coverage/gates | [`LIVE_PROGRESS.md`](LIVE_PROGRESS.md) · [`CAMPAIGN_STATE.json`](CAMPAIGN_STATE.json) · [`STATUS.json`](STATUS.json) |
| Failure/recovery ledgers | [`FAILURE_LEDGER.jsonl`](FAILURE_LEDGER.jsonl) · [`RECOVERY_LOG.md`](RECOVERY_LOG.md) · [`execution-v1.2/`](execution-v1.2/) |
| Chinese report / English brief | [`FINAL_REPORT_ZH.md`](FINAL_REPORT_ZH.md) · [`blog/TECHNICAL_BRIEF_EN.md`](blog/TECHNICAL_BRIEF_EN.md) |
| Claims / citations / verdict | [`blog/CLAIMS.csv`](blog/CLAIMS.csv) · [`blog/CITATIONS.md`](blog/CITATIONS.md) · [`FINAL_VERDICT.json`](FINAL_VERDICT.json) |
| Protocol and matrices | [`protocol/PREREGISTRATION.json`](protocol/PREREGISTRATION.json) · [`protocol/wsb_slots.csv`](protocol/wsb_slots.csv) · [`protocol/mechanism_slots.csv`](protocol/mechanism_slots.csv) |
| Candidate scores | [`evidence/scoring/candidate_scores.csv`](evidence/scoring/candidate_scores.csv) |
| ASR repeats (sanitized) | [`evidence/scoring/asr_repeats.jsonl`](evidence/scoring/asr_repeats.jsonl) |
| Metric results | [`evidence/scoring/metric_results.jsonl`](evidence/scoring/metric_results.jsonl) |
| Selected A / B | [`selected_192_A.csv`](evidence/scoring/selected_192_A.csv) · [`selected_192_B.csv`](evidence/scoring/selected_192_B.csv) |
| Coverage / failures | [`coverage.csv`](evidence/scoring/coverage.csv) · [`failures.jsonl`](evidence/scoring/failures.jsonl) |
| Generation ledger/shards | [`evidence/generation/runs.jsonl`](evidence/generation/runs.jsonl) · [`evidence/shards/shard_index.json`](evidence/shards/shard_index.json) |
| Kernel traces (rocprofv3) | [`evidence/kernel/kernel_index.json`](evidence/kernel/kernel_index.json) |
| VAE evidence | [`evidence/vae/vae_selection.json`](evidence/vae/vae_selection.json) |
| Performance correctness/mechanism | [`evidence/performance/`](evidence/performance/) |
| Reports/figures/scripts | [`analysis/`](analysis/) · [`blog/`](blog/) · [`scripts/`](scripts/) |

## Mechanism results (93/93 complete)

Groups (same upstream prompt/seed, default VAE, ABC128/semantic 1024 for main/aux/length; repeats are run-to-run not independent lyrics; natural group uses real prompt latents and full budgets ODE32/ABC4096/SEM9000):

| Group | A BF16 median | R INT8-Python median | B INT8-fused median | A/R | R/B | A/B |
|---|---:|---:|---:|---:|---:|---:|
| Main ODE32 | 28.01 s | 31.17 s | 25.60 s | 0.899× | 1.218× | 1.094× |
| Aux ODE2 | 21.69 s | 24.88 s | 19.31 s | 0.872× | 1.289× | 1.124× |
| Natural ODE32 full budgets | 177.17 s | 202.86 s | 173.53 s | 0.873× | 1.169× | 1.021× |

Natural full-length RTF is >1 for all arms (A 1.091, R 1.195, B 1.035); short-clip acceleration does not translate unchanged to complete-song end-to-end gains. Length group n=3 only (disclosed small n) and is in `mechanism_summary.json`.

Full rows and all groups: [`evidence/performance/mechanism_runs.jsonl`](evidence/performance/mechanism_runs.jsonl) ·
[`mechanism_summary.json`](evidence/performance/mechanism_summary.json) ·
[`mechanism_pairs.csv`](evidence/performance/mechanism_pairs.csv).

## Current WSB partial scores (provisional, n=1 selected pair per arm)

| Arm | Selected n | PER micro | SongBench | MuQ-MuLan | AllMusicCaps | Q3O |
|---|---:|---|---|---|---|---|
| A | 3/192 | 0.07567567567567568 | 6.81820045198713 | 0.5911890864372253 | 0.4551210105419159 | PENDING |
| B | 2/192 | 0.05837837837837838 | 6.824361869267055 | 0.580546498298645 | 0.44962477684020996 | PENDING |

No full-coverage quality, Q3O, lossless, or cross-vendor equivalence conclusion is possible
at this coverage.

## Scope and non-negotiables

- Mechanism: 31 specs × A (BF16), R (published INT8 delta + Python activation
  quant, `FUSED_QUANT=0`), B (same delta + fused HIP quant, `=1`) = 93 formal slots;
  default VAE, batch=1, CFG=1, core/halo=1024/16.
- WildSongBench: 192 inputs × 2 candidates × 2 arms = 768 fresh slots, legacy VAE,
  official seeds/budgets, native FP32 clamp → PCM24 FLAC 48 kHz stereo.
- Evaluation: 4 real ASR repeats/candidate (3072), independent best-of-2 per arm
  (2×192), five metrics × 768 (3840 extended, 1920 selected); micro PER by
  Σedits/Σreference_phonemes; bootstrap 20,000 prompt-stratified seed 74074.
- Public repo contains only numeric results, hashes, code and redacted configuration;
  no lyrics, transcripts, phoneme sequences, audio binaries, weights or private infra data.
- Historical PR #55 62-request data and ablations remain historical only; historical
  1.277× is not this round's final result.
- Reporting requires **W7900D**, never W7900, and no NVIDIA/CUDA equivalence claim;
  human listening/MOS is pending.

## PR #55 critical fixes landed before formal runs

1. `SGLANG_YUE2_INT8_FUSED_QUANT=0/1` freezes one dispatch before graph capture;
   disabled mode never launches fused symbols; enabled mode fails closed if the
   compiled extension lacks `quantize_act_h128`; extension cache is versioned and
   activation cache invalidated on mode change.
2. HIP and Python activation scales share `max(amax, 1e-8) / 127`.
3. Server VAE writes explicit FLOAT WAV; WSB finalizer clamps native FP32 and
   emits true PCM24 FLAC; server reports decode/write timing and live per-process
   identity (base/delta/VAE hashes, runtime digest, dispatch, extension symbols).
4. Public environment/NFS/archive evidence and archive manifest tool exclude
   mounts, private DNS/IP/PVC, hostnames and absolute paths; old public JSON redacted
   with numeric fields preserved and history risk disclosed.
5. Q has independent identity, scoring, selection, validation and recomputation
   paths; old buggy finalizer/score substitution paths are not reused.
