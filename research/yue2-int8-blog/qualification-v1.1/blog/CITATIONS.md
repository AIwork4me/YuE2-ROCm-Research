# Citations and Evidence Index — YuE2 INT8 1.1 on W7900D

**Pinned data commit:** `2cf3ec818e7e65577d4935260cf17ab9fc7b5192`
(branch `validation/yue2-int8-blog-w7900`, Draft PR #55; fixed-commit links only).
Machine-readable claim ledger: [`blog/CLAIMS.csv`](CLAIMS.csv).

## How to trace and recompute a number

1. Open the pinned evidence file + pointer in `CLAIMS.csv`.
2. Recompute with `analysis/recompute_from_public.py --mode PARTIAL` (or `FINAL` only
   when all 768/3072/3840/192+192/93 denominators are present).
3. Validate semantics with `scripts/validate_public.py --mode PARTIAL`; tests:
   `python3 -m pytest tests -q`.
4. Paired bootstrap: `analysis/bootstrap_paired.py` (20,000 resamples, seed 74074,
   prompt-stratified). Figures/data: `analysis/make_figures.py` -> `blog/FIGURES/`.

## Pinned core evidence (data commit `2cf3ec818e7e65577d4935260cf17ab9fc7b5192`)

- Protocol and rosters: [protocol/PREREGISTRATION.json](https://github.com/AIwork4me/YuE2-ROCm-Research/blob/2cf3ec818e7e65577d4935260cf17ab9fc7b5192/research/yue2-int8-blog/qualification-v1.1/protocol/PREREGISTRATION.json),
  [protocol/wsb_slots.csv](https://github.com/AIwork4me/YuE2-ROCm-Research/blob/2cf3ec818e7e65577d4935260cf17ab9fc7b5192/research/yue2-int8-blog/qualification-v1.1/protocol/wsb_slots.csv),
  [protocol/mechanism_slots.csv](https://github.com/AIwork4me/YuE2-ROCm-Research/blob/2cf3ec818e7e65577d4935260cf17ab9fc7b5192/research/yue2-int8-blog/qualification-v1.1/protocol/mechanism_slots.csv),
  [protocol/data_dictionary.md](https://github.com/AIwork4me/YuE2-ROCm-Research/blob/2cf3ec818e7e65577d4935260cf17ab9fc7b5192/research/yue2-int8-blog/qualification-v1.1/protocol/data_dictionary.md),
  [protocol/inclusion_failure_rules.md](https://github.com/AIwork4me/YuE2-ROCm-Research/blob/2cf3ec818e7e65577d4935260cf17ab9fc7b5192/research/yue2-int8-blog/qualification-v1.1/protocol/inclusion_failure_rules.md).
- Environment/reconstruction: [environment/environment.json](https://github.com/AIwork4me/YuE2-ROCm-Research/blob/2cf3ec818e7e65577d4935260cf17ab9fc7b5192/research/yue2-int8-blog/qualification-v1.1/environment/environment.json),
  [environment/RECONSTRUCTION.md](https://github.com/AIwork4me/YuE2-ROCm-Research/blob/2cf3ec818e7e65577d4935260cf17ab9fc7b5192/research/yue2-int8-blog/qualification-v1.1/environment/RECONSTRUCTION.md),
  [environment/kernel_tolerance.json](https://github.com/AIwork4me/YuE2-ROCm-Research/blob/2cf3ec818e7e65577d4935260cf17ab9fc7b5192/research/yue2-int8-blog/qualification-v1.1/environment/kernel_tolerance.json),
  [environment/vae_tolerance.json](https://github.com/AIwork4me/YuE2-ROCm-Research/blob/2cf3ec818e7e65577d4935260cf17ab9fc7b5192/research/yue2-int8-blog/qualification-v1.1/environment/vae_tolerance.json).
- Mechanism rows/summary: [evidence/performance/mechanism_runs.jsonl](https://github.com/AIwork4me/YuE2-ROCm-Research/blob/2cf3ec818e7e65577d4935260cf17ab9fc7b5192/research/yue2-int8-blog/qualification-v1.1/evidence/performance/mechanism_runs.jsonl),
  [evidence/performance/mechanism_summary.json](https://github.com/AIwork4me/YuE2-ROCm-Research/blob/2cf3ec818e7e65577d4935260cf17ab9fc7b5192/research/yue2-int8-blog/qualification-v1.1/evidence/performance/mechanism_summary.json),
  [evidence/performance/mechanism_pairs.csv](https://github.com/AIwork4me/YuE2-ROCm-Research/blob/2cf3ec818e7e65577d4935260cf17ab9fc7b5192/research/yue2-int8-blog/qualification-v1.1/evidence/performance/mechanism_pairs.csv).
- ISA/WMMA verification: [evidence/isa/README.md](https://github.com/AIwork4me/YuE2-ROCm-Research/blob/2cf3ec818e7e65577d4935260cf17ab9fc7b5192/research/yue2-int8-blog/qualification-v1.1/evidence/isa/README.md),
  [verification.json](https://github.com/AIwork4me/YuE2-ROCm-Research/blob/2cf3ec818e7e65577d4935260cf17ab9fc7b5192/research/yue2-int8-blog/qualification-v1.1/evidence/isa/verification.json),
  [static_isa.json](https://github.com/AIwork4me/YuE2-ROCm-Research/blob/2cf3ec818e7e65577d4935260cf17ab9fc7b5192/research/yue2-int8-blog/qualification-v1.1/evidence/isa/static_isa.json),
  [wmma_probe.json](https://github.com/AIwork4me/YuE2-ROCm-Research/blob/2cf3ec818e7e65577d4935260cf17ab9fc7b5192/research/yue2-int8-blog/qualification-v1.1/evidence/isa/wmma_probe.json).
- R2 performance: [evidence/performance/r2_performance_report.json](https://github.com/AIwork4me/YuE2-ROCm-Research/blob/2cf3ec818e7e65577d4935260cf17ab9fc7b5192/research/yue2-int8-blog/qualification-v1.1/evidence/performance/r2_performance_report.json),
  [evidence/performance/layer_bench.json](https://github.com/AIwork4me/YuE2-ROCm-Research/blob/2cf3ec818e7e65577d4935260cf17ab9fc7b5192/research/yue2-int8-blog/qualification-v1.1/evidence/performance/layer_bench.json),
  execution record [R2_EXECUTION_RECORD.md](https://github.com/AIwork4me/YuE2-ROCm-Research/blob/2cf3ec818e7e65577d4935260cf17ab9fc7b5192/research/yue2-int8-blog/qualification-v1.1/R2_EXECUTION_RECORD.md).
- Kernel: [evidence/kernel/kernel_index.json](https://github.com/AIwork4me/YuE2-ROCm-Research/blob/2cf3ec818e7e65577d4935260cf17ab9fc7b5192/research/yue2-int8-blog/qualification-v1.1/evidence/kernel/kernel_index.json),
  [A summary](https://github.com/AIwork4me/YuE2-ROCm-Research/blob/2cf3ec818e7e65577d4935260cf17ab9fc7b5192/research/yue2-int8-blog/qualification-v1.1/evidence/kernel/A_summary.json),
  [R summary](https://github.com/AIwork4me/YuE2-ROCm-Research/blob/2cf3ec818e7e65577d4935260cf17ab9fc7b5192/research/yue2-int8-blog/qualification-v1.1/evidence/kernel/R_summary.json),
  [B summary](https://github.com/AIwork4me/YuE2-ROCm-Research/blob/2cf3ec818e7e65577d4935260cf17ab9fc7b5192/research/yue2-int8-blog/qualification-v1.1/evidence/kernel/B_summary.json),
  full sanitized gzip event exports `evidence/kernel/{A,R,B}_gpu_events.jsonl.gz`.
- VAE: [evidence/vae/vae_selection.json](https://github.com/AIwork4me/YuE2-ROCm-Research/blob/2cf3ec818e7e65577d4935260cf17ab9fc7b5192/research/yue2-int8-blog/qualification-v1.1/evidence/vae/vae_selection.json),
  [evidence/vae/latents_manifest.json](https://github.com/AIwork4me/YuE2-ROCm-Research/blob/2cf3ec818e7e65577d4935260cf17ab9fc7b5192/research/yue2-int8-blog/qualification-v1.1/evidence/vae/latents_manifest.json).
- Correctness: [activation_numerics.json](https://github.com/AIwork4me/YuE2-ROCm-Research/blob/2cf3ec818e7e65577d4935260cf17ab9fc7b5192/research/yue2-int8-blog/qualification-v1.1/evidence/performance/activation_numerics.json),
  forced replay [A_R](https://github.com/AIwork4me/YuE2-ROCm-Research/blob/2cf3ec818e7e65577d4935260cf17ab9fc7b5192/research/yue2-int8-blog/qualification-v1.1/evidence/performance/forced_replay_A_R.json),
  [A_B](https://github.com/AIwork4me/YuE2-ROCm-Research/blob/2cf3ec818e7e65577d4935260cf17ab9fc7b5192/research/yue2-int8-blog/qualification-v1.1/evidence/performance/forced_replay_A_B.json),
  [R_B](https://github.com/AIwork4me/YuE2-ROCm-Research/blob/2cf3ec818e7e65577d4935260cf17ab9fc7b5192/research/yue2-int8-blog/qualification-v1.1/evidence/performance/forced_replay_R_B.json).
- Evaluator precheck: [evaluator_precheck.json](https://github.com/AIwork4me/YuE2-ROCm-Research/blob/2cf3ec818e7e65577d4935260cf17ab9fc7b5192/research/yue2-int8-blog/qualification-v1.1/evidence/performance/evaluator_precheck.json)
  and reconstruction [patches/evaluator/EVALUATOR_PATCH_AUDIT.md](https://github.com/AIwork4me/YuE2-ROCm-Research/blob/2cf3ec818e7e65577d4935260cf17ab9fc7b5192/research/yue2-int8-blog/qualification-v1.1/patches/evaluator/EVALUATOR_PATCH_AUDIT.md).
- WSB generation: [evidence/shards/shard_index.json](https://github.com/AIwork4me/YuE2-ROCm-Research/blob/2cf3ec818e7e65577d4935260cf17ab9fc7b5192/research/yue2-int8-blog/qualification-v1.1/evidence/shards/shard_index.json),
  [evidence/generation/runs.jsonl](https://github.com/AIwork4me/YuE2-ROCm-Research/blob/2cf3ec818e7e65577d4935260cf17ab9fc7b5192/research/yue2-int8-blog/qualification-v1.1/evidence/generation/runs.jsonl),
  [evidence/generation/slots.csv](https://github.com/AIwork4me/YuE2-ROCm-Research/blob/2cf3ec818e7e65577d4935260cf17ab9fc7b5192/research/yue2-int8-blog/qualification-v1.1/evidence/generation/slots.csv).
- Scoring: [candidate_scores.csv](https://github.com/AIwork4me/YuE2-ROCm-Research/blob/2cf3ec818e7e65577d4935260cf17ab9fc7b5192/research/yue2-int8-blog/qualification-v1.1/evidence/scoring/candidate_scores.csv),
  [asr_repeats.jsonl](https://github.com/AIwork4me/YuE2-ROCm-Research/blob/2cf3ec818e7e65577d4935260cf17ab9fc7b5192/research/yue2-int8-blog/qualification-v1.1/evidence/scoring/asr_repeats.jsonl),
  [metric_results.jsonl](https://github.com/AIwork4me/YuE2-ROCm-Research/blob/2cf3ec818e7e65577d4935260cf17ab9fc7b5192/research/yue2-int8-blog/qualification-v1.1/evidence/scoring/metric_results.jsonl),
  [selected_192_A.csv](https://github.com/AIwork4me/YuE2-ROCm-Research/blob/2cf3ec818e7e65577d4935260cf17ab9fc7b5192/research/yue2-int8-blog/qualification-v1.1/evidence/scoring/selected_192_A.csv),
  [selected_192_B.csv](https://github.com/AIwork4me/YuE2-ROCm-Research/blob/2cf3ec818e7e65577d4935260cf17ab9fc7b5192/research/yue2-int8-blog/qualification-v1.1/evidence/scoring/selected_192_B.csv),
  [coverage.csv](https://github.com/AIwork4me/YuE2-ROCm-Research/blob/2cf3ec818e7e65577d4935260cf17ab9fc7b5192/research/yue2-int8-blog/qualification-v1.1/evidence/scoring/coverage.csv).
- Analysis and figures: [analysis/bootstrap_results.json](https://github.com/AIwork4me/YuE2-ROCm-Research/blob/2cf3ec818e7e65577d4935260cf17ab9fc7b5192/research/yue2-int8-blog/qualification-v1.1/analysis/bootstrap_results.json),
  [analysis/quality_summary.json](https://github.com/AIwork4me/YuE2-ROCm-Research/blob/2cf3ec818e7e65577d4935260cf17ab9fc7b5192/research/yue2-int8-blog/qualification-v1.1/analysis/quality_summary.json),
  [blog/FIGURES/](https://github.com/AIwork4me/YuE2-ROCm-Research/blob/2cf3ec818e7e65577d4935260cf17ab9fc7b5192/research/yue2-int8-blog/qualification-v1.1/blog/FIGURES/).

## Upstream / external sources

- YuE2-3B base weights and published INT8 H128 delta: identities and hashes are
  recorded in [protocol/PREREGISTRATION.json](https://github.com/AIwork4me/YuE2-ROCm-Research/blob/2cf3ec818e7e65577d4935260cf17ab9fc7b5192/research/yue2-int8-blog/qualification-v1.1/protocol/PREREGISTRATION.json)
  and [environment/environment.json](https://github.com/AIwork4me/YuE2-ROCm-Research/blob/2cf3ec818e7e65577d4935260cf17ab9fc7b5192/research/yue2-int8-blog/qualification-v1.1/environment/environment.json).
- WildSongBench frozen evaluator bundle: reconstructed in
  [environment/RECONSTRUCTION.md](https://github.com/AIwork4me/YuE2-ROCm-Research/blob/2cf3ec818e7e65577d4935260cf17ab9fc7b5192/research/yue2-int8-blog/qualification-v1.1/environment/RECONSTRUCTION.md)
  with pristine/patched hashes in
  [patches/evaluator/RC75_EVALUATOR_FROZEN.json](https://github.com/AIwork4me/YuE2-ROCm-Research/blob/2cf3ec818e7e65577d4935260cf17ab9fc7b5192/research/yue2-int8-blog/qualification-v1.1/patches/evaluator/RC75_EVALUATOR_FROZEN.json).
- SGLang ROCm runtime and Flash Float JIT revisions: pinned in
  [protocol/PREREGISTRATION.json](https://github.com/AIwork4me/YuE2-ROCm-Research/blob/2cf3ec818e7e65577d4935260cf17ab9fc7b5192/research/yue2-int8-blog/qualification-v1.1/protocol/PREREGISTRATION.json)
  (`software_pins`).
- Historical PR #55 62-request exploration is archived outside Q and is not used as
  evidence for any Q claim.

## Claim ledger

| Claim | Statement | Value | Pinned evidence |
|---|---|---:|---|
| C001 | Accelerator model reported exactly as W7900D | AMD Radeon Pro W7900D | [environment/environment.json](https://github.com/AIwork4me/YuE2-ROCm-Research/blob/2cf3ec818e7e65577d4935260cf17ab9fc7b5192/research/yue2-int8-blog/qualification-v1.1/environment/environment.json) `hardware.gpu` |
| C002 | Frozen WSB slot plan count | 768 | [protocol/wsb_slots.csv](https://github.com/AIwork4me/YuE2-ROCm-Research/blob/2cf3ec818e7e65577d4935260cf17ab9fc7b5192/research/yue2-int8-blog/qualification-v1.1/protocol/wsb_slots.csv) `rows=768` |
| C003 | Mechanism formal slots completed | 93 | [evidence/performance/mechanism_summary.json](https://github.com/AIwork4me/YuE2-ROCm-Research/blob/2cf3ec818e7e65577d4935260cf17ab9fc7b5192/research/yue2-int8-blog/qualification-v1.1/evidence/performance/mechanism_summary.json) `completed_formal_slots` |
| C004 | WSB fresh candidates completed | 10 | [STATUS.json](https://github.com/AIwork4me/YuE2-ROCm-Research/blob/2cf3ec818e7e65577d4935260cf17ab9fc7b5192/research/yue2-int8-blog/qualification-v1.1/STATUS.json) `generation.wsb_completed_slots` |
| C005 | ASR repeat receipts completed | 40 | [evidence/scoring/asr_repeats.jsonl](https://github.com/AIwork4me/YuE2-ROCm-Research/blob/2cf3ec818e7e65577d4935260cf17ab9fc7b5192/research/yue2-int8-blog/qualification-v1.1/evidence/scoring/asr_repeats.jsonl) `row_count` |
| C006 | Candidate score rows completed | 10 | [evidence/scoring/candidate_scores.csv](https://github.com/AIwork4me/YuE2-ROCm-Research/blob/2cf3ec818e7e65577d4935260cf17ab9fc7b5192/research/yue2-int8-blog/qualification-v1.1/evidence/scoring/candidate_scores.csv) `row_count` |
| C007 | Candidate x metric results completed | 40 | [evidence/scoring/metric_results.jsonl](https://github.com/AIwork4me/YuE2-ROCm-Research/blob/2cf3ec818e7e65577d4935260cf17ab9fc7b5192/research/yue2-int8-blog/qualification-v1.1/evidence/scoring/metric_results.jsonl) `complete_value_rows` |
| C008 | Selected prompts completed arm A | 3 | [evidence/scoring/selected_192_A.csv](https://github.com/AIwork4me/YuE2-ROCm-Research/blob/2cf3ec818e7e65577d4935260cf17ab9fc7b5192/research/yue2-int8-blog/qualification-v1.1/evidence/scoring/selected_192_A.csv) `row_count` |
| C009 | Selected prompts completed arm B | 2 | [evidence/scoring/selected_192_B.csv](https://github.com/AIwork4me/YuE2-ROCm-Research/blob/2cf3ec818e7e65577d4935260cf17ab9fc7b5192/research/yue2-int8-blog/qualification-v1.1/evidence/scoring/selected_192_B.csv) `row_count` |
| C010 | Main ODE32 A/R median server inference ratio | 0.8985374171789866 | [evidence/performance/mechanism_summary.json](https://github.com/AIwork4me/YuE2-ROCm-Research/blob/2cf3ec818e7e65577d4935260cf17ab9fc7b5192/research/yue2-int8-blog/qualification-v1.1/evidence/performance/mechanism_summary.json) `groups.main_ode32_1024.comparisons.A_over_R.median_ratio` |
| C011 | Main ODE32 R/B median server inference ratio | 1.2176027641376015 | [evidence/performance/mechanism_summary.json](https://github.com/AIwork4me/YuE2-ROCm-Research/blob/2cf3ec818e7e65577d4935260cf17ab9fc7b5192/research/yue2-int8-blog/qualification-v1.1/evidence/performance/mechanism_summary.json) `groups.main_ode32_1024.comparisons.R_over_B.median_ratio` |
| C012 | Main ODE32 A/B median server inference ratio | 1.0940616428381955 | [evidence/performance/mechanism_summary.json](https://github.com/AIwork4me/YuE2-ROCm-Research/blob/2cf3ec818e7e65577d4935260cf17ab9fc7b5192/research/yue2-int8-blog/qualification-v1.1/evidence/performance/mechanism_summary.json) `groups.main_ode32_1024.comparisons.A_over_B.median_ratio` |
| C013 | Aux ODE2 A/R median server inference ratio | 0.8719589632172607 | [evidence/performance/mechanism_summary.json](https://github.com/AIwork4me/YuE2-ROCm-Research/blob/2cf3ec818e7e65577d4935260cf17ab9fc7b5192/research/yue2-int8-blog/qualification-v1.1/evidence/performance/mechanism_summary.json) `groups.aux_ode2_1024.comparisons.A_over_R.median_ratio` |
| C014 | Aux ODE2 R/B median server inference ratio | 1.2886862125550633 | [evidence/performance/mechanism_summary.json](https://github.com/AIwork4me/YuE2-ROCm-Research/blob/2cf3ec818e7e65577d4935260cf17ab9fc7b5192/research/yue2-int8-blog/qualification-v1.1/evidence/performance/mechanism_summary.json) `groups.aux_ode2_1024.comparisons.R_over_B.median_ratio` |
| C015 | Aux ODE2 A/B median server inference ratio | 1.1236814938118915 | [evidence/performance/mechanism_summary.json](https://github.com/AIwork4me/YuE2-ROCm-Research/blob/2cf3ec818e7e65577d4935260cf17ab9fc7b5192/research/yue2-int8-blog/qualification-v1.1/evidence/performance/mechanism_summary.json) `groups.aux_ode2_1024.comparisons.A_over_B.median_ratio` |
| C016 | Natural full-budget A/R median server inference ratio | 0.873356615616003 | [evidence/performance/mechanism_summary.json](https://github.com/AIwork4me/YuE2-ROCm-Research/blob/2cf3ec818e7e65577d4935260cf17ab9fc7b5192/research/yue2-int8-blog/qualification-v1.1/evidence/performance/mechanism_summary.json) `groups.natural_ode32_4096.comparisons.A_over_R.median_ratio` |
| C017 | Natural full-budget R/B median server inference ratio | 1.1689935782412695 | [evidence/performance/mechanism_summary.json](https://github.com/AIwork4me/YuE2-ROCm-Research/blob/2cf3ec818e7e65577d4935260cf17ab9fc7b5192/research/yue2-int8-blog/qualification-v1.1/evidence/performance/mechanism_summary.json) `groups.natural_ode32_4096.comparisons.R_over_B.median_ratio` |
| C018 | Natural full-budget A/B median server inference ratio | 1.0209482751696364 | [evidence/performance/mechanism_summary.json](https://github.com/AIwork4me/YuE2-ROCm-Research/blob/2cf3ec818e7e65577d4935260cf17ab9fc7b5192/research/yue2-int8-blog/qualification-v1.1/evidence/performance/mechanism_summary.json) `groups.natural_ode32_4096.comparisons.A_over_B.median_ratio` |
| C20 | A HTTP trace INT8 GEMV launches | 0 | [evidence/kernel/A_summary.json](https://github.com/AIwork4me/YuE2-ROCm-Research/blob/2cf3ec818e7e65577d4935260cf17ab9fc7b5192/research/yue2-int8-blog/qualification-v1.1/evidence/kernel/A_summary.json) `decode_counts.int8_gemv_launches_total` |
| C21 | R HTTP trace INT8 GEMV launches | 16500 | [evidence/kernel/R_summary.json](https://github.com/AIwork4me/YuE2-ROCm-Research/blob/2cf3ec818e7e65577d4935260cf17ab9fc7b5192/research/yue2-int8-blog/qualification-v1.1/evidence/kernel/R_summary.json) `decode_counts.int8_gemv_launches_total` |
| C22 | B HTTP trace INT8 GEMV launches | 16500 | [evidence/kernel/B_summary.json](https://github.com/AIwork4me/YuE2-ROCm-Research/blob/2cf3ec818e7e65577d4935260cf17ab9fc7b5192/research/yue2-int8-blog/qualification-v1.1/evidence/kernel/B_summary.json) `decode_counts.int8_gemv_launches_total` |
| C30 | A HTTP trace fused activation-quant launches | 0 | [evidence/kernel/A_summary.json](https://github.com/AIwork4me/YuE2-ROCm-Research/blob/2cf3ec818e7e65577d4935260cf17ab9fc7b5192/research/yue2-int8-blog/qualification-v1.1/evidence/kernel/A_summary.json) `decode_counts.fused_quant_launches_total` |
| C31 | R HTTP trace fused activation-quant launches | 0 | [evidence/kernel/R_summary.json](https://github.com/AIwork4me/YuE2-ROCm-Research/blob/2cf3ec818e7e65577d4935260cf17ab9fc7b5192/research/yue2-int8-blog/qualification-v1.1/evidence/kernel/R_summary.json) `decode_counts.fused_quant_launches_total` |
| C32 | B HTTP trace fused activation-quant launches | 10900 | [evidence/kernel/B_summary.json](https://github.com/AIwork4me/YuE2-ROCm-Research/blob/2cf3ec818e7e65577d4935260cf17ab9fc7b5192/research/yue2-int8-blog/qualification-v1.1/evidence/kernel/B_summary.json) `decode_counts.fused_quant_launches_total` |
| C040 | Selected VAE optimization for both VAEs | {"default_vae": "V1", "legacy_vae": "V1"} | [evidence/vae/vae_selection.json](https://github.com/AIwork4me/YuE2-ROCm-Research/blob/2cf3ec818e7e65577d4935260cf17ab9fc7b5192/research/yue2-int8-blog/qualification-v1.1/evidence/vae/vae_selection.json) `selected_implementation` |
| C041 | Activation INT8 code exact agreement fraction | 0.9998885550768273 | [evidence/performance/activation_numerics.json](https://github.com/AIwork4me/YuE2-ROCm-Research/blob/2cf3ec818e7e65577d4935260cf17ab9fc7b5192/research/yue2-int8-blog/qualification-v1.1/evidence/performance/activation_numerics.json) `real_activation_summary.code_exact_agreement` |
| C042 | Activation dequant relative L2 max exceeds limit | 0.0016741016879677773 | [evidence/performance/activation_numerics.json](https://github.com/AIwork4me/YuE2-ROCm-Research/blob/2cf3ec818e7e65577d4935260cf17ab9fc7b5192/research/yue2-int8-blog/qualification-v1.1/evidence/performance/activation_numerics.json) `real_activation_summary.dequant_relative_l2_max` |
| C043 | Forced replay A/B top-1 match rate | 0.9488734835355286 | [evidence/performance/forced_replay_A_B.json](https://github.com/AIwork4me/YuE2-ROCm-Research/blob/2cf3ec818e7e65577d4935260cf17ab9fc7b5192/research/yue2-int8-blog/qualification-v1.1/evidence/performance/forced_replay_A_B.json) `top1_match_rate` |
| C044 | Forced replay R/B top-1 match rate | 0.9488734835355286 | [evidence/performance/forced_replay_R_B.json](https://github.com/AIwork4me/YuE2-ROCm-Research/blob/2cf3ec818e7e65577d4935260cf17ab9fc7b5192/research/yue2-int8-blog/qualification-v1.1/evidence/performance/forced_replay_R_B.json) `top1_match_rate` |
| C045 | Four-metric precheck runs completed | 12 | [evidence/performance/evaluator_precheck.json](https://github.com/AIwork4me/YuE2-ROCm-Research/blob/2cf3ec818e7e65577d4935260cf17ab9fc7b5192/research/yue2-int8-blog/qualification-v1.1/evidence/performance/evaluator_precheck.json) `runs` |
| C046 | Provisional selected micro PER arm A (n=3) | 7.5675675675675675 | [SCOREBOARD.md](https://github.com/AIwork4me/YuE2-ROCm-Research/blob/2cf3ec818e7e65577d4935260cf17ab9fc7b5192/research/yue2-int8-blog/qualification-v1.1/SCOREBOARD.md) `selected A row` |
| C047 | Provisional selected SongBench arm A (n=3) | 6.81820045198713 | [evidence/scoring/selected_192_A.csv](https://github.com/AIwork4me/YuE2-ROCm-Research/blob/2cf3ec818e7e65577d4935260cf17ab9fc7b5192/research/yue2-int8-blog/qualification-v1.1/evidence/scoring/selected_192_A.csv) `column songbench` |
| C048 | Provisional selected SongBench arm B (n=2) | 6.824361869267055 | [evidence/scoring/selected_192_B.csv](https://github.com/AIwork4me/YuE2-ROCm-Research/blob/2cf3ec818e7e65577d4935260cf17ab9fc7b5192/research/yue2-int8-blog/qualification-v1.1/evidence/scoring/selected_192_B.csv) `column songbench` |
| C049 | BLOG_READY gate status | BLOCKED | [STATUS.json](https://github.com/AIwork4me/YuE2-ROCm-Research/blob/2cf3ec818e7e65577d4935260cf17ab9fc7b5192/research/yue2-int8-blog/qualification-v1.1/STATUS.json) `gates.BLOG_READY` |
| C050 | Dispatched formal INT8 GEMV static DOT4 instruction count | 16 | [evidence/isa/verification.json](https://github.com/AIwork4me/YuE2-ROCm-Research/blob/2cf3ec818e7e65577d4935260cf17ab9fc7b5192/research/yue2-int8-blog/qualification-v1.1/evidence/isa/verification.json) `static_isa.static_dot4_instruction_count` |
| C051 | Formal INT8 GEMV static WMMA instruction count | 0 | [evidence/isa/verification.json](https://github.com/AIwork4me/YuE2-ROCm-Research/blob/2cf3ec818e7e65577d4935260cf17ab9fc7b5192/research/yue2-int8-blog/qualification-v1.1/evidence/isa/verification.json) `static_isa.static_wmma_int8_instruction_count` |
| C052 | Independent signed INT8 WMMA hardware exactness | true | [evidence/isa/wmma_probe.json](https://github.com/AIwork4me/YuE2-ROCm-Research/blob/2cf3ec818e7e65577d4935260cf17ab9fc7b5192/research/yue2-int8-blog/qualification-v1.1/evidence/isa/wmma_probe.json) `signed_int8_wmma.all_exact` |
| C053 | Padded M=1 WMMA vs DOT4 time increase range | {"min_pct": 230.30421711896113, "max_pct": 595.9572089323369} | [evidence/isa/wmma_probe.json](https://github.com/AIwork4me/YuE2-ROCm-Research/blob/2cf3ec818e7e65577d4935260cf17ab9fc7b5192/research/yue2-int8-blog/qualification-v1.1/evidence/isa/wmma_probe.json) `real_shapes[*].ratios.single_kernel_wmma_time_increase_pct` |
| C054 | Controlled same-shape single GEMV kernel A/B range | {"min": 1.3112408004721448, "max": 1.3618950022199527} | [evidence/performance/r2_performance_report.json](https://github.com/AIwork4me/YuE2-ROCm-Research/blob/2cf3ec818e7e65577d4935260cf17ab9fc7b5192/research/yue2-int8-blog/qualification-v1.1/evidence/performance/r2_performance_report.json) `single_kernel.rows[*].single_kernel_speedup_A_over_B` |
| C055 | Controlled same-shape full linear A/B range | {"min": 0.7932739715736574, "max": 1.0819805406493965} | [evidence/performance/r2_performance_report.json](https://github.com/AIwork4me/YuE2-ROCm-Research/blob/2cf3ec818e7e65577d4935260cf17ab9fc7b5192/research/yue2-int8-blog/qualification-v1.1/evidence/performance/r2_performance_report.json) `full_linear.by_shape[*].full_linear_A_over_B` |
| C056 | Full WSB end-to-end acceleration status | PARTIAL | [evidence/performance/r2_performance_report.json](https://github.com/AIwork4me/YuE2-ROCm-Research/blob/2cf3ec818e7e65577d4935260cf17ab9fc7b5192/research/yue2-int8-blog/qualification-v1.1/evidence/performance/r2_performance_report.json) `full_wsb.status` |
