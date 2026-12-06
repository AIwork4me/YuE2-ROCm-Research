# Evaluator Equivalence Report (declared scope)

## What is identical
* Official tarball byte identity: `bd550b36…`, release 2026.09.09.2.
* All 104 code files verify after the ROCm patch chain; scoring formulas,
  weights, candidate selection and aggregation are unmodified.
* 175/175 assets hash/size verified; Qwen/ASR/MuQ/AMC/Omni revisions pinned.
* SongBench, MuLan, AllMusicCaps use the official models and math.
* Q3O keeps the frozen `PaperQ3OScorer`, candidate weights, parsing, key
  override and aggregation; only the judge engine is ported.

## Declared substitutions
| item | official | this host | effect |
|---|---|---|---|
| Python | 3.12.11 | 3.12.11 exact | none |
| torch family | 2.9.1/2.7.0 CUDA | 2.10.0+rocm7.14.1 | kernels may differ; gated receipt |
| PER ASR | vLLM 0.14.0 CUDA | qwen_asr transformers, batch 1 | not bit-identical cross-backend |
| Q3O judge | vLLM 0.14.0 CUDA | transformers/SDPA thinker + hybrid offload | protocol parity, not bit-identical |
| backend label | torch/vllm | torch-eager allowed | label only |

## Evidence of internal correctness
* Cross-process identical scores on identical audio (S0/S3 smoke; Q3O 4-song
  vs 8-song runs).
* Negative/mutation tests: corrupt audio, seed drift, cfg drift, truncated
  audio, publication failure all rejected.
* Frozen verifier identity-tamper gap found; campaign wrapper recomputes and
  rejects.
* Batch-8 ROCm ASR truncation found and fixed by batch-1 patch; retained as a
  negative result.

## Not established
* CUDA/vLLM numerical equivalence for PER and Q3O (requires an NVIDIA host).
* Population-level equivalence (pilot is 4 prompts).
* MuLan/AllMusicCaps absolute parity (no same-prompt official reference).
