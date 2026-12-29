# YuE2 INT8 1.7 release review

**Engineering draft ready for joint review. AMD publication pending. Numerical qualification remains open.** A passing CPU audit reproduces the observed failures as well as the successful measurements.

## Which results travel together?

| Claim | Evidence | Limit |
|---|---|---|
| B0 on RX 7900 XTX, 0.938152 weighted offline RTF | [Generation](qualification-v1.1/execution-v1.6/closeout-rx7900xtx-final/public_evidence/generation_384.csv) and [memory](qualification-v1.1/execution-v1.4/rx7900xtx-wsl2-int8-only/memory_384.csv) | 308 of 384 below 1, 10 limit hits included. Adapter counters include other processes. No streaming latency claim. |
| Fused H128 quantization | [76 pairs and replay](qualification-v1.1/execution-v1.6/closeout-rx7900xtx-final/public_evidence/results_expected.json) | Same INT8 model and GEMV. Fixed-budget ratios 1.1632–1.2006×. Natural elapsed-time interval includes 1. Exploratory duration-normalized ratio 1.1092× does not change that finding. |
| HIP Graph exercised | [Worker hooks](qualification-v1.1/execution-v1.6/closeout-rx7900xtx-final/public_evidence/graph_summary.json) | 18 measured requests after warm-up. No isolated speedup estimate. |
| VAE steady-state ratio 14.60× | [Numerics](qualification-v1.1/execution-v1.6/closeout-rx7900xtx-final/public_evidence/vae_numerics_51.csv) and [selection](qualification-v1.1/execution-v1.6/closeout-rx7900xtx-final/public_evidence/vae_quality_arms_96.csv) | Different MIOpen cache conditions. 51/51 within tolerance, 0/51 PCM24 byte matches, 1/24 native and 6/24 fallback selection changes. V0 two-process coverage 17/51. |
| Five complete metrics | [Five-metric evidence](qualification-v1.1/execution-v1.6/blog-review/README.md) | 1,920 candidate cells and 960 selected cells. Native PER changed 55 of 192 selections relative to fallback. Model judging does not establish human preference or non-inferiority. |
| Q3O on Radeon 8060S | [Runtime records](qualification-v1.1/execution-v1.6q/radeon8060s-q3o/windows-native-r3/Q3O_RUNTIME_384.csv) | Windows GPU inference, WSL2 CPU controller, one fingerprint. 223 audio-matched historical pairs, 177 equal scores. Paired mean difference +0.0171 with 95% interval −0.0039 to +0.0382. No pooled scores. |

## Why the production kernel stays B0

The legacy Python path is the performance comparator. For numerical verification, R_exact rounds through FP32 before BF16. The independent integer oracle rounds once. The two references disagree on [25 of 6,164,480 codes](qualification-v1.1/execution-v1.6/rx7900xtx-blog-final/analysis/f01_ref_v16/results/oracle_vs_exact_2310_full_summary.json). Comparing only the number of differing codes misses changes in scale and dequantization.

| Arm compared with R_exact | Canonical top-1 agreement over 9,435 steps | Maximum relative L2 | Decision |
|---|---:|---:|---|
| [B0](qualification-v1.1/execution-v1.6/rx7900xtx-blog-final/analysis/f02_v16/compare_R_B0.csv) | 9,222 / 9,435 | 0.059733 | Measured production arm. Fails top-1 ≥ 0.99 and relative L2 ≤ 0.01. |
| [B1](qualification-v1.1/execution-v1.6/rx7900xtx-blog-final/analysis/f02_v16/compare_R_B1.csv) | 9,435 / 9,435 | 0 | Matches R_exact. Fails [oracle scale and dequantization checks](qualification-v1.1/execution-v1.6/rx7900xtx-blog-final/analysis/f01_ref_v16/results/oracle_vs_b0_b1.json). |
| [B2](qualification-v1.1/execution-v1.6/rx7900xtx-blog-final/analysis/f03_v16/B2_REPLAY_VS_REXACT.csv) | 9,181 / 9,435 | 0.061319 | Matches the oracle on the [activation sample](qualification-v1.1/execution-v1.6/rx7900xtx-blog-final/analysis/f03_v16/B2_QUANT_VERIFY.json). Fails R_exact replay. |

B1 and B2 remain diagnostic builds. Adopting a different production kernel would require fresh generation and scoring. The 384 scores describe B0 only. The earlier four-metric RX result and the separate Windows Q3O supplement retain their original provenance.

## Decisions for the authors and AMD

- Confirm author names, affiliation, contribution order and approval to reference the demo. The YuE2 team supplied the model. The pinned fork and Flash Float provide the existing graph, sampler and NAR implementations. This research adds the gfx1100 patches, activation fusion, capacity work and validation.
- Review model and dataset terms, benchmark attribution, public use of derived metrics and third-party code notices. Keep the authors' [listening demo](https://yiakwy-xpu-ml-framework-team.github.io/AMD-sglang-yue2/) separate from the measured cohort.
- Confirm that the title refers to aggregate offline throughput on the tested workstation. Retain the RTF tail, shared-memory disclosure, numerical exceptions and separate Q3O platform in copy and captions.
- Obtain AMD editorial and performance-claim review before external publication. Release-candidate integration records no endorsement or upstream acceptance.

[English draft](BLOG_DRAFT_EN.md) · [中文工程稿](qualification-v1.1/execution-v1.6/rx7900xtx-blog-final/BLOG_DRAFT_ZH.md) · [Reproduction](README.md)
