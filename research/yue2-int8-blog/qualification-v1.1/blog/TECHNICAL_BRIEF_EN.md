# YuE2 INT8 1.1 — W7900D Scientific Qualification (English Technical Brief)

Data commit `91750537372592373c9136cea22f38c84d3c0564`; claims commit `self (commit containing these reports; data parent D2=91750537372592373c9136cea22f38c84d3c0564)`.
Single AMD Radeon PRO W7900D (gfx1100, 48 GB), ROCm 10.1.0 /
PyTorch 2.14.0+rocm10.1.0. A=BF16, R=published INT8 H128 delta + author Python
activation quantization, B=same delta + fused HIP activation quantization.
ROCm internal comparison only; no NVIDIA/CUDA equivalence is claimed.

## Coverage at this report

- Mechanism formal slots: **93/93**;
  failures 0; attempt rows 93;
  warmup rows 26 (excluded from formal).
- WildSongBench fresh candidates: **5/768** (A 3/384,
  B 2/384, paired
  2/384), failures
  0.
- Standard evaluation: ASR repeats **20/3072**; candidates **5/768**;
  selected A/B **1/192** and **1/192**;
  extended metric results **20/3840**; selected metric results
  8/1920.
- Q3O: **0/768 PENDING** (frozen 30B weights ~70.5 GB not downloaded; not run;
  no truncation/substitution/zero-fill).
- Gates: `{"GEN_FULL": "PARTIAL", "STANDARD_EVAL": "PARTIAL", "EXTENDED_EVAL": "PARTIAL", "KERNEL_ATTRIBUTION": "PASS", "REMOTE_VERIFIED": "PASS", "BLOG_READY": "BLOCKED"}`.

## Mechanism performance (median server inference seconds)

| Group | n/arm | A | R | B | A/R | R/B | A/B |
|---|---:|---:|---:|---:|---:|---:|---:|
| aux_ode2_1024 | 10 | 21.694 | 24.880 | 19.307 | 0.872× | 1.289× | 1.124× |
| length_ode32_2048 | 3 | 44.275 | 47.419 | 46.653 | 0.934× | 1.016× | 0.949× |
| main_ode32_1024 | 10 | 28.010 | 31.173 | 25.602 | 0.899× | 1.218× | 1.094× |
| natural_ode32_4096 | 8 | 177.170 | 202.861 | 173.534 | 0.873× | 1.169× | 1.021× |

Natural full-budget group medians A/R/B: 177.17 /
202.86 /
173.53 s
(A/R 0.873x, R/B 1.169x,
A/B 1.021x; RTF > 1 for all arms), showing that
full-length end-to-end fused gain is much smaller than short-clip gains.
Per-stage medians and aggregate RTF are in `evidence/performance/mechanism_summary.json`.
The historical 1.277x probe result is superseded and not stitched to this matrix.

## Kernel / HTTP graph replay evidence

| Arm | INT8 GEMV launches | fused quant launches | BF16 GEMV launches | decode steps | raw rows | GPU events | exported |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 0 | 0 | 19701 | 96 | 482139 | 236998 | 236998 |
| R | 16500 | 0 | 3201 | 96 | 726800 | 356898 | 356898 |
| B | 16500 | 10900 | 3201 | 96 | 505532 | 247898 | 247898 |

Profiler: rocprofv3 wrapped the independent server process (captures scheduler child and
full NAR/VAE); warmup excluded by CLOCK_MONOTONIC formal window; full sanitized event
exports: A:A_gpu_events.jsonl.gz(da6a45334ffd…), R:R_gpu_events.jsonl.gz(aa4a78a821d1…), B:B_gpu_events.jsonl.gz(8de3c96e1fa1…). Raw/filtered/exported/summary counts reconcile; GPU busy time is
an interval union. Stage-window attribution is a proportional approximation, with raw
timestamps, stream aliases, correlation IDs and kernel names retained.

## VAE qualification

| VAE | candidate | tolerance | steady sum (s) | cold max (s) | peak VRAM |
|---|---|---|---:|---:|---:|
| legacy | V0 | True | 8.217 | 89.087 | 11.58 GiB |
| legacy | V1 | True | 7.026 | 3.723 | 41.00 GiB |
| legacy | V2 | True | 7.033 | 3.248 | 32.59 GiB |
| default | V0 | True | 8.225 | 88.595 | 11.58 GiB |
| default | V1 | True | 7.042 | 3.659 | 41.00 GiB |
| default | V2 | True | 7.029 | 3.207 | 32.11 GiB |

V1 (`MIOPEN_FIND_MODE=FAST`, benchmark off) selected for both default and legacy VAE;
V2 batched-tile tie note recorded. V0 coverage note: V0 default-MIOpen baseline executed on fixed boundary_1024 for two independent starts (both VAEs) because default MIOpen cold-find per shape is ~90s; V1/V2 executed on all 8 real + 3 boundary latents, two starts each. Disclosed limitation vs full-matrix V0.

## Standard selected quality (paired bootstrap, provisional)

| Metric | A BF16 | B INT8 | B−A | 95% CI | NI reference |
|---|---:|---:|---:|---|---|
| PER (micro %, pp change) | 12.9964 | 12.9964 | 0 | [0, 0] | PENDING |
| SongBench | 7.2015 | 7.1654 | -0.0361 | [-0.0361, -0.0361] | PENDING |
| MuQ-MuLan | 0.3619 | 0.3333 | -0.0286 | [-0.0286, -0.0286] | PENDING |
| AllMusicCaps | 0.1894 | 0.2151 | 0.0258 | [0.0258, 0.0258] | PENDING |
| Q3O | PENDING | PENDING | PENDING | PENDING | PENDING |

Only 1/1 complete selected prompt pairs per arm exist;
the five-metric joint non-inferiority verdict remains PENDING and no full-coverage
quality conclusion is drawn. Engineering limits are research references, not author/AMD
certified.

## Completed WSB candidate summary (partial)

| Arm | n | mean audio s | median audio s | median client s | semantic EOS | semantic cap | <10s |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 3 | 205.2 | 168.6 | 193.9 | 3 | 0 | 0 |
| B | 2 | 168.4 | 168.4 | 182.0 | 2 | 0 | 0 |

## Numerical correctness and disclosed tolerance exceedances

- Activation capture: 2310 linear calls,
  165 modules, K=[2048, 6144];
  code exact agreement 0.999889 (max code diff 1);
  same-quant-input GEMV exact agreement 1.0000.
- **Exceedance:** dequant relative L2 max 0.001674
  exceeds the pre-registered 1e-4 limit (`dequant_rel_l2_ok=False`).
- Forced replay over 1154 steps:

| Pair | steps | top-1 match | max abs | rel-L2 median | rel-L2 max | first top-1 divergence |
|---|---:|---:|---:|---:|---:|---|
| A BF16 vs R INT8-Python | 1154 | 0.9428 | 0.641 | 0.0072 | 0.0651 | semantic@134 |
| A BF16 vs B INT8-fused | 1154 | 0.9489 | 0.750 | 0.0074 | 0.0700 | semantic@134 |
| R INT8-Python vs B INT8-fused | 1154 | 0.9489 | 0.875 | 0.0070 | 0.0735 | semantic@143 |

INT8 arms are therefore not bit-equivalent to BF16 or to each other; the R/B top-1
match (0.9489) fails the 99% pre-registered
threshold and is reported as a genuine finding. No "lossless" claim is made.

## Evaluator and scope notes

- Four-metric precheck (PER, SongBench, MuQ-MuLan, AllMusicCaps) completed on diagnostic
  and paired VAE V0/V1 audio (`evidence/performance/evaluator_precheck.json`); paired VAE
  score deltas are O(1e-5).
- PER used the frozen evaluator's patch-0007 transformers ROCm fallback because the native
  vLLM 0.19.1 primary environment was not rebuilt; receipts disclose the backend.
- Human listening/MOS is pending and not fabricated.
