# YuE2 INT8 1.1 — W7900D Scientific Qualification (English Technical Brief)

Data commit `2cf3ec818e7e65577d4935260cf17ab9fc7b5192`; claims commit `self (commit C containing these reports; data parent D=2cf3ec818e7e65577d4935260cf17ab9fc7b5192)`.
Single AMD Radeon PRO W7900D (gfx1100, 48 GB), ROCm 10.1.0 /
PyTorch 2.14.0+rocm10.1.0. A=BF16, R=published INT8 H128 delta + author Python
activation quantization, B=same delta + fused HIP activation quantization.
ROCm internal comparison only; no NVIDIA/CUDA equivalence is claimed.

## R2 three core answers (measured summary)

1. **INT8 instruction:** the dispatched formal YuE2 INT8 GEMV uses **DOT4** (`v_dot4_i32_i8`, signed int8×int8→int32); the actual code object has 16 static DOT4 instructions and 0 WMMA. Real HTTP graph-replay dispatch counts are 16,500 INT8 GEMV launches for R and B (launches, not dynamic instruction executions), with 10,900 fused quant launches for B and 0 for R. Formal main path WMMA used = **false**. Independent WMMA hardware boundaries/random tests matched CPU int32 exactly, but M=1 padded WMMA was slower than DOT4 by 77%–596% with 93.75% wasted compute. No PC-level dynamic instruction trace was available; executed opcode is path-inferred from reachable disassembly plus real dispatch, dynamic count UNVERIFIED. See `evidence/isa/`.

2. **Actual gain (A/B primary):** fixed 1024 ODE32 mechanism A/B ratio = **1.0910×** (about 8.3% server time reduction and ~23.4 s saved over 10 same-trajectory requests, ~2.3 s/request; median A/B ~1.094×), R/B = **1.2326×**, A/R = 0.8852×; full-song and full-WSB status are in `evidence/performance/r2_performance_report.json` (full WSB remains pending). Controlled one-layer tests show single GEMV kernel A/B ≈ 1.31–1.36× but full linear A/B ≈ 0.79–1.08× after activation-quantization overhead; single-kernel ratio is not an end-to-end speedup.

3. **Music quality:** public valid candidate-metric values 40/3840, ASR repeats 40/3072, per-metric paired selected intersections {'per': 2, 'songbench': 2, 'mulan': 2, 'allmusiccaps': 2, 'q3o': 0}; Q3O is PENDING because ~70.5 GB frozen weights are absent; joint non-inferiority is **INCOMPLETE**. No lossless or complete-coverage claim is made.

## Coverage at this report

- Mechanism formal slots: **93/93**;
  failures 0; attempt rows 93;
  warmup rows 26 (excluded from formal).
- WildSongBench fresh candidates: **10/768** (A 6/384,
  B 4/384, paired
  4/384), failures
  0.
- Standard evaluation: ASR repeats **40/3072**; candidates **10/768**;
  selected A/B **3/192** and **2/192**;
  extended metric results **40/3840**; selected metric results
  20/1920.
- Q3O: **0/768 PENDING** (frozen 30B weights ~70.5 GB not downloaded; not run;
  no truncation/substitution/zero-fill).
- Gates: `{"GEN_FULL": "PARTIAL", "STANDARD_EVAL": "PARTIAL", "EXTENDED_EVAL": "PARTIAL", "KERNEL_ATTRIBUTION": "PASS", "REMOTE_VERIFIED": "PASS", "BLOG_READY": "BLOCKED", "NUMERICS": "FAIL"}`.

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
| PER (micro %, pp change) | 9.6011 | 8.5193 | -1.0818 | [-1.7297, 0] | 2/192 | 3.0 | INCOMPLETE |
| SongBench | 7.0098 | 6.9949 | -0.0150 | [-0.0361, 0.0062] | 2/192 | 0.3 | INCOMPLETE |
| MuQ-MuLan | 0.4765 | 0.4569 | -0.0196 | [-0.0286, -0.0106] | 2/192 | 0.03 | INCOMPLETE |
| AllMusicCaps | 0.3222 | 0.3324 | 0.0101 | [-0.0055, 0.0258] | 2/192 | 0.03 | INCOMPLETE |
| Q3O | PENDING | PENDING | PENDING | PENDING | 0/192 | 0.25 | INCOMPLETE |

Only 3/2 provisional selected rows per arm exist;
the five-metric joint non-inferiority verdict is **INCOMPLETE** and no full-coverage
quality conclusion is drawn. Engineering limits are research references, not author/AMD
certified.

## Completed WSB candidate summary (partial)

| Arm | n | mean audio s | median audio s | median client s | semantic EOS | semantic cap | <10s |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 6 | 230.0 | 229.6 | 237.2 | 6 | 0 | 0 |
| B | 4 | 203.3 | 210.2 | 215.5 | 4 | 0 | 0 |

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
