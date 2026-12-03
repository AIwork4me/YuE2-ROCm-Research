# RC7.2 — SGLang Upstream Contribution Package (EN)

**Target:** sgl-project/sglang (YuE2 PR #42106 lineage) and the author's
AMD performance PR #5. **Status: prepared, NOT submitted** (submission
requires owner authorization; upstream PR #42106 is unmerged — pinned
snapshot `c67d541a`, not a stable SGLang release).

## 1. gfx1100 GEMV JIT dispatch (SGLANG_YUE2_JIT_GEMV)

* **What:** JIT-compiled `yue2_gemv_amdgpu` GEMV for YuE2 lm-head /
  narrow-M shapes on gfx1100; opt-in via env; fallback contract for
  batch>1 / K%8 / bias shapes to the stock ATen path.
* **Evidence:** lm-head bandwidth 731 GB/s; per-token AR 23.3 → 18.95 ms;
  VAE full-song 213.3 s → 3.04 s (with MIOpen FAST); 384-candidate
  campaign RTF mean 1.007 (P50 0.99), +15.7% candidates/hour at identical
  denominators (12.64 → 14.62).
* **Caveats (must be in any upstream PR):** BF16 GEMV with FP32
  accumulation changes near-tie logits vs the stock path — sampling
  trajectories for some seeds differ (documented; the five-metric
  campaign showed no aggregate quality regression: SongBench/MuLan/AMC
  at-or-above paper, PER delta fully attributed to one prompt).
* **Files:** patch 0002 (author PR #5 content) + 0005 wiring, sha-pinned
  in `patches/rc7/manifest.json`.

## 2. TopK span>255 silent correctness issue

* **What:** the fast AMD TopK path silently returns wrong results for
  span>255 (bounded by a guard, patch 0003) — the production config
  keeps `torch.topk` by default; the wrapper measured 0.59–0.74× anyway
  (negative result preserved).
* **Upstream value:** the guard prevents silent wrong-token selection
  for anyone enabling that path.

## 3. ATen varlen flash as HIP default + SDPA slice switch

* Patch 0005 restores the RC6.1-validated ATen varlen-flash attention
  path as the HIP default (FA3 wrapper is CUDA-only; gfx1100 SDPA slice
  is not selected). Telemetry-only 0007 emits real EOS /
  termination_reason / ode_steps_executed receipts — useful for any
  ODE/flow-matching model on SGLang.

## 4. HIP capability gates & JIT link reproducibility

* HIP capability gates (patch 0001 import guards) fail loudly instead of
  silently falling back; the GEMV JIT link fix (libamdhip64 resolution)
  is published inside `reference_cli.py install --profile performance-rc7`
  so a fresh clone reproduces the binary bit-exactly (double-install
  idempotency proven, tree-hash gated).

## 5. Reproducer sketch (all from the public repo)

```bash
python3 scripts/reference_cli.py install --profile performance-rc7 --workspace $WS
python3 scripts/rc71_jit_verify.py --workspace $WS   # gfx1100 code-object + numerics
python3 scripts/rc71_perf_benchmark.py ...           # fixed-budget benchmark
```

## 6. Rules we hold ourselves to

No unrelated changes; every patch carries source commit, authorship,
numerics-impact, hardware and regression-test metadata
(`patches/rc7/manifest.json`); the series applies bit-exactly to the
frozen upstream head (tree hash `a6bfc249…`).
