# RC7.2 — MIOpen Upstream Findings (EN)

**Target:** ROCm/MIOpen. **Status: prepared, NOT submitted.**

## 1. MIOpen DYNAMIC_HYBRID solver evaluation storm (RCA summary)

* **Symptom:** cold-start VAE decode of full-song latents spent minutes
  in MIOpen's DYNAMIC_HYBRIC solver search across the tile shapes of
  YuE2's VAE convolutions (per-shape find storms), making first-request
  latency unusable (RC7 cold 145 s; A0 VAE mean 78.4 s).
* **Fix adopted (config, not code):** `MIOPEN_FIND_MODE=2` (FAST) for the
  generation runtime — warm full-song VAE 213.3 s → 3.04 s (−98.6%),
  VAE P95 1.1 s across all tile shapes; numeric outputs unchanged
  (find-mode selects implementation, not math).
* **Scope disclosure:** FAST find is validated FOR THIS WORKLOAD
  (YuE2 VAE + AR/NAR conv shapes on gfx1100, ROCm 7.14.1 userspace). It
  is NOT claimed to be a universal default for all models.

## 2. Reproducer

* Fixed latent (frozen song latent `.npy`), same weights, VAE decode
  with/without `MIOPEN_FIND_MODE=2`, cold and warm caches, per-shape
  MIOpen logs — measurable in `scripts/rc71_perf_benchmark.py` Mode F/B3.
* Data points: cold 60.8 s (B3) vs 145.5 s (A0); warm VAE P50 1.0 s /
  P95 1.1 s (B3) vs 78.4 s mean (A0 historical).

## 3. Suggested upstream conversation

* Persist/cache DYNAMIC_HYBRIC find results across processes for
  convolution-shape-stable workloads, or provide a documented
  per-workspace find cache warm path, so first-request latency does not
  depend on an environment variable.
