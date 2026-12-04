# C11 Statistical Errata — percentile interval mislabelling in RC7.2/RC7.3-B paired bootstrap analyses

- Schema: `rc73c1/statistical_errata/1`
- Date: 2026-12-03
- Authority: RC7.3-C.1 C11 (this document is a versioned correction; no historical file was modified)
- Status: **ERRATUM — interval label/width corrected; every affected scientific conclusion is unchanged**

## 1. Root cause

`scripts/rc72_statistical_analysis.py::bootstrap_ci` (RC7.2, preserved) computed
10,000 sorted bootstrap replicate means and read the interval endpoints at
`boots[49]` and `boots[9750]` (0-based). With 10,000 replicates those positions
are approximately the **0.5% and 97.5%** quantiles — a **97% central interval**
— while every consumer labelled the result a "95% CI". The upper endpoint
happened to be nearly correct (P97.5 ≈ boots[9750]); the lower endpoint sat at
P0.5 instead of P2.5, so every historical interval was **wider on the low side**
than a standard two-sided 95% percentile interval.

The corrected module `scripts/rc73c1_statistics.py` (this mission, versioned,
14 regression tests) computes the standard 95% percentile interval with lower
quantile 0.025 and upper quantile 0.975 (linear-interpolation empirical
quantiles), keeping the bootstrap protocol otherwise identical: 10,000
iterations, seed 20261202, per-prompt selected-candidate pairs (192 pairs).

## 2. Affected results and corrections

All numbers below were recomputed on the original host from the verified raw
data (192 Q3O receipt pairs, byte-identical audio across arms; 384 PER rows;
RC5.1 384-row CSV recovered from the historical path). Historical aggregates
replay bit-exactly before any corrected value is reported (fail-closed).

### 2.1 Q3O same-audio paired effect (legacy 30 s truncation vs corrected full audio)

| Quantity | Historical (as published) | Corrected (this erratum) |
|---|---|---|
| mean delta | +0.336001 | +0.336001 (unchanged) |
| flips | 73 up / 14 down / 105 unchanged | unchanged |
| legacy / corrected means | 4.363322 / 4.699324 | unchanged |
| interval | "[95% CI] +0.188308 … +0.460358" (actually ~97% central) | **95% percentile CI [+0.221627, +0.460358]** |
| conclusion | excludes zero | **still excludes zero — unchanged** |

### 2.2 PER cross-campaign paired macro effect (RC5.1 minus RC7.1; positive = RC7.1 better)

| Quantity | Historical (as published) | Corrected (this erratum) |
|---|---|---|
| mean delta | -0.001223 | -0.001223 (unchanged) |
| interval | "[95% CI] -0.021009 … +0.010002" (actually ~97% central) | **95% percentile CI [-0.015426, +0.010002]** |
| conclusion | includes zero | **still includes zero — unchanged** |

The same analysis was also published with the opposite sign convention
(RC7.1 minus RC5.1, mean +0.001223) as "95% CI [-0.0132, +0.0155]" in the RC7.2
PER root-cause report and final report; the sign-reversed corrected interval is
**[-0.010002, +0.015426]**, also still including zero.

### 2.3 Not affected

- All point estimates (five-metric scoreboard values, micro PER
  13,498/155,111 = 8.702155%, flip counts, means).
- The official micro PER and the paired macro effect remain explicitly distinct
  statistics (token-weighted ratio vs per-prompt mean of differences); this
  erratum does not merge them.
- The pre-registered RC7.1 20-prompt pilot statistical gates (PER/MuLan/AMC/Q3O
  FAIL at n=20) are preserved verbatim; they were computed with tolerance gates,
  not bootstrap intervals, and their disposition is unchanged.
- The +23.93% same-denominator throughput figure is a performance-denominator
  adjudication, not a statistical interval claim.

## 3. Independent verification

- **Quantile algorithm cross-check:** `numpy.quantile` applied to the same
  bootstrap distribution agrees with the project implementation to 0.0 absolute
  difference (both linear-interpolation empirical quantiles).
- **Independent RNG sensitivity:** a NumPy PCG64 `default_rng` resampling
  (seed 20261203, vectorised integer indexing — a different RNG family from
  Mersenne Twister) yields Q3O 95% CI [+0.221913, +0.460726] and PER 95% CI
  [-0.015199, +0.010320]. Differences from the main analysis are ≤ 0.00037
  (Q3O bootstrap SE 0.0603) and ≤ 0.00032 (PER bootstrap SE 0.0065) — within
  Monte-Carlo quantile estimation error, and both preserve the
  exclude/include-zero conclusions.
- **BCa sensitivity (supplementary, not the pre-registered main analysis):**
  Q3O BCa 95% [+0.247722, +0.512649] (excludes zero); PER BCa 95%
  [-0.032869, +0.004858] (includes zero). Conclusions again unchanged. The PER
  BCa interval shifts because the delta distribution is lumpy (many near-zero
  ties plus the prompt-120 outlier), which is exactly why BCa is reported only
  as sensitivity, never as the headline.

## 4. Reading guide for historical documents

Historical reports (RC7.2 `FINAL_REPORT_ZH.md`, `04_PER_ROOT_CAUSE_REPORT.md`,
`07_AUTHOR_REVIEW_PACKAGE_EN.md`, RC7.3-A `RC73_A_REPORT.md`, RC7.3-B
`B02_STATISTICAL_RECOMPUTATION.json`) are **preserved unmodified** as the
records of what was computed at the time. Wherever they say "95% CI" for a
paired bootstrap interval produced by `rc72_statistical_analysis.bootstrap_ci`,
read the corrected values from §2 of this erratum and
`reports/w7900_rc7_3_c1/C11_SCIENTIFIC_STATISTICS/`. No historical file was
edited, regenerated or deleted.

## 5. Entry point added to current documentation

`README.md` now carries a pointer to this erratum next to the RC7.3-B status
paragraph so a reader of the current README reaches the corrected interval
semantics in one hop.
