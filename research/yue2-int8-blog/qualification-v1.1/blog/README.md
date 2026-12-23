# YuE2 INT8 1.1 on W7900D — Blog and Evidence Entry

Data commit `2cf3ec818e7e65577d4935260cf17ab9fc7b5192`; claims commit `self (commit C containing these reports; data parent D=2cf3ec818e7e65577d4935260cf17ab9fc7b5192)`.
Hardware: AMD Radeon PRO W7900D (gfx1100, 48 GB), ROCm internal comparison only.
No NVIDIA/CUDA equivalence; no "lossless" claim; human listening/MOS pending.

## Three most defensible findings (verified / bounded)

1. **Arm dispatch and kernel attribution are real and reconciled.** In HTTP graph
   replay rocprofv3 traces (96 decode steps): A has 0 INT8 GEMV/0 fused-quant launches;
   R has 16,500 INT8 GEMV/0 fused-quant; B has 16,500 INT8 GEMV/10,900 fused-quant.
   Full sanitized event exports and raw/filtered/exported reconciliation are in
   `evidence/kernel/`.
2. **Fused activation quantization and MIOpen FAST VAE materially reduce host/runtime
   overhead, but results depend on arm and workload.** Mechanism medians: ODE32 main
   A/R 0.899×,
   R/B 1.218×,
   A/B 1.094×; aux ODE2
   R/B 1.289×.
   Natural full-budget full-length group is much tighter (A/B 1.021×;
   RTF > 1 for A/R/B), so short-clip gains do not transfer unchanged to complete songs.
   VAE V1 (`MIOPEN_FIND_MODE=FAST`) cuts cold start from ~89 s to ~3.7 s and
   steady decode by ~17× on boundary_1024 (legacy/default VAE, parity within tolerance).
3. **Correctness has disclosed numerical limits.** Activation code exact agreement is
   0.999889 and same-quant GEMV is exact, but dequant
   relative L2 max 0.001674 exceeds the pre-registered
   1e-4 limit; forced replay R/B top-1 match is 0.9489
   (<99% threshold) with semantic divergence starting at step
   143.
   INT8 is not bit-equivalent to BF16 or to each other.

## Coverage and what cannot be written yet

- Mechanism formal slots: 93/93.
- WildSongBench: 10/768 candidates; ASR repeats 40/3072;
  metric results 40/3840; selected A/B 3/192 and
  2/192 (provisional).
- Q3O: 0/768, PENDING (30B frozen weights ~70.5 GB not downloaded; not run).
- Do not write full-coverage five-metric quality claims, Q3O numbers, "lossless",
  NVIDIA equivalence, MOS, or the historical 1.277× as this round's final speedup.

## Links

- [Chinese report](../FINAL_REPORT_ZH.md) · [English technical brief](TECHNICAL_BRIEF_EN.md)
  · [Methodology](METHODOLOGY.md) · [Claims](CLAIMS.csv) · [Citations](CITATIONS.md)
  · [Verdict](../FINAL_VERDICT.json) · [Quickstart](../QUICKSTART.md)
- [Scoreboard](../SCOREBOARD.md) · [Status](../STATUS.json)
- [Kernel evidence](../evidence/kernel/) · [VAE evidence](../evidence/vae/)
  · [Performance evidence](../evidence/performance/)
  · [Scoring tables](../evidence/scoring/) · [Generation ledger](../evidence/generation/)
- Figures: `blog/FIGURES/`.
