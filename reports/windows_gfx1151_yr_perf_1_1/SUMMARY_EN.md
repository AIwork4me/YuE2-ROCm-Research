# YR-PERF-1.1 research checkpoint

Physical Windows Native HIP observations on Radeon 8060S (gfx1151) locate the Semantic and NAR compute-heavy paths while preserving both EOS events and 32 midpoint steps with 64 velocity evaluations. Five complete English controls reproduced their YR-PERF-1.0 waveform hashes. Whole-graph event measurements showed material discrepancies against blocked host calls, limiting full critical-path attribution.

An author-inspired GGML BF16 adapter retained FP32 input and output. It satisfied the locked numerical fixture and regressed the actual Semantic Head slice from 0.731 to 1.395 ms P50. The default VAE mismatch independently reproduces at the first transposed-convolution GEMM. A VAE-scoped FP32 control reduced but did not eliminate the PCM seam discrepancy. The strict gate remains failed. No new realtime tier or product promotion was qualified.
