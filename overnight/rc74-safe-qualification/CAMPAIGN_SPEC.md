# RC7.4-SAFE MISSION — frozen scope

- Primary runtime candidate: B4-Safe = SGLANG_YUE2_JIT_GEMV=1 +
  SGLANG_YUE2_JIT_GEMV_ROWS1=1 + SGLANG_YUE2_FUSED_GEMV=1.
- Excluded from B4-Safe: step graph, new top-k backend, RNG changes,
  quantization, fast NAR, ODE reduction.
- Baseline S0: rows=4 GEMV, unfused projections, reference sampler.
- Arms: S0 (rows4), S1 (rows1), S2 (fused), S3 (rows1+fused).
- Fixed contract: official weights, cot=full, ode_steps=32, natural EOS.
- Quality pilot: official WildSongBench only; blocked if evaluator/dataset
  unavailable (no substitute scores).
- Promotion gate pre-registered before results: fixed-workload >=1.10x,
  Client full RTF >=5% better, Server RTF no regression, numerics/sample
  preservation pass, five-metric pilot complete.
