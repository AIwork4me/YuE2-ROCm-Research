# NUMERICAL_QUALIFICATION — honest status (execution-v1.3)

- **Fresh restored-runtime activation numerics** (`evidence/performance/activation_numerics.json`, 16.7 s, 2,310 real decode linear calls, 165 modules, K=2048/6144, fused dispatch `quantize_act_h128`):
  - hardware GEMV with identical quantized inputs: **bit-exact 1.0 agreement across 165 modules** (max abs diff 0.0, relative L2 0.0).
  - scale contract `max(amax,1e-8)/127` and edge-scale tests: PASS (`scale_max_rel_diff` ≤1.06e-7).
  - quantized-code exact agreement: 0.999882 (726 mismatches out of 6,164,480 codes; max code diff 1) — expected bf16 rounding-order difference.
  - dequantization relative L2 max: **0.002320 > 1e-4 threshold → `dequant_rel_l2_ok=false`**.
- **Exact output-level reproduction**: the 4 historical RTF replay candidates produce **bit-identical FLAC and PCM24 int32 hashes** to historical ROCm 10.1 qualification outputs; token sequences/stop reasons identical.
- **Forced replay R/B historical evidence** (`qualification-v1.1/evidence/performance/forced_replay_R_B.json`, original ROCm 10.1 host): top-1 match 0.9489 (<0.99 threshold), relative L2 max 0.0735 (>0.01 threshold). No fresh R-arm formal run is performed (new R jobs = 0 by protocol); this is retained as disclosed historical numerical qualification evidence, not silently re-labeled PASS.
- **Verdict**: INT8 is **not bit-lossless** against BF16/Python reference thresholds; gates `NUMERICS` remains **FAIL** and no lossless INT8 claim is made. Functional/audio reproduction and hardware GEMV exactness are separately evidenced.
