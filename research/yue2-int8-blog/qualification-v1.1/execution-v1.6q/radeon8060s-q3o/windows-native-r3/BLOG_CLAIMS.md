# Blog-ready claims (each backed by the cited evidence file)

* Radeon 8060S (gfx1151), Windows 11 26300.10251, AMD driver 32.0.22032.6002, PyTorch 2.12.0+rocm7.14.1 / ROCm-HIP 7.14.60850: Qwen3-Omni-30B-A3B-Instruct BF16 (62 GB, no quantisation) ran with 42/48 MoE layers GPU-resident and 6 layers streamed from mmap, and scored 384/384 songs — WINDOWS_ENVIRONMENT.json, Q3O_COVERAGE.json, Q3O_MEMORY_PLACEMENT.json
* GPU memory: 80 GiB allocated / 85.5 GiB WDDM committed without degradation (canary OK at every level, bf16 GEMM up to 35 TFLOPS) — Q3O_WINDOWS_MEMORY_BUDGET.json
* Numerical audit: 8 fresh processes x 30 repetitions x 76 CPU-referenced checks pass; fused SDPA kernels unusable, MATH backend correct — WINDOWS_PLATFORM_BASELINE.json, fused_sdpa_probe.json
* Audio tower on real songs vs CPU bf16: rel_l2 0.0168, 0.0168 — Q3O_AUDIO_ENCODER_VALIDATION.json
* WildSongBench on YuE2 INT8 (All 384): PER 17.755349 %, SongBench 6.709830, MuQ-MuLan 0.501164, AllMusicCaps 0.405755, Q3O 4.702172; Selected 192: PER 8.410751 %, SongBench 6.720979, MuQ-MuLan 0.503760, AllMusicCaps 0.409897, Q3O 4.709890 — WSB_FIVE_METRICS_SUMMARY.json
* Cross-device (same audio, W7900D v1.3 vs 8060S R3): n=223, exact agreement 177, mean |d| 0.062591; strict equivalence NOT claimed — Q3O_CROSS_DEVICE_COMPARISON.csv
* Full 30B thinker, GPU bf16 vs CPU bf16 on the frozen B_p020_c1 inputs (7 teacher-forced steps): greedy token identical at every step, top-5 identical in PENDING/7 steps, logit cosine >= PENDING — Q3O_THINKER_GPU_VS_CPU.json
* Throughput: mean 137.3 s inference per song (greedy, up to 1024 tokens, full audio) — Q3O_RUNTIME_384.csv

