# YR-PERF-1.3 research summary

Physical gfx1151 ROCm execution is established in WSL2. A pinned AOT code object passed on both Windows and WSL2, and the WSL2 PyTorch profile verified FP16/BF16/INT8 MatMul, SDPA, Conv1D/ConvTranspose1D, and a learned BF16 YuE2 linear subgraph. The host launch-plus-sync median across three rounds was 24.55 µs on Windows and 74.765 µs in WSL2 with different HIP runtimes.

The frozen Windows Native HIP baseline produced 74.879 seconds of audio in 112.082 seconds cold and reproduced the historical WAV hash. The preregistered natural Chinese request produced 166.639 seconds in 291.718 seconds. The English request produced 222.959 seconds in 446.295 seconds, outside the target duration interval. A synthetic 4500-token Windows decode ran at 13.654 ms median per call.

Same-source GGML Q8_0 on WSL2 produced the same 74.879-second workload in 90.701 seconds cold, with byte-identical ABC and Semantic outputs and different PCM16. The BF16 pair took 186.271 seconds on Windows and 153.811 seconds in WSL2 for 68.199 seconds of audio. The prior matching Windows BF16 WAV took 149.155 seconds. Stack components and measurement sessions vary across these comparisons.

The pinned author wrapper leads to AMD radix TopK in Flash Float PR #38. With a local SDK discovery compatibility patch, fast_topk_v3 reached 1.41× and 3.28× versus the local torch.topk at the two public B=1, k=512 shapes. Selection failed on equal-ranking synthetic controls whose range exceeded 255 and recovered when the same ranking was compressed into the supported domain. The upstream SGLang PR describes a 40-second song, and the reported 180-second/78-second case remains unverified. The tested AMD wheel index did not resolve the source manifests' Torch 2.14.1 pin.

The Windows VAE full-context control reproduced the same WAV in four 4500-frame trials and rejected the 7501-frame input at admission. The strict tiled equality and engineering recovery gates remain open. See the [Chinese technical report](FINAL_REPORT_CN.md) and [qualification ledger](../../../research/windows_gfx1151/yr_perf_1_3/QUALIFICATION_GATE_LEDGER.json).
