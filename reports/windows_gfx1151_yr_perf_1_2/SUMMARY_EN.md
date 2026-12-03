# YR-PERF-1.2 research summary

On native Windows HIP and Radeon 8060S, two changes preserved fixed-input bytes and missed their performance gates. Q8_0 single-column QKV views removed 84 CONT nodes in a 28-layer, 96-token decode fixture. Matched P50/P95 changed from 12.4166/13.2775 ms to 12.5404/13.9474 ms. The NAR strided KV cast removed 56 nodes and preserved all 64 velocities and 32 states at 1,872 latent frames. Its matched P50 changed from 562.979 to 562.552 ms. Both remain opt-in research patches with rejected performance promotion.

Synchronized host controls exposed a main-stream/device completion gap and intermittent negative HIP events. The large-workset logical read result was 117.18 GB/s. Applicable hipBLAS throughput was measured on two shapes. Hardware DRAM counters and real device critical-path attribution remain open.

rocBLAS tracing identified Tensile F16 compute for the first shape-sensitive transposed-convolution GEMM. Holding its matrix shape at 525 columns made 319,488 matched-context outputs bitwise equal. End-to-end tiled PCM equality still fails. The independent one-graph HIP decoder matched the existing untiled 525-frame output and repeated exactly up to a 7,500-frame synthetic long input, with a 7,501-frame admission refusal. Cross-reference numerical tolerances and low-memory recovery qualification remain open.

The frozen Q8_0 and BF16 English baseline songs completed with dual EOS, 32 midpoint steps, 64 velocity evaluations, and historical waveform hashes. Cold RTF was 1.550 and 2.187, respectively. No realtime or product promotion was issued.

[Chinese report](FINAL_REPORT_CN.md) · [Windows reproduction](REPRODUCTION_WINDOWS.md)
