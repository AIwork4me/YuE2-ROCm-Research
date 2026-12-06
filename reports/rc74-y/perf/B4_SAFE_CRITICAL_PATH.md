# B4-Safe Critical Path (fresh full-song pilot)

Eight matched full songs (130–270 s), identical audio S0/S3.

| stage | S3 mean seconds | share |
|---|---:|---:|
| ABC AR | 36.31 | 16.1% |
| Semantic AR | 168.77 | 74.8% |
| NAR + VAE (residual) | 20.45 | 9.1% |
| total server inference | 225.52 | 100% |

Aggregate HTTP client E2E: S0 2050.6s vs S3
1804.2s on 1844.9s of
audio → speedup 1.1366x, S3 RTF
0.9780 (1.022x realtime).

**Bottleneck:** semantic AR decode. Each step reads the 3B weights
(~7.2 GB bf16); at 19.5 ms/token this is ~370 GB/s, about 43% of the W7900's
864 GB/s peak DRAM bandwidth. The workload is bandwidth-bound, so kernel-level
launch savings have limited headroom; weight streaming/quantization (research,
not admitted) or larger effective batch are the structural levers.

NAR+VAE is a residual because the production server does not expose their
stage timers. Prior standalone measurements put NAR attention/GEMM and VAE at
a minority of total wall time; no claim is made from the residual alone.
