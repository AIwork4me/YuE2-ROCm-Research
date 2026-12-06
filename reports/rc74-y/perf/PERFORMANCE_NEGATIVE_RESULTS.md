# Performance Negative Results

* **No 1.5x / 2x realtime candidate was produced.** Fresh full-song HTTP
  client E2E: S3 0.9780 RTF (1.022x realtime), S0
  1.1116 RTF (0.900x). The gap to 1.5x/2x is honest.
* **Step graph is not measurable on gfx1100.** DeepSelect/fast_topk is
  unavailable; the historical graph numbers were stale-prefill artifacts.
* **No graph-safe sampler/batched decode** was admitted; `sgl_kernel` is not
  available on this ROCm stack.
* **Semantic AR is the critical path (~75%)** and is memory-bandwidth bound:
  each decode step reads the model weights; rows1 GEMV is already used.
  Kernel-level micro-optimizations cannot close a 1.5x end-to-end gap alone.
* **rocprofv3 trace is BLOCKED**: host rocprofv3 1.1.0 cannot attach to the
  wheel-bundled ROCm 7.14.1 runtime (`undefined symbol
  hsa_amd_vmem_export_fabric_handle, version ROCR_1`). No profiler numbers are
  reported as performance. Stage timings come from the production HTTP path.
