# RC7.4-X PERF — Real GPU Kernel Trace Report (PERF-01)

Status: **COMPLETE — the first real GPU kernel dispatch trace of the YuE2
B3 runtime on W7900** (the gap RC7.4 left open: torch.profiler emitted no
GPU events).

## Toolchain RCA (why this was hard — the reusable knowledge)

1. `rocprofv3` from the **host** ROCm 7.2.4 cannot trace the venv torch
   (7.14.1 userspace): the venv's `libamdhip64.so.7` resolves against the
   host's older `libhsa-runtime64` (undefined `hsa_amd_vmem_export_fabric_handle`).
2. The venv ships its **own** `rocprofv3` (in `environments/<venv>/bin/`),
   but its shebang points at a *different* venv — running it against a
   mismatched target venv deadlocks at import (futex in the mixed
   rocprofiler-sdk interposition).
3. **The working recipe**: run the venv's rocprofv3 *with the target venv's
   own interpreter*: `<venv>/bin/python <venv>/bin/rocprofv3 --kernel-trace
   -f json -d OUT -- <venv>/bin/<target>`. Then the tool, the interposition
   libraries and the target share one ROCm userspace (7.14.1) and real
   kernel dispatch records appear (`buffer_records.kernel_dispatch` with
   GPU start/end timestamps, dispatch ids, grid sizes).
4. Server-process termination protocol (trace finalization is fragile):
   TERM the scheduler *children* of the profiled server, then WAIT
   (minutes) for the wrapper to convert buffers to JSON. Never SIGKILL
   (a -9 mid-flush truncates the JSON; recoverable by record-boundary
   truncation + brace repair — used successfully on the A0 trace).
5. JIT GEMV compilation cannot run under the profiler interposition
   (hipcc subprocess fails) — set `TORCH_EXTENSIONS_DIR` to the pre-warmed
   cache (`/data/yue2/rc71/jit-cache/torch-ext`) so no compile happens.

## Captured traces (frozen request: en_long, seed 831001, cot=full, ode32,
budget 9000, natural EOS; only the GEMV env differs)

| arm | trace | size | dispatches | in-window | GPU kernel time |
|---|---|---:|---:|---:|---:|
| A0 (rocBLAS, `SGLANG_YUE2_JIT_GEMV=0`) | `perf01_trace/trace_out` | 4.87 GB JSON (truncated-tail repaired) | 10,958,305 | 10.43M (247.6s window) | 107.6s (43.4% busy) |
| B3 (JIT GEMV, `=1`) | `perf01_trace_b3/trace_out` | 4.76 GB JSON (complete) | 10,720,907 | 10.12M (180.1s window) | 118.1s (65.6% busy) |

Both servers ran under identical profiler interposition. Wall-clock E2E
under profiling: A0 247.6s vs B3 184.0s. NOTE: the two arms produced
different trajectories (A0: 1499+4861 tokens; B3: 1471+3843 — the F02
trajectory-divergence phenomenon reproduced inside the profiler), so
wall-clock comparison is confounded by trajectory length; the kernel-level
comparison below is the clean evidence.

## Kernel-level A/B (the PERF-03 experiment, kernel evidence)

| stream | A0 (rocBLAS) | B3 (JIT GEMV) |
|---|---|---|
| decode linear kernels | `Cijk_Alik_Bljk…` GEMM kernels, mean 120.5µs (p50 83µs), ~56% of GPU time | `gemv_bf16_kernel`, mean 45.1µs (p50 27.6µs), 37.8% |
| attention (`attn_fwd.kd`) | 150.1µs mean | 212.4µs mean (incl. NAR long-KV calls) |
| big NAR/VAE GEMMs (Cijk 128x128x16) | — | 16.3s (13.8%) |
| elementwise/reduction soup | ~20% | ~14% |

**The JIT GEMV kernel is 2.7× faster per call than the rocBLAS GEMM path
for the same batch-1 decode shapes** — the kernel-level confirmation of
the B3 GEMV choice (first time measured on real traces).

## Deliverables

- `KERNEL_RANKING.json` (both arms, top-40 with counts/means/p50/max)
- `KERNEL_BOTTLENECK_RANKING.csv`
- `AR_ROOFLINE_ANALYSIS.md`
- raw traces on /data (too large for git; hash-manifested)
