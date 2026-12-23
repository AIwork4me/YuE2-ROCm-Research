# INT8 Hardware Instruction Verification (W7900D / gfx1100)

This directory records the R2 four-layer verification separated into SOURCE, STATIC_ISA,
REAL_DISPATCH and EXECUTED_OPCODE. Static counts, kernel launch counts and dynamic instruction
counts are kept in separate columns. The formal YuE2 INT8 GEMV path uses **DOT4**, not WMMA.

## 1. Four-layer result

| Layer | Evidence | Result |
|---|---|---|
| SOURCE | `block_int8_gemv.cu` sha `07270eb53e9748ca…`, `hip_compat.h` sha `b49f2d37cd4c9229…`; `gpu::dp4a` → `amd_mixed_dot(char4,char4,int,bool=false)` → `amd_mixed_dot` char4 overload | signed INT8 × INT8 → INT32 dot product source |
| STATIC_ISA | AMDGPU ELF gfx1100 (machine 224, flags 0x41), code-object sha `fb5f8fbf05a0145b3c5c2e6d851db9bb971bd1e0dfff5d3c43c9a34188dbc7df`; exact symbol `_ZN12_GLOBAL__N_122gemv_int8_block_kernelEPKaS1_PKfS3_P14__hip_bfloat16ii` | **16** static `v_dot4_i32_i8`; **0** `v_wmma_i32_16x16x16_iu8` |
| REAL_DISPATCH | Fresh HTTP requests under `rocprofv3` + HIP fatbin/symbol registration probe (`registry_load_A/R/B.jsonl`) | A: 0 INT8 GEMV / 19,701 BF16 GEMV; R: 16,500 INT8 GEMV / 0 fused quant; B: 16,500 INT8 GEMV / 10,900 fused quant; both A and B extensions load and register the exact symbols |
| EXECUTED_OPCODE | Exact dispatched symbol, reachable inner loop `0x2570–0x287C` (DOT4 PCs `0x2648–0x2860`), actual shapes and dispatch | **DOT4 path only**; WMMA not on this path. No PC-level dynamic trace is available, so opcode attribution is path-inferred from the reachable disassembly plus real dispatch. Dynamic instruction execution count is **UNVERIFIED** |

The formal main path does **not** use WMMA. The reported 16,500 count for R/B is a kernel-dispatch count, not an instruction-execution count. The dispatched `gemv_int8_block_kernel` has no scalar/unpacked or BF16 fallback; its inner loop loads vectors, executes four `v_dot4_i32_i8` per row group, scales with FP32 FMA, reduces, and stores BF16. The `quantize_act_h128_kernel` is separate and contains 0 DOT4 and 0 WMMA. The BF16 kernel contains 0 DOT4 and 0 WMMA.

## 2. Loaded objects and trace correlation

- B loaded extension: `alias:ext/yue2_int8_block_gemv_12c4e7fc6b19df56.so`, host .so sha256 `2d10ce6ca1b206889b03b198beb093f1c6e2765b6ab78c5e734b7b7b6f7c73e9`, extracted gfx1100 code object sha256 `fb5f8fbf05a0145b3c5c2e6d851db9bb971bd1e0dfff5d3c43c9a34188dbc7df`; downloaded/loaded object hash matches the registered build.
- A loaded extension: `alias:ext/yue2_gemv.so`, host .so sha256 `6fdf4c29a1040fc7d86a40d4ca57c5e327fea700f1c69508bf07758bdd823ef1`.
- Each arm provides the real request UUID, launcher/worker PIDs, request window, device `gfx1100`, identity digest, registered symbol handle, device symbol name and per-symbol dispatch count in `verification.json`; full dispatch event exports are under `evidence/kernel/` and fresh totals are identical to the earlier preserved traces.
- Relevant disassembly: `B_int8_gemv.disasm.txt`, `B_fused_quant.disasm.txt`, `A_bf16_gemv.disasm.txt`, and `wmma_probe_gfx1100.disasm.txt`.

## 3. Independent WMMA hardware capability and DOT4 comparison

- Hardware signed INT8 × INT8 → INT32 WMMA (`v_wmma_i32_16x16x16_iu8`) was compiled and executed on the 7900D. Boundary checks (-128×-128, 127×127, -128×127, 127×-128) and five random 16×16×64 integer tests matched CPU int32 exactly (all_exact = **true**; max absolute error 0).
- The isolated probe code object contains 9 static WMMA instructions across its two kernels and 16 static DOT4 instructions across its DOT4 kernel; the two implementations were not optimized into each other (separate symbols).
- M=1 padded WMMA wastes 15/16 of each 16×16×16 tile (93.75%). Measured on the four real YuE2 K/N shapes:

| Shape (N×K) | DOT4 GEMV µs | WMMA padded M=1 µs | DOT4/WMMA | WMMA time increase | Full linear DOT4/WMMA |
|---|---:|---:|---:|---:|---:|
| self_attn.q_proj (2048×2048) | 26.10 | 87.60 | 0.298× | +235.6% | 0.337× |
| mlp.gate_proj (6144×2048) | 38.08 | 125.78 | 0.303× | +230.3% | 0.301× |
| mlp.down_proj (2048×6144) | 34.58 | 240.66 | 0.144× | +596.0% | 0.150× |
| self_attn.k_proj (1024×2048) | 20.38 | 86.16 | 0.237× | +322.8% | 0.285× |

M>1 WMMA throughput (clearly separate from single-request M=1 latency) reached 4.13–24.86 effective TOPS for M=16/64/256 at N=2048/K=2048 and 7.04–11.73 TOPS at N=6144/K=2048; these are batched microbenchmarks, not a claim of YuE2 request speedup. Full JSON: `wmma_probe.json`.

## 4. Limitations

- No per-PC instruction trace facility was established; executed-opcode attribution is explicitly `INFERRED_FROM_REACHABLE_DISASSEMBLY_AND_REAL_DISPATCH`, not a dynamic PC trace. Dynamic instruction count is `UNVERIFIED`.
- The traces are of real HTTP requests through the formal server/graph-replay path with short 32/64-token budgets, not individual 768-slot songs; the loaded extension identity and graph-replay kernels are the same as the formal configuration.
- The isolated WMMA candidate was never mixed into formal arm B or the 768-slot denominator.

