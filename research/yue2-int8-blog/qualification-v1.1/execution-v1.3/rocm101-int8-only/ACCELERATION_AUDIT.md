# ACCELERATION_AUDIT — execution-v1.3 (living)

Formal B path verified so far:
- `SGLANG_YUE2_INT8=1`, `SCOPE=all`, `LM_HEAD=0`, `KEEP_BF16=*.v,17.down,9.down,16.down`, `FUSED_QUANT=1`
- 165 patched modules, 165 delta weight tensors, 165 weight-scale tensors; `quant_dispatch.mode=fused`, `fused=true`, `symbol=quantize_act_h128`, extension `12c4e7fc6b19df56`; `linear=true`, `quantize_act_h128=true` verified in live server identity and per-candidate runtime identity.
- Fresh HIP compile from clean SGLang source with new `hipcc` (ROCm 10.1.0); gfx1100 device code contains 16 × `v_dot4_i32_i8` in `gemv_int8_block_kernel`, plus `quantize_act_h128_kernel` (`INT8_ISA_VERIFICATION.json`).
- Attention: native ATen `_flash_attention_forward` with non-null GPU `seqused_k`; formal responses require `attention=flash`, `execution=cuda_graph`, `sampler=deepselect_step_graph`, `yue2_nar_fast=true`; any drift fails the candidate in `run_wsb_full.py`.
- Fast sampler: `deepselect_runnable()` uses the in-tree `sglang.kernels.ops.fast_topk_amdgpu` on ROCm (Flash Float AMD radix TopK); dedicated replay/capture + kernel audit counters are recorded in `HIP_GRAPH_VERIFICATION.json` and `ACCELERATION_AUDIT.json`.
- Fast NAR: historical/author AOT `sgl_kernel` explicitly rejects gfx1100 in `setup_rocm.py`; historical ROCm 10.1 freeze has no `sgl_kernel`; verified historical fallback is `triton_fallback` (ATen rmsnorm + Triton norm/rope + native fused SiLU-mul). Disclosed, no math change.
- VAE: legacy V1 FP32 core=1024 halo=16 MIOPEN_FIND_MODE=FAST benchmark=0; fixed-latent numeric/PCM24/timing/VRAM verification recorded in `evidence/vae/`.
- B4-Safe review (PR #44/#54): Rows=1 GEMV is the INT8 `gemv_int8_block_kernel` path already active; BF16 fused QKV/Gate-Up projections are not applied to INT8 linears (would bypass INT8 weights); fused decoder path stays disabled on ROCm (`sgl_kernel` absent) as in historical source. No new INT8 fusion algorithm was required for restoration.
- RTF recovery evidence: `RTF_RECOVERY_REPORT.md` / `PERFORMANCE_SUMMARY.json` (see below once 4/4 complete).

## Audit results (non-production audit request, same code/config)
- **HIP graph**: GraphAR `capture=True`, `eager_decode=False`, `step_mode=True`, graph type `CUDAGraph`; PyTorch replay hook counted **1,154** main-graph replays for ABC 128 + semantic 1024 + 2 transition tokens and 64 secondary NAR graph replays (total 1,218). See `HIP_GRAPH_VERIFICATION.md` and `.json`.
- **Fast Sampler**: `sglang.kernels.ops.fast_topk_amdgpu` loaded and `deepselect_runnable=True`; sampling runs inside the captured step graph (`sample_in_graph`); both ABC and semantic phases use `deepselect_step_graph`.
- **INT8 hardware**: production gfx1100 object contains 16 × `v_dot4_i32_i8` + `quantize_act_h128_kernel`; per-candidate runtime identity enforces fused dispatch and 165 modules.
