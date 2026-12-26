# INT8_ISA_VERIFICATION — gfx1100 DOT4 hardware INT8 path

- **Status**: PASS
- **Artifact**: fresh ROCm 10.1 compile of `block_int8_gemv.hip` → `torch_extensions/yue2_int8_block_gemv_12c4e7fc6b19df56/block_int8_gemv.cuda.o` / `.so`.
  - object SHA-256: `946dcaefd684465793b0adb00c6dd03a043223ca14d3dc0f3b85bea8a88c8c39`
  - shared library SHA-256: `9ac23b5ea1bc447063df5da6bcabc6f872a6392d5a0e55d8a5c961f0c2f8c78f`
  - extracted gfx1100 device code object SHA-256: `c73079e0ee7784593968e38369b1b4deadd1a145b6c637286d71db16936a65c9`
- **Disassembly** (`llvm-objdump -d` on the extracted `hip-amdgcn-amd-amdhsa--gfx1100` ELF):
  - `gemv_int8_block_kernel` present: **True**
  - `quantize_act_h128_kernel` present: **True**
  - hardware INT8 dot-product instructions: **16 × `v_dot4_i32_i8`** (`{"v_dot4_i32_i8": 16}`)
- **Model dispatch**: server identity reports 165 INT8-patched linear modules, 165 weight + 165 scale tensors, `quant_dispatch.mode=fused`, `fused=true`, `symbol=quantize_act_h128`, extension version `12c4e7fc6b19df56`, `linear=true`, `quantize_act_h128=true`. Arm B requires fused dispatch and 165 modules in `finalize_wsb_candidate.py` (fails closed otherwise).
- **Quantization contract**: disabled mode never launches fused symbols; `max(amax, 1e-8)/127` shared between HIP and Python; keep-bf16 `*.v,17.down,9.down,16.down`; LM head BF16; prefill BF16; NAR/VAE unchanged.
- **Note**: independent WMMA probes are not used as evidence of formal model dispatch; this verification uses the exact production extension build and per-candidate runtime identity plus GPU kernel trace evidence in `ACCELERATION_AUDIT.md`.
