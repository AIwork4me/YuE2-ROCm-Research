# FLASH_ATTENTION_VERIFICATION — native ATen varlen FlashAttention

- **Status**: PASS — native `torch.ops.aten._flash_attention_forward` accepts a non-null GPU `seqused_k` tensor on ROCm 10.1.0 / PyTorch 2.14.0+rocm10.1.0 (AOTriton gfx11xx images loaded from the isolated `amd-torch-device-gfx110x` wheel).
- **Correctness probe**: batch=2, capacity=32, used lengths [5,11], HQ=8/HKV=2/HD=64 bf16.
  - max abs diff vs manual reference: `0.004307`; mean abs diff: `0.000723`
  - tail-poisoning invariance (unused KV slots set to 100 / -1000): max output diff `0.0` (zero leakage)
- **Historical fallback eliminated**: clean SGLang checkout (`5a105f03…` + patch 0001) contains no `flash_sliced`, no SDPA/eager fallback selection and no `SGLANG_YUE2_ROCM_ATEN_FLASH` switch; `GraphAR` auto-selects `flash` when `seqused_k` is in the schema on ROCm.
- **Formal generation receipt fields**: expected `attention=flash` in both ABC and semantic timing; `run_wsb_full.py` rejects any other value (`attention_not_flash`).
- **Verifier**: `verify_rocm101_runtime.py` check `native_flash_attention_seqused_k`; evidence `evidence/ENVIRONMENT_VERIFICATION.json`.
