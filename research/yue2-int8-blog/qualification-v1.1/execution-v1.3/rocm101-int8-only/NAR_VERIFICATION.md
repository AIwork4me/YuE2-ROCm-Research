# NAR_VERIFICATION — Fast NAR backend

- **Formal path**: session-fast NAR borrowing the AR KV cache (`yue2_nar_fast=true`), ODE 32-step midpoint retained unchanged.
- **Backend in restored ROCm 10.1.0 environment**: `triton_fallback`.
  - `python/sglang/kernels/aot/setup_rocm.py` in pinned SGLang `5a105f03…` explicitly exits on unsupported architectures: only `gfx942`, `gfx950`, `gfx1250`, `gfx1151` are accepted; **gfx1100 is not supported by the author's AOT sgl_kernel build**.
  - Historical ROCm 10.1 `pip_freeze.txt` contains no `sgl_kernel` package either; the historical verified environment therefore also ran the in-tree fallback (`rmsnorm`/`fused_add_rmsnorm` via ATen `F.rms_norm`, `fused_qk_norm_rope_` via Triton kernel, fused SiLU-mul via native ops).
  - The fallback is deterministic and keeps the exact bf16 contracts; no protocol change.
- **Historical compatibility**: RTF recovery replay uses unchanged prompt/seed/budget; NAR segmented timings and final audio hashes are compared to historical `B_p183_c0/c1`, `B_p059_c0/c1` in `RTF_RECOVERY_REPORT.md`. No new unverified optimization blocks formal evaluation.
- **AOT vs fallback disclosure**: no AOT gfx1100 build is claimed; no Triton fallback is mislabeled as AOT. `runtime_fingerprint` records `nar_backend=triton_fallback`.
