# ENVIRONMENT_RESTORATION — ROCm 10.1.0 on W7900D

## What was restored
A clean, isolated ROCm 10.1.0 user-space interpreter and Python environment was built at `alias:local-overlay/yue2-rocm101` (path supplied by `YUE2_ROCM101_ROOT`) from AMD's official Python index `https://stable.repo.amd.com/rocm/whl-next/` and pinned PyPI wheels. It does **not** inherit `--system-site-packages`, old `/opt/rocm`, or `/opt/venv` (ROCm 7.2.4).

| Component | Restored value | Historical target | Status |
|---|---|---|---|
| Python | 3.12.3 (venv) | 3.12.3 | PASS |
| ROCm userspace | 10.1.0 (`rocm`, `rocm-sdk-core/devel/libraries`, `rocm-sdk-device-gfx1100`) | 10.1.0 | PASS |
| HIP | 7.16.26385 | 7.16.26385 | PASS |
| PyTorch | `2.14.0+rocm10.1.0` | same | PASS |
| Torchvision | `0.29.0a0+rocm10.1.0` | same | PASS |
| Torchaudio | `2.11.0.3+rocm10.1.0` | same | PASS |
| Triton | `3.8.0+git669b31ac.rocm10.1.0` | same | PASS |
| Transformers | 5.17.0 | 5.17.0 | PASS |
| NumPy | 2.5.3 | 2.5.3 | PASS |
| Apache TVM FFI | 0.1.16 | 0.1.16 | PASS |
| Device kernel packages | `amd-torch-device-gfx1100`, `amd-torch-device-gfx110x`, `amd-torchvision-device-gfx1100` | same family | PASS |
| GPU | AMD Radeon PRO W7900D, gfx1100, 48 GB | same | PASS |
| OS / kernel | Ubuntu 24.04.4 LTS / 6.8.0-79-generic | Ubuntu 24.04.5 / 6.8.0-79-generic | compatible (host-managed image minor diff disclosed) |
| Host amdgpu driver | platform-managed 7.1.3.31500000 | 7.1.3.31500000 | unchanged |

## Critical environment findings fixed during restoration
1. `torch[device-gfx1100]` requires **both** `amd-torch-device-gfx1100` and `amd-torch-device-gfx110x`; the latter wheel carries the AOTriton gfx11xx FlashAttention images (`torch/lib/aotriton.images/amd-gfx110x`). Without it, native ATen FlashAttention failed with `hipErrorInvalidImage`. Installing the pinned `amd-torch-device-gfx110x==2.14.0+rocm10.1.0` from the same AMD index restored native FlashAttention with non-null `seqused_k` (correctness verified against a manual reference, max abs diff 0.0043 bf16, zero leakage from poisoned unused KV slots).
2. `rocm-sdk init` is mandatory after wheel install: it expands the devel payload and links gfx1100 device files so `torch.utils.cpp_extension.ROCM_HOME` points to the devel tree and fresh HIP extensions compile with the new `hipcc` (AMD clang 24.0.0git).
3. Wheel-local ROCm runtime libraries execute from the venv SDK; `LD_LIBRARY_PATH=/opt/rocm/lib` inherited from the old container was cleared in `activate_rocm101.sh`. Process `/proc/self/maps` audit shows 0 `/opt/rocm` or `/opt/venv` libraries and 101 libraries from the isolated ROCm 10.1 root.
4. Python 3.12 wheel selection for `soundfile==0.14.0` must use the `manylinux_2_28_x86_64` wheel (bundles `_soundfile_data/libsndfile_x86_64.so`), not the pure-Python shim.
5. Evaluator venvs (pinned Python 3.12.11 and 3.10.18) previously bound `/usr/local/lib/python3.12/dist-packages` or `/opt/venv`. They are now bound to a separate hard-linked ROCm 10.1 runtime tree (`alias:local-overlay/yue2-rocm101/eval-runtime/site-packages`), so evaluator packages never overwrite the generator's PyTorch and old ROCm paths are never inherited. `setup_evaluator_env_rocm.sh` was updated to require the ROCm 10.1 site-packages argument and rejects missing/old paths.

## Runtime verification (`verify_rocm101_runtime.py`)
All eight automated checks PASS (see `evidence/ENVIRONMENT_VERIFICATION.json`):
identity/gfx1100, dynamic-library provenance, GPU allocation + fp32/bf16/fp16 matmul,
fresh HIP extension compile, HIP graph capture + multi-replay value change,
Triton compile/execute, MIOpen convolution, native ATen FlashAttention with non-null
`seqused_k` and tail-poisoning invariance.

## Sources and model re-pinning
- SGLang fork clean checkout at `5a105f03787dd0e6cea184fcff3353afa9857534` + only qualification patch `0001` (no ROCm 7.2.4 `flash_sliced`/eager fallback edits).
- Flash Float JIT clean checkout at `ce4bdb51fa4361591cbd7c6a3552cfe352c2d5e0` + only qualification patch `0002`.
- Model weights reused after SHA-256 re-verification: base `1d55c42c…`, INT8 delta `20a95c25…`, legacy VAE `b6d28362…`, default VAE `807ce9d5…`; no re-download of the 70 GB Q3O judge or WildSongBench evaluator assets.
- All custom torch extensions were compiled fresh into the new isolated `TORCH_EXTENSIONS_DIR` (no `.so` reused from ROCm 7.2.4): `yue2_gemv` and `yue2_int8_block_gemv_12c4e7fc6b19df56` with `quantize_act_h128` + `linear`.

## Evaluator isolation repair discovered during first scoring
- The isolated metrics venv originally resolved `pyarrow`/`multiprocess` transitively from the old `/opt/venv` system-site path (removed). `sentence_transformers`/`datasets` therefore failed in `allmusiccaps` on first isolated run (`ModuleNotFoundError: pyarrow`). Fixed by installing pinned `pyarrow==26.0.1` and `multiprocess==0.70.19` into the isolated metrics venv (non-torch, no generator PyTorch overwrite) and recording them in `requirements-evaluator.lock`; four-candidate five-metric scoring then completed 20/20 with failures=0.
