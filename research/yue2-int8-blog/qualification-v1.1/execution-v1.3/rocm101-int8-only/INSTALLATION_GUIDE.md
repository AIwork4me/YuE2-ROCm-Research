# INSTALLATION_GUIDE — reproducible ROCm 10.1.0 generator environment

## One-command install
```bash
export YUE2_ROCM101_ROOT=/path/to/yue2-rocm101
bash install_rocm101.sh "$YUE2_ROCM101_ROOT" [--wheelhouse /path/to/offline/wheelhouse]
source activate_rocm101.sh
```
`install_rocm101.sh`:
1. Creates a Python 3.12 venv **without** `--system-site-packages`.
2. Clears inherited `PYTHONPATH`, `LD_LIBRARY_PATH`, `ROCM_*`, `HIP_*`, `HSA_OVERRIDE_GFX_VERSION` variables.
3. Installs exact pinned packages from `https://stable.repo.amd.com/rocm/whl-next/` (or local wheelhouse + `wheel_manifest.json` / `pypi_wheel_manifest.json`):
   `rocm[libraries,device-gfx1100]==10.1.0`, `rocm-sdk-core/devel/libraries/device-gfx1100==10.1.0`,
   `rocm-bootstrap==0.3.0`, `torch[device-gfx1100]==2.14.0+rocm10.1.0`,
   `torchvision[device-gfx1100]==0.29.0a0+rocm10.1.0`, `torchaudio==2.11.0.3+rocm10.1.0`,
   `triton==3.8.0+git669b31ac.rocm10.1.0`, `amd-torch-device-gfx1100==2.14.0+rocm10.1.0`,
   **`amd-torch-device-gfx110x==2.14.0+rocm10.1.0`**, `amd-torchvision-device-gfx1100==0.29.0a0+rocm10.1.0`.
4. Installs the pinned generator dependency closure from `requirements-generator.lock` if `YUE2_REQUIREMENTS_LOCK` is supplied (exact historical versions; see lock file).
5. Runs `rocm-sdk init` to expand devel headers/libraries and link gfx1100 device files.
6. Fails closed unless `torch==2.14.0+rocm10.1.0`, HIP starts with `7.16`, torchvision/torchaudio/triton match, CUDA is absent and `torch.cuda.get_device_properties(0).gcnArchName` starts with `gfx1100`.

## Activate and verify
```bash
source activate_rocm101.sh
source env_v13.sh   # edit/export host aliases for model/eval/source paths
python verify_rocm101_runtime.py --out evidence/ENVIRONMENT_VERIFICATION.json
python scripts/preflight_rocm101.py
```
`activate_rocm101.sh` removes old search paths and points caches at the new isolated tree:
`TORCH_EXTENSIONS_DIR`, `TRITON_CACHE_DIR`, `MIOPEN_USER_DB_PATH`, `MIOPEN_CUSTOM_CACHE_DIR`, `XDG_CACHE_HOME`.

## Evaluator environment (independent)
- Frozen WildSongBench evaluator `2026.09.09.2` lives at `WSB_EVAL_ROOT` with pinned standalone Python 3.12.11 (metrics/eval) and Python 3.10.18 (key/madmom) plus frozen asset hashes.
- Recreate with `scripts/setup_evaluator_env_rocm.sh <evaluator_root> <python3.12.11> <pypi_index> <rocm101_eval_site_packages>`; the fourth argument is mandatory and is written to `_system_site.pth`. Never use `/usr/local/lib/python3.12/dist-packages` or `/opt/venv`.
- The evaluator's ROCm 10.1 runtime is an independent hard-linked copy of the pinned torch-family site-packages; installing evaluator packages cannot overwrite the generator's PyTorch.
- `requirements-evaluator.lock` records torch-family override plus frozen evaluator locks. Runtime preference: native ROCm vLLM for PER; if unavailable, the frozen evaluator's Transformers ROCm engine is used and explicitly disclosed as `transformers-rocm-fallback`.

## Validation checklist (fail-closed)
- All eight `verify_rocm101_runtime.py` checks PASS.
- `DYNAMIC_LIBRARY_AUDIT.json`: zero `/opt/rocm*` or `/opt/venv` libraries mapped.
- `INT8_ISA_VERIFICATION.json`: gfx1100 device code object contains `v_dot4_i32_i8` in `gemv_int8_block_kernel` and `quantize_act_h128_kernel`.
- Fresh extension build.ninja references only `_rocm_sdk_devel/bin/hipcc` and `_rocm_sdk_core/_rocm_sdk_libraries` paths.
