# Windows HIP build and runtime boundary

1. The installed ROCm core wheel compiles the standalone AOT probes. `buildhip.cmd` against the same wheel reached GGML CMake and failed because `hip-config.cmake` was absent. The official AMD standalone development archive provided the CMake packages, headers and link libraries.
2. The shell sandbox denied execution of the archive compiler; the signed compiler reported its version under an approved execution. That control distinguishes the observed sandbox restriction from a host App Control finding. Host policy, driver and OS settings were untouched.
3. With the development archive and original GGML gitlink, `ggml-cuda.cu:6453` failed with undeclared quant identifiers `q4_0`, `q8_0`, `f16`, `bf16`. The existing Windows commit `3772a411…` carries unquoted feature tokens through CMake/hipcc and stringifies at the point of use. `39927eae…` also drops an unused `winevt.h` include. The same `buildhip.cmd`, gfx1151, native HIP, Flash Attention and default quant configuration then built through all 207 Ninja steps. [Pinned portability delta](https://github.com/AIwork4me/ggml/compare/f3fbd7a8c89157ff376d44638f60c4bef792d0a2...39927eae359a6a57118c179e63287d699627fb20)
4. The GGML `ggml-hip.dll` COFF `.hip_fat` section enumerates `hipv4-amdgcn-amd-amdhsa--gfx1151`. `llvm-objdump --offloading` cannot extract COFF in this LLVM build. `llvm-objcopy --dump-section` followed by `clang-offload-bundler --type=o --list` worked. The standalone probe additionally unbundled and confirmed the AMDGPU ELF target flag `0x4a` for gfx1151.
5. The installed PyTorch can allocate a gfx1151 tensor. The first `fill_` fails with `hipErrorInvalidImage` under the wheel HIP DLL, and explicit System32 preload for the Torch-only control ends at `hipLaunchKernel` with `0xc0000005`. The standalone compiler-produced integer probe and the GGML engine succeed with the System32 DLL. The controls establish a PyTorch execution failure for this host and configuration. Exact binary/driver incompatibility inside the affected loader remains open. MIOpen is present in the wheel and build metadata, with no confirmed PyTorch VAE convolution execution in this mission.
6. `GGML_SCHED_DEBUG=2` alone produced no VAE scheduler trace because `yue2_ggml_log` dropped every DEBUG record. The opt-in diagnostic patch keeps default log filtering and permits debug output with `YUE2_GGML_DEBUG=1`. The traced fixed VAE decode produced one split on `ROCm0` and bitwise identical PCM against the untraced HIP run.

## Actual runtime mapping observed in the Q8_0 CLI process

| Module | Loaded origin | SHA-256 |
|---|---|---|
| `amdhip64_7.dll` | `C:/Windows/System32` | `80adba60ca14464e8e4e336ba60a315a175ef516b9e08b41f0dabbc483991165` |
| `hipblas.dll` | Downloaded SDK `bin` | `8476fea1fcd26b992a185aa75354ed83cbafe252b4cfa4b28b880cd715eb98c4` |
| `rocblas.dll` | Downloaded SDK `bin` | `322261589af8c3cbde8a1608b453daff8d193cbf554430f1462cbf4334fd78c9` |
| `libhipblaslt.dll` | Downloaded SDK `bin` | `56f57e8653ce9924c66b4290b0b4ac3d1dc34d021857811a388a6d2d085ffa16` |
| `ggml-hip.dll` | Mission baseline executable directory | `6d6cd8c103a3f97acec90d6c7039fdd0bfc4f813d3e0be925e509ac7f5e150f9` |

DLL loading confirms the binary closure for this process. Operator-level dispatch requires graph or kernel evidence.
