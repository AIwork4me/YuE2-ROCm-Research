# RC7.5 F01.2 — Native ROCm vLLM ASR recovery

## Result

`NATIVE_ROCM_VLLM_ASR_RECOVERED_AND_EXECUTED`

* Engine: **vLLM 0.19.1+rocm724** built from the pinned v0.19.1 source
  (`/data/yue2/src/vllm-0.19.1`) against torch **2.10.0+rocm7.14.1**, HIP
  7.14.60850, gfx1100.
* Venv: `/data/yue2/environments/per-asr-vllm`.
* Model: Qwen/Qwen3-ASR-1.7B @ `7278e1e70fe206f11671096ffdd38061171dd6e5`
  (all 11 files SHA-verified in `ASR_RUNTIME_IDENTITY.json`).
* Platform: `vllm.platforms.rocm.RocmPlatform` registered directly because the
  container's `amdsmi` package is importable only via
  `.../_rocm_sdk_core/share/amd_smi` and the probe falls back to
  `UnspecifiedPlatform` otherwise. Disclosed workaround, no math change.
* Decoding: greedy, `max_new_tokens=4096`, seed 0, qwen_asr audio loading and
  1200 s chunking, `qwen_asr.parse_asr_output`, official 4 repeats.

## Build obstacles and resolutions (all disclosed)

1. PyPI vLLM wheel is CUDA-only (`libcudart` NEEDED) → source build for ROCm.
2. GitHub clone through the direct route drops TLS; `gh-proxy.org` rewrite used.
3. `kernels` requires `huggingface-hub>=1.32` while `qwen-asr==0.0.6` pins
   `transformers==4.57.6` (`huggingface-hub<1.0`) → `kernels` entry point
   removed from the build env; not used by Qwen3-ASR.
4. `cmake` not on PATH → pinned CMake 4.5.1 in the venv.
5. Triton v3.6.0 full clone too slow → extracted only
   `python/triton_kernels/triton_kernels` from the pinned tag tarball and set
   `TRITON_KERNELS_SRC_DIR` (vLLM's own supported override).
6. `LD_LIBRARY_PATH` must include the Python 3.12.11 runtime `lib/` for ctypes.

## Physical evidence (8 official prepared MP3s, same audio)

| candidate | vLLM chars ×4 | caps | empties |
|---|---|---:|---:|
| 022_r0 | 505/505/505/505 | 0 | 0 |
| 022_r1 | 505/505/505/505 | 0 | 0 |
| 031_r0 | 267×4 | 0 | 0 |
| 031_r1 | 271×4 | 0 | 0 |
| 101_r0 | 1796/1771/1771/1771 | 0 | 0 |
| **101_r1** | **2118×4** | **0** | **0** |
| 120_r0 | 726×4 | 0 | 0 |
| **120_r1** | **empty×4** | 0 | **4** |

Official selected PER: **14.921%** (four extreme prompts) vs official
same-prompt 14.323% (+0.60 pp) and transformers batch1 22.671% (−7.75 pp).
Second process reproduces all 8 selected values exactly and the same winners.

## Identity

Run identity (model file hashes + preprocessing + decoding + manifest):
`15e4df6e864279214064aadaeb492de3a4e2ad285b9838967cc977f50f4607e5`
(first run) and `da82c64c79ee0187b1d6ec35816650a2a1a168aa2f30ea183224fe601813c0b9`
(rep2; only manifest hash differs). Driver SHA
`b9f5dc79de18387b698fe672e62db4b7f72347e6938c34b3e9fc67be6a1e2ee9`.

## Not claimed

vLLM 0.19.1 is not the official 0.14.0; there is no CUDA reference run.
`CUDA_CROSS_VENDOR_EQUIVALENCE_NOT_ESTABLISHED`.
