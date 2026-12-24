# VAE_VERIFICATION — official legacy VAE V1 FAST

- **Status**: PASS
- **Weights**: `m-a-p/YuE2-Vae-legacy` rev `b54118f0…`; SHA-256 `b6d283628913bb41145ba99e2314eef613905ee95f690eb70e8212d5f4965044`; config SHA-256 `a5053282e619d241155769b9b26751a5badd1f5644707ea3ebb0c6ed849a038c`; `release_variant=legacy`.
- **Contract**: FP32, core=1024, halo=16, `MIOPEN_FIND_MODE=FAST`, `SGLANG_USE_ROCM_CUDNN_BENCHMARK=0`, isolated MIOpen cache under restored ROCm 10.1 tree.
- **Fixed real latent replay**: candidate `B_p059_c0` latent (5922 frames → 236.878667 s audio), fresh ROCm 10.1 venv / PyTorch `2.14.0+rocm10.1.0` / HIP `7.16.26385`:
  - steady GPU decode median **2.7897 s**, CPU-path decode 2.8184 s, FLAC write 0.4721 s, cold first call 4.367 s (MIOpen cache warm from RTF replay)
  - torch peak reserved 11.10 GiB, sysfs peak 42.77 GiB
  - worker FLAC SHA-256 `10b1fbdcce5e0f6e6c3d460c4dd8d8876d63767ba6ed656d29f4ad792d2fe70e` equals formal candidate `B_p059_c0/audio.flac` SHA-256 exactly; PCM24 int32 arrays bit-identical (`True`), finite samples only.
- **Boundary frames 1023/1024/1025**: all finite, correct shapes/audio lengths (40.918667 / 40.958667 / 40.998667 s); decode tiled once ~0.47-0.49 s steady.
- Evidence: `evidence/vae/VAE_V1_FAST_VERIFICATION.json`; raw worker `worker_result.json` retained locally (alias path) and hashes published.
