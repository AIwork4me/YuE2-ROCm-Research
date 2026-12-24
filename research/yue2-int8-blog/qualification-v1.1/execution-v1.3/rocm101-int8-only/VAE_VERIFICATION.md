# VAE_VERIFICATION — official legacy VAE V1 FAST

- **Weights**: `m-a-p/YuE2-Vae-legacy` revision `b54118f0…`; `model.safetensors` SHA-256 `b6d283628913bb41145ba99e2314eef613905ee95f690eb70e8212d5f4965044`; `config.json` SHA-256 `a5053282e619d241155769b9b26751a5badd1f5644707ea3ebb0c6ed849a038c`; `release_variant=legacy`.
- **Decode contract**: FP32, `vae_core_frames=1024`, `vae_halo_frames=16`, `MIOPEN_FIND_MODE=FAST`, `SGLANG_USE_ROCM_CUDNN_BENCHMARK=0`, FLOAT WAV server output, native FP32 clamp then PCM24 FLAC 48 kHz stereo.
- **Verification**: server identity binds VAE SHA/config/hash and finalizer rejects any non-legacy release or wrong SHA. Fixed-real-latent replay (candidate latent) with V0 reference vs V1 FAST and MIOPEN DB isolation is recorded in `evidence/vae/VAE_V1_FAST_VERIFICATION.json` (added after RTF replay; requires numeric/PCM24 parity, timing and peak VRAM).
