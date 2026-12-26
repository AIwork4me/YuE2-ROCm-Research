# SCOPE — execution-v1.3/rocm101-int8-only

**Campaign ID:** `MISSION YuE2 INT8 1.3 ROCm 10.1.0 Restored Production Candidate`

- **Single arm:** B = YuE2-3B base + published INT8 H128 delta (`039ec60a…`) + AMD HIP fused activation quantization (`quantize_act_h128`, `gemv_int8_block_kernel`).
- **New A (BF16) jobs:** 0. **New R jobs:** 0. **Mechanism jobs:** 0.
- **Formal B slots:** 384 (192 prompts × 2 candidates), frozen seeds 831001+i / 831019+i.
- **Generator runtime:** isolated ROCm 10.1.0, HIP 7.16.26385, PyTorch `2.14.0+rocm10.1.0`, Triton 3.8.0+git669b31ac, Transformers 5.17.0, clean SGLang 5a105f03+0001, Flash Float ce4bdb51+0002.
- **Protocol:** cot=full, CFG=1.0, ODE32 midpoint, context 24576, ABC≤4096, semantic≤9000, legacy VAE V1 FP32 (core=1024, halo=16, FAST, benchmark=0), 48 kHz stereo FLOAT→PCM24 FLAC.
- **Evaluation:** frozen WildSongBench 2026.09.09.2, five metrics (PER, SongBench, MuQ-MuLan, AllMusicCaps, Q3O), ASR 4 real repeats/candidate (1,536), Q3O full-length audio; fallback backends explicitly disclosed.
- **Isolation:** ROCm 7.2.4 execution-v1.2 artifacts (generation/timing/scores) are excluded from this campaign's denominators. Missing values remain `PENDING`, never zero.
- **Acceleration gates:** native FlashAttention with non-null `seqused_k`; HIP graph capture + replay counters; DeepSelect/FlashFloat AMD TopK step graph; INT8 fused dispatch (165 modules, 165 weight + 165 scale tensors) and gfx1100 DOT4 ISA; Fast NAR backend disclosed; VAE V1 FAST fixed-latent verification.
