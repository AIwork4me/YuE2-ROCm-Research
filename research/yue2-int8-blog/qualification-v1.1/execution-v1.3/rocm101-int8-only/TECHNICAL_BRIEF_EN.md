# YuE2 INT8 1.3 — Technical Brief (ROCm 10.1.0 Restored, living)

Generated `2026-12-26T04:26:33Z`. Missing values are PENDING.

- **Campaign**: `execution-v1.3/rocm101-int8-only` (arm B only; new A/R jobs = 0).
- **Hardware/runtime**: W7900D gfx1100 48GB; ROCm 10.1.0, HIP 7.16.26385, PyTorch `2.14.0+rocm10.1.0`, Triton 3.8.0+git669b31ac; runtime fingerprint `efe96c396605831c5c555abedf1e58117f71838bb93904e2390095ebad77a21b`.
- **Verification**: environment 8/8 PASS; zero ROCm 7.2.4 library contamination; native FlashAttention with non-null seqused_k; real HIP Graph capture + replay (1,154 main + 64 NAR replays); `fast_topk_amdgpu` DeepSelect step graph; 165-module fused INT8 dispatch; 16 × `v_dot4_i32_i8` in gfx1100 code object; legacy VAE V1 FAST fixed-latent PCM24 bit-identical.
- **RTF recovery**: 4/4 historical slots reproduced: RTF 1.022771 vs historical 1.016318 ; audio FLAC/PCM24 bit-identical 4/4.
- **Coverage**: generation 300/384 local (300/384 public); ASR repeats 1200/1536; candidate metric values 1500/1920; selected 149/192 (five-metric complete 149/192, values 745/960).
- **Scores (living)**: selected PER micro 17.156959% · SongBench 6.705424 · MuQ-MuLan 0.500636 · AllMusicCaps 0.416910 · Q3O 4.691769; all-candidate table in `candidate_scores_B.csv`.
- **Non-claims**: no NVIDIA/CUDA equivalence; no W7900 abbreviation; no A/B speedup claim; no native vLLM claim unless backend explicitly `native_vllm`; no lossless INT8 claim unless thresholds pass; full coverage still PENDING where denominators are open.
