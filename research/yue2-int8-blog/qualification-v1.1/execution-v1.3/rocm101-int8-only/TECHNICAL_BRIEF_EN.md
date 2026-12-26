# YuE2 INT8 1.3 — Technical Brief (ROCm 10.1.0 Restored, living)

Generated `2026-12-26T10:33:58Z`. Missing values are PENDING.

- **Campaign**: `execution-v1.3/rocm101-int8-only` (arm B only; new A/R jobs = 0).
- **Hardware/runtime**: W7900D gfx1100 48GB; ROCm 10.1.0, HIP 7.16.26385, PyTorch `2.14.0+rocm10.1.0`, Triton 3.8.0+git669b31ac; runtime fingerprint `efe96c396605831c5c555abedf1e58117f71838bb93904e2390095ebad77a21b`.
- **Verification**: environment 8/8 PASS; zero ROCm 7.2.4 library contamination; native FlashAttention with non-null seqused_k; real HIP Graph capture + replay (1,154 main + 64 NAR replays); `fast_topk_amdgpu` DeepSelect step graph; 165-module fused INT8 dispatch; 16 × `v_dot4_i32_i8` in gfx1100 code object; legacy VAE V1 FAST fixed-latent PCM24 bit-identical.
- **RTF recovery**: 4/4 historical slots reproduced: RTF 1.022771 vs historical 1.016318 ; audio FLAC/PCM24 bit-identical 4/4.
- **Coverage**: generation 348/384 local (348/384 public); ASR repeats 1392/1536; candidate metric values 1740/1920; selected 173/192 (five-metric complete 173/192, values 865/960).
- **Scores (living)**: selected PER micro 16.750004% · SongBench 6.707770 · MuQ-MuLan 0.506329 · AllMusicCaps 0.415123 · Q3O 4.708503; all-candidate table in `candidate_scores_B.csv`.
- **Non-claims**: no NVIDIA/CUDA equivalence; no W7900 abbreviation; no A/B speedup claim; no native vLLM claim unless backend explicitly `native_vllm`; no lossless INT8 claim unless thresholds pass; full coverage still PENDING where denominators are open.
