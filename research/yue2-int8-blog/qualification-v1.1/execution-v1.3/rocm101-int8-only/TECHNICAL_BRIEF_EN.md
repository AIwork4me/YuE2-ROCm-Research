# YuE2 INT8 1.3 — Technical Brief (ROCm 10.1.0 Restored, Final)

Generated `2026-12-26T16:19:14Z`. FINAL coverage complete; numerical lossless and native-vLLM claims remain explicitly blocked.

- **Campaign**: `execution-v1.3/rocm101-int8-only` (arm B only; new A/R jobs = 0).
- **Hardware/runtime**: W7900D gfx1100 48GB; ROCm 10.1.0, HIP 7.16.26385, PyTorch `2.14.0+rocm10.1.0`, Triton 3.8.0+git669b31ac; runtime fingerprint `efe96c396605831c5c555abedf1e58117f71838bb93904e2390095ebad77a21b`.
- **Verification**: environment 8/8 PASS; zero ROCm 7.2.4 library contamination; native FlashAttention with non-null seqused_k; real HIP Graph capture + replay (1,154 main + 64 NAR replays); `fast_topk_amdgpu` DeepSelect step graph; 165-module fused INT8 dispatch; 16 × `v_dot4_i32_i8` in gfx1100 code object; legacy VAE V1 FAST fixed-latent PCM24 bit-identical.
- **RTF recovery**: 4/4 historical slots reproduced: RTF 1.022771 vs historical 1.016318 ; audio FLAC/PCM24 bit-identical 4/4.
- **Coverage**: generation 384/384 local (384/384 public); ASR repeats 1536/1536; candidate metric values 1920/1920; selected 192/192 (five-metric complete 192/192, values 960/960).
- **Scores (living)**: selected PER micro 17.043279% · SongBench 6.709322 · MuQ-MuLan 0.511163 · AllMusicCaps 0.412424 · Q3O 4.683389; all-candidate table in `candidate_scores_B.csv`.
- **Remote verification**: 最终干净 checkout 固定 SHA 验证：`data_commit=ab8b5fca607dee81ec44c141856606844950c734`，files=147，validation=True，recompute=True，all_files_match=True，receipt=46f367342350a3d8ec4aca2f72bbf891ffad3fdec6813318947eaf805f1a4cc8.
- **Gates**: `{"ACCELERATION_AUDIT": "PASS", "ASR_FULL": "PASS", "BLOG_READY": "BLOCKED", "EXTENDED_EVAL": "PASS", "GEN_FULL": "PASS", "NATIVE_PER": "FAIL", "NUMERICS": "FAIL", "REMOTE_VERIFIED": "PASS", "STANDARD_EVAL": "PASS"}`; BLOG_READY remains BLOCKED because NUMERICS；NATIVE_PER are not PASS.
- **Non-claims**: no NVIDIA/CUDA equivalence; no W7900 (must be W7900D) abbreviation; no A/B speedup/non-inferiority claim; no native vLLM claim (primary ASR is disclosed `transformers-rocm-fallback`, NATIVE_PER=FAIL); no lossless INT8 claim (NUMERICS=FAIL).
