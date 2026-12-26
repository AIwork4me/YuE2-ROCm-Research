# MISSION YuE2 INT8 1.3 — ROCm 10.1.0 Restored Production Candidate

- **Campaign**: `execution-v1.3/rocm101-int8-only`
- **Campaign ID**: `MISSION YuE2 INT8 1.3 ROCm 10.1.0 Restored Production Candidate`
- **Hardware**: AMD Radeon PRO W7900D (gfx1100, 48 GB), Ubuntu 24.04 Linux, kernel 6.8.0-79-generic
- **Restored generator runtime**: isolated ROCm 10.1.0 userspace, HIP 7.16.26385, PyTorch `2.14.0+rocm10.1.0`, Triton `3.8.0+git669b31ac.rocm10.1.0`, Transformers 5.17.0, NumPy 2.5.3, Apache TVM FFI 0.1.16
- **Arm**: **B only** = YuE2-3B base `8f24312f…` + published INT8 H128 delta `039ec60a…` + AMD HIP fused activation quantization (`quantize_act_h128`, `gemv_int8_block_kernel`, gfx1100 `v_dot4_i32_i8`).
- **No new A (BF16) jobs, no R formal jobs, no mechanism jobs.**
- **Historical data isolation**: all ROCm 7.2.4 `execution-v1.2/int8-only` artifacts remain preserved under their own campaign and are excluded from v1.3 generation/timing/scoring denominators.

## Frozen protocol (unchanged from qualification-v1.1)

- 192 prompts (94 Chinese, 98 English) × 2 candidates = **384 unique B candidates**.
- Seeds: candidate 0 = `831001 + prompt_index`, candidate 1 = `831019 + prompt_index`.
- `cot=full`, effective CFG=1.0, ODE steps=32 midpoint, context=24576,
  ABC max_tokens=4096, semantic max_tokens=9000,
  legacy VAE V1 (FP32, core=1024, halo=16, MIOPEN_FIND_MODE=FAST, benchmark=0),
  48 kHz stereo, FLOAT source WAV → native FP32 clamp → true PCM24 FLAC.
- INT8 config: `SGLANG_YUE2_INT8=1`, `SCOPE=all`, `LM_HEAD=0`,
  `KEEP_BF16=*.v,17.down,9.down,16.down`, `FUSED_QUANT=1`,
  `JIT_GEMV=1`, `FAST_SAMPLER=1`, `STEP_GRAPH=1`, `EAGER_DECODE=auto`,
  `FAST_NAR=1`, `NAR_QUERY_CHUNK=auto`, `SESSION=1`.
- No budget reduction, no seed/prompt changes, no audio trimming or quality-based deletion.

## Evaluation (frozen official bundle)

- WildSongBench release `2026.09.09.2` (bundle SHA-256 `bd550b36…`), patches audited in `patches/evaluator/`.
- Five metrics for all **384 candidates** = 1,920 metric values: PER, SongBench, MuQ-MuLan, AllMusicCaps, Q3O.
- ASR: Qwen3-ASR-1.7B, **4 real independent repeats per candidate = 1,536 repeats**.
  Native ROCm vLLM is preferred; if only the frozen evaluator's Transformers ROCm backend is available it is explicitly disclosed as `transformers-rocm-fallback` and never described as native vLLM.
- Q3O: Qwen3-Omni-30B-A3B-Instruct on **full-length songs**, pinned revision `26291f79…`, hybrid 34 GPU / 14 CPU layer placement; no 30-second crop, no substitute model, no zero-filling.
- Selection: per candidate choose minimum ASR repeat tuple `(PER, edits, abs(hyp-ref), repeat_index)`; per prompt choose minimum candidate tuple `(PER, edits, abs(hyp-ref), candidate_index)`; the chosen song carries all five metrics. PER = `100 × Σedits / Σreference_phonemes`; other four metrics arithmetic mean.
- Missing values stay `PENDING`, never zero.

## Deliverables

Public evidence, manifests, locks, scripts, checksums, per-candidate scores, selection tables,
RTF recovery report, acceleration/hardware verification and independent recomputation are
published under this directory and verified from fixed GitHub commit SHAs.
