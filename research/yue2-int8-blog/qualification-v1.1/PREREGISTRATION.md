# Pre-registration (frozen before formal runs)

Machine-readable freeze: [`protocol/PREREGISTRATION.json`](protocol/PREREGISTRATION.json)
(sha256 `ec8c5902d7738d6f2bb1d7496815df1d8de4882a3423364d170e98685305cf39`).

## 1. Hardware and software identity

- GPU: AMD Radeon Pro W7900D, gfx1100, 1 device, 48 GB; CPU 128 threads.
- SGLang author fork `5a105f03787dd0e6cea184fcff3353afa9857534`; Flash Float JIT
  `ce4bdb51fa4361591cbd7c6a3552cfe352c2d5e0`; PyTorch
  `2.14.0+rocm10.1.0`; HIP `7.16.26385`; ROCm `10.1.0`.
- Base `m-a-p/YuE2-3B@8f24312f...` (weight sha
  `1d55c42c...`); delta `yiakwy-xpu-team/YuE2-3B-INT8-H128@039ec60a...`
  (weight sha `20a95c25...`); default VAE `m-a-p/YuE2-Vae@9a63959a...`
  (`807ce9d5...`); legacy VAE `m-a-p/YuE2-Vae-legacy@b54118f0...`
  (`b6d28362...`).

## 2. Mechanism and performance matrix (93 formal slots)

31 specs: 10 main ODE32 (ABC 128, semantic 1024, seed 831001), 10 aux ODE2
(same budgets/seed), 3 length checks (ODE32, 128/2048, seeds 831001–831003)
using restricted pinned upstream `song.json` (sha `6b590fc4...`, raw lyrics not published), plus 8 natural-completion
runs (ODE32, ABC 4096, semantic 9000, zh/en short/long × seeds
831001/831002). Each spec gets A, R, B once in alternating `A→R→B` /
`B→R→A` order (R in the middle), giving 93 slots in
[`protocol/mechanism_slots.csv`](protocol/mechanism_slots.csv). Warmups,
diagnostics and failures are separate ledgers.

- A: BF16, `SGLANG_YUE2_INT8=0`, JIT GEMV=1.
- R: published delta, `SGLANG_YUE2_INT8=1`, `SGLANG_YUE2_INT8_FUSED_QUANT=0`
  (author Python activation quantization).
- B: same delta, `SGLANG_YUE2_INT8_FUSED_QUANT=1` (fused HIP quant).
- Common: single GPU, batch 1, concurrency 1, cot=full, effective CFG=1,
  no external ABC, default VAE, core/halo 1024/16, Flash Float sampler,
  session/GraphAR, MIOPEN_FIND_MODE=FAST, ROCm cudnn benchmark off.
- Each variant runs in an independent server process; server identity is read
  from the live process and validated against the expected variant.

## 3. VAE qualification

Default and legacy VAE tested separately on the same weights and fixed real
latent inputs (>=8 diagnostic latents plus 1023/1024/1025 boundaries).
Candidates: V0 original FP32/MIOpen defaults (recorded explicitly), V1
`MIOPEN_FIND_MODE=FAST` + `SGLANG_USE_ROCM_CUDNN_BENCHMARK=0`, V2 only with
verified convolution/tiling/scheduling changes. Two independent process
starts, cold first call + steady-state >=5 reps per shape, sync before/after.
Selection uses representatively weighted steady-state decode time among
numerically/quality-qualified implementations, never score favorability.

## 4. WildSongBench generation (768 formal slots)

Roster: [`protocol/wsb_slots.csv`](protocol/wsb_slots.csv) built by verbatim
`scripts/build_wsb_plan.py` from the hash-pinned manifest
(`859e5225...`), 12 blocks × 64 slots, odd/even blocks reverse arm order.
Seeds: candidate 0 `831001+i`, candidate 1 `831019+i`; never deduplicate by
seed. Frozen generation protocol: cot=full, effective CFG 1.0, ODE32
midpoint, context 24576, ABC max 4096 (temp 0.7, top-p 0.9, top-k 30,
rep-penalty 1.005, window 100, min 32), semantic max 9000 (1.0, 0.95, 100,
1.2, 50, 200), VAE legacy core/halo 1024/16, 48 kHz stereo, PCM24 FLAC from
native FP32 with clamp(-1,1), FLOAT WAV intermediate. A = BF16, B = INT8
fused. All attempts are recorded; same-slot automatic retries max 2; no seed
resampling; technical validity only.

## 5. Evaluation and statistics

- Evaluator bundle `2026.09.09.2` sha `bd550b36...`; frozen reference PR #54
  commit `3e8e4d51...` (reviewed implementation/patches/protocol, not merged).
- ASR: Qwen3-ASR-1.7B `7278e1e7...`, greedy, max_new_tokens 4096, 4 real
  repeats per candidate; primary ROCm native vLLM 0.19.1 (disclosed version
  difference vs official 0.14.0 CUDA); Transformers only as separate
  diagnostic and never mixed into the primary table.
- Selection: per candidate 4 repeats → deterministic tuple `(PER, edits,
  |hyp-ref|, repeat_index)`; per arm/input best-of-2 by `(PER, edits,
  |hyp-ref|, candidate_index)`. micro PER = `100 * Σedits / Σref_phonemes`.
- Expanded scoring: every one of 768 candidates gets PER, SongBench, MuQ-MuLan,
  AllMusicCaps, Q3O → 3,840 metric results, standard selected 192/arm is a
  subset and never replaced by extension means.
- Paired stratified prompt bootstrap: 20,000 resamples, seed 74074, two-sided
  95%; whole prompt (both arms + both candidates) resampled.
- Engineering non-inferiority reference (not certified): PER +3 pp;
  SongBench −0.30; Q3O −0.25; MuLan −0.03; AllMusicCaps −0.03; if joint,
  pre-fixed Bonferroni one-sided 99%.
