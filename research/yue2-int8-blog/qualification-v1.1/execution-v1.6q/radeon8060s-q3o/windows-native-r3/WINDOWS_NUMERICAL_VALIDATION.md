# Windows-native numerical validation — Radeon 8060S (gfx1151), torch 2.12.0+rocm7.14.1

Generated 2026-12-28T07:11:33Z from `WINDOWS_PLATFORM_BASELINE.json` / `WINDOWS_PLATFORM_MATRIX.csv` / `WINDOWS_PLATFORM_PROCESSES.csv`.

Rule: an environment PASSES only when **every fresh process** passes **every check in every repetition** against an independent CPU reference (no process selection). Integer / index / boolean / chunk-count results are bit-exact; float results are inside tolerances frozen before measurement (`tolerances` in the baseline JSON).

## Cell `win-A-2.12.0-rocm7.14.1/plain`

* processes: 8 x 30 reps; processes with all checks passed: **8/8**
* verdict: **PASS**; checks: 20640 total, 0 failed; tests: 76 (76 reliable, 0 unreliable, 0 skipped)
* runtime: torch 2.12.0+rocm7.14.1 / HIP 7.14.60850 / Python 3.13.16 / AMD Radeon(TM) 8060S Graphics (gfx1151)

SDPA backend probe (separate processes; informational — the engine path is the in-process MATH check):

| backend | all shapes ok | thinker_prefill_causal | audio_tower_full | thinker_decode_kv2078 |
|---|---|---|---|
| MATH | True | 0.001597 | 0.001658 | 0.001617 |
| DEFAULT | False | error: AcceleratorError("CUDA error: invalid ar |
| FLASH_ATTENTION | False | error: AcceleratorError("CUDA error: invalid ar |
| EFFICIENT_ATTENTION | False | error: AcceleratorError("CUDA error: invalid ar |

## Test coverage (mission R3 §3)

int64->float32, float32->int64, int32->int64, bf16<->f32, `ceil(feature_lens/100).long()` (CPU integer reference `(L+99)//100`), sums over 64..152064 (frozen lm_head width read from the model config; 151936 kept as the historical stress), argmax over the lm-head width, stable sort, softmax, index_add (f32 exact; bf16 characterised against fp32 accumulation), one_hot, `pad_sequence(bool)` 122x13, odd-width sub-4-byte slice writes, RoPE (`position_ids.float()`), bf16 GEMM (hipBLAS), bf16 Conv2d (MIOpen and aten native), SDPA (MATH forced; fused kernels probed separately), MoE deterministic routing (frozen `make_moe_forward`, identical logits on both sides, 187 exact boundary ties), expert streaming copy (pageable and pinned), real LM-head shape.

## System-state dependence (found in R3)

Before the 2026-12-27 21:58 reboot (long uptime, heavy GPU/IO use) the same native-Windows stack reproduced the R2 failure family in 11/11 processes (`ceil(12148/100).long()` -> 1123218688, half sums, wrong argmax, broken `pad_sequence(bool)`); `HIP_LAUNCH_BLOCKING=1`, `AMD_SERIALIZE_KERNEL=3` and `HSA_ENABLE_SDMA=0` did not change it. After the reboot, 8/8 processes x 30 reps pass. The fault is therefore a property of the platform *state*, not of the kernels or the hardware; the formal run binds a 15-check platform canary (run before and after every generation) into every receipt and the validator refuses receipts without a passing canary.

`PYTORCH_NO_CUDA_MEMORY_CACHING=1` crashed the probe process (0xC0000409) and the machine rebooted unexpectedly immediately afterwards (Kernel-Power 41); it is never used in R3.
