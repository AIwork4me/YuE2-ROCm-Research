# gfx1151 Platform Verdict — Radeon 8060S under WSL2 with torch 2.14.0+rocm10.1.0

Mission YuE2 INT8 1.6-Q-R2, 2026-12-27. This document is the honest end state of the Q3O judge on this
machine and supersedes the mechanism statements in `Q3O_OOM_ROOT_CAUSE.md` §2 (the measurements there stand;
the attribution "broken kernels" does not — see §3).

**Verdict.** The Q3O judge (Qwen3-Omni-30B-A3B-Instruct BF16) **cannot be run correctly on this stack**
(Radeon 8060S / gfx1151, WSL2 Ubuntu 22.04, ROCm 10.1 `whl-next`, torch 2.14.0+rocm10.1.0). The platform
executes a whole family of standard PyTorch kernels wrongly in most processes, independently of any host-side
synchronisation, and the failure set includes operations the frozen MoE forward depends on. No Q3O score
was produced in this session (0/384); the only GPU result that is numerically verified is the **isolated
audio tower** (§5). All evidence is under `analysis/audio_tower/` and is reproducible with
`scripts/q3o_platform_baseline.py`.

## 1. Environment

| item | value |
|---|---|
| APU | AMD Ryzen AI MAX+ 395 / Radeon 8060S, `gcnArchName = gfx1151`, Wave32, 20 CUs, 123.65 GB shared LPDDR5X |
| host | Windows 11 build 26300, WSL2 2.7.10, Ubuntu 22.04.5 (60 GiB guest + 16 GiB swap) |
| stack | ROCm 10.1.0 (`stable.repo.amd.com/rocm/whl-next`, gfx1151-only code objects), torch 2.14.0+rocm10.1.0, HIP 7.16.26385, MIOpen 3.6.1, transformers 4.57.6 |
| judge model | `Qwen/Qwen3-Omni-30B-A3B-Instruct@26291f79…`, BF16, 15 shards, 62.4 GB thinker |

## 2. What the platform gets wrong (fresh VM, no workaround, 30 repetitions each)

`analysis/audio_tower/platform/PLATFORM_BASELINE_nobarrier.json`:

| operation | wrong / 30 | note |
|---|---|---|
| `int64 → float32` (`.float()` / `.to`) | 28 | returns raw bit patterns of stale buffer content |
| `float32 → int64` (`.long()`), incl. `ceil(L/100).long()` | 30 / 27 | e.g. 12148 → 1 123 218 688 |
| `int32 → int64` | 29 | |
| `sum` over 151 936 elements (f32 and int64) | 30 / 30 | ≈ half the true sum (the lm_head logits / vocab size) |
| `argmax` over 151 936 (greedy token choice) | 10 | |
| `sum` over 2 078 / 12 148 (prompt / audio frames) | 0–8 | intermittent |
| MIOpen bf16 convolution (real audio-tower shape) | 30 | rel_l2 0.56 vs CPU fp32; **aten native bf16 conv 0/30 (0.0017)** |
| unaligned (<4 B) slice writes of bf16 (odd widths) | 30 | every odd row width drops bytes |
| `pad_sequence(bool)` 122×13 (the after-CNN frame mask) | 30 | 1488 instead of 1579 True positions |
| pinned `copy_` then GEMM (streamed-expert pattern) | 17 | test tolerance caveat, see §3 |

What is **correct** in every measurement: bf16↔f32 casts, bf16 GEMM via hipBLAS at the model's sizes
(2078×2048×5120 and the 1×2048×151936 lm_head), `index_add_` (8×2048), `mean`/`var` over 2048,
`sort(stable=True)`, `softmax`, all device copies (bit-exact for every dtype).

## 3. Mechanism — what was established and what was not

* The wrong values are **stale content of the reused output buffer**: `int64→f32` of `[12148]` returned
  `121.478…` (the previous expression's `12148/100`), `f32→int64` of `122.0` returned the float64 bit
  pattern of the previous `ceil` result. A consumer read data the producer had not finished writing.
* **Host-side barriers do not fix it.** 24 independent processes (`BARRIER_LOTTERY.json`): with
  `torch.cuda.synchronize()` after every H2D copy and before every D2H read → 1 good / 7 bad; after H2D only →
  2 good / 6 bad; no barrier → 1 good / 7 bad. "Good" and "bad" processes fail or pass the **same** kernel
  family. An earlier single run with barriers (0/350 failures) was a "good" process, not a fix.
* `PYTORCH_NO_CUDA_MEMORY_CACHING=1`, `AMD_SERIALIZE_KERNEL=3`, `HSA_ENABLE_SDMA=0` and explicit syncs all
  leave the failure profile unchanged (logs `ordering_tests_*.txt`, `reaudit_*.txt`).
* The outcome is a **per-process bistable state** (~1 in 6 processes correct) that this session could not
  attribute further from inside the guest. Candidate causes: the WSL2 GPU-PV (dxgkrnl/VMBus) command
  submission path, the ROCr 7.16 runtime under WSL2, or the gfx1151 code objects of this `whl-next` build.
  A prior investigation on this same machine (`hip-shuffle-overload-reproducer`, 2026-12-06) showed that
  natively compiled, Wave32-aware HIP kernels under the **Windows-native** ROCm 10.2 SDK matched CPU FP64
  exactly on this APU — the hardware is able to compute correctly; the WSL2 PyTorch path is what does not.
* **After heavy load the platform degrades further**: following full-model runs at 44–75 GiB committed and
  SIGKILLs with GPU work in flight, nearly everything failed regardless of barriers (argmax 60/60, GEMM
  after a copy 30/60 — `ordering_tests_degraded_state.txt`); `wsl --shutdown` restores the §2 baseline.
* **Not an option here:** `HSA_OVERRIDE_GFX_VERSION=11.0.0` (gfx1100 code objects on the 8060S) fails with
  `hipErrorInvalidKernelFile` — `libtorch_hip.so` of this wheel contains gfx1151 code objects only
  (`hsa_override_gfx1100_attempt.txt`, `hsa_override_ops_test.txt`).

The earlier documents `Q3O_OOM_ROOT_CAUSE.md` §2.1–2.3 and `AUDIO_ENCODER_PRECISION_REPORT.md` §3 describe
the same measurements but attribute them to broken cast / slice / MIOpen kernels. The per-process lottery and
the stale-content pattern show that attribution was too specific: the kernels can be correct; on this path
they are usually fed or read with stale data.

## 4. Why this blocks the judge

* **Audio tower preamble** (`torch.ceil(feature_lens/100).long()`): the wrong chunk count makes
  `[100] * chunk_num.sum()` a 1.1-billion-element Python list → 59 GiB host memory in 140 s with only the
  1.21 GiB tower loaded (`unfixed_stall/`). This was the original "audio-tower stall".
* **RoPE** (`position_ids.float()`), **frame mask** (`pad_sequence(bool)`), **greedy choice** (`argmax` over
  the vocabulary), **expert dispatch** and the **streamed expert copies** all sit in the failing family.
* **Placement**: pinned host expert buffers count against the GPU budget on this APU (Windows: shared usage
  70.8 GiB, total committed 74.7 GiB, past the ~54 GiB cliff). `hybrid_disk` (mmap) commits 44.5 GiB.
* Six full-model attempts on the fixed engine (`analysis/audio_tower/full_model/run1…run5`): 520 tokens
  generated then stalled with the GPU idle and ROCr busy-waiting in a synchronous copy (run2); stall before
  the first token (run3, run4); `feature_attention_mask.sum()` → 12 124 → `split_with_sizes` crash (run5);
  killed (run1). No attempt reached a score.

## 5. What is verified on this GPU

With `scripts/q3o_gfx1151_castfix.py` (routing every measured-wrong conversion through computed kernels or
CPU, fixing sub-4-byte slice writes, disabling MIOpen convolutions; 24-check bit-exact self-test, fail-closed)
the **isolated audio tower** — 525 tensors / 1.207 GiB loaded selectively through the safetensors index,
never the 30B model — runs the real song B_p020_c1 (12 148 mel frames → `[1579, 2048]`) in 1.2 s with
RssAnon flat at 2.87 GiB and **GPU bf16 vs CPU bf16 rel_l2 = 1.69e-2** (3 repetitions;
`AUDIO_ENCODER_PRECISION_REPORT.md`). The self-test passing in every one of dozens of engine starts is itself
evidence that the routed paths are not subject to the lottery. This is a correct audio-tower implementation
on the 8060S; it is not a judge.

## 6. Options (in order of expected reliability)

1. **Native Windows runtime, no WSL2, no PyTorch**: `llama.cpp` / Ollama with a Qwen3-Omni GGUF and an audio
   projector, on the Radeon driver directly (Vulkan or the TheRock gfx1151 ROCm SDK already on this machine
   in `sdk-cache/`). Requires: a BF16/F16 GGUF of the frozen revision (a quantised GGUF changes the weights
   and the protocol), an exact re-implementation of the frozen Whisper feature extraction and chat template,
   and the §Phase-6 equivalence validation against the W7900D reference (prompt tokens, generated tokens,
   sub-scores, ≥ 8 samples). Feasibility test: see `OLLAMA_LLAMACPP_FEASIBILITY.md`.
2. **A multi-arch PyTorch wheel with gfx1100 code objects under WSL2 + `HSA_OVERRIDE_GFX_VERSION=11.0.0`**
   (how Strix Halo was run before official support). Not tested; the evaluator's own `WSB_ROCM_TORCH_OVERRIDE`
   mechanism admits a torch substitution, and the evaluator lock pins `torch==2.9.1`, for which PyTorch
   publishes `2.9.1+rocm6.x` multi-arch wheels. Unknown whether the lottery lives in the wheel or in WSL2.
3. **Native Linux on this APU** (no WSL2 GPU-PV layer). Not tested.
4. **Another device** — the historical reference was produced on a W7900D (gfx1100).

Whatever runtime is chosen, the acceptance integrity built in this PR still applies unchanged: a score counts
only through `q3o_receipt_validation.validate_q3o_receipt` (384 preregistered slots, identity/SHA/model/engine
bound, one engine variant, no `not_applicable`, no truncation), and the cross-device comparability rules in
`analysis/q3o_cross_device.py` refuse to mix models, audio or targets.
