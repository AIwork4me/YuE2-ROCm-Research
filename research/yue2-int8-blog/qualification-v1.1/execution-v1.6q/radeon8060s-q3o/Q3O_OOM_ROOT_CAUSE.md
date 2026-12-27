# Q3O OOM Root Cause — Radeon 8060S (gfx1151) WSL2 ROCm 10.1 / torch 2.14.0+rocm10.1.0

> **Read `GFX1151_PLATFORM_VERDICT.md` first.** Every measurement below stands. The *attribution* in §2.1–2.3
> ("broken cast / slice-write / MIOpen kernels") was too specific: later statistics (24 independent processes,
> `analysis/audio_tower/platform/BARRIER_LOTTERY.json`) show the wrong values are stale buffer content, that
> the same kernel family fails in ~5 of 6 processes regardless of host-side synchronisation, and that the
> kernels are correct in the remaining processes. The host-memory blow-up in §2.1 is real and was reproduced
> with the 1.21 GiB tower alone; what produces the wrong `chunk_num` is the platform, not the tower.

**Status: ROOT-CAUSED, FIXED, VERIFIED.** Mission YuE2 INT8 1.6-Q-R2, 2026-12-27. All numbers below are
from measurements on this machine; the evidence files are under `analysis/audio_tower/`.

## 1. Symptom (as observed in the full-model runs, reproduced 3× before and 1× during this session)

| quantity | full 30B model (previous runs) | **isolated 1.21 GiB audio tower only** (this session) |
|---|---|---|
| GPU allocated after load | 44.81 GiB | **1.21 GiB** |
| torch GPU allocated during the stall | flat (44.89 GiB) | flat (1.30 GiB) |
| worker RssAnon | 32.01 → 59.44 GiB | **2.3 → 59.5 GiB** |
| VmSwap | 0 → 15.26 GiB | 0 → 0.07 GiB |
| WSL MemAvailable minimum | ~57 MiB | **50.7 MiB** |
| growth rate | ~0.4 GiB/s | **0.3–0.5 GiB/s**, single core 100–140 % |
| exit | RC=137 (guest OOM kill) | SIGTERM by the memory watchdog (RC 143) |
| open operator at trip | "inside Qwen3OmniMoeAudioEncoder" | `forward.audio_tower[rep1]` entered, no operator exited |

The isolated tower reproduces the whole-model signature **exactly** with only 1.21 GiB of weights
(`analysis/audio_tower/unfixed_stall/WATCHDOG_TRIP.json`, `EXTERNAL_MEMORY_TIMELINE.csv`). The host-memory
blow-up is therefore an **independent defect of the audio tower's forward, not whole-model memory pressure**.

## 2. Root cause: three platform (kernel) defects on gfx1151, all before/around the audio tower

### 2.1 Defect A — broken dtype-conversion kernels (the memory blow-up and the NaN RoPE)

`Qwen3OmniMoeAudioEncoder.forward` line 715 computes the chunk count as
`torch.ceil(feature_lens / (n_window * 2)).long()`. On this platform:

```
feature_lens = [12148] (int64, cuda)
torch.ceil(feature_lens / 100)        -> [121.48]  (float32)      OK
                       .long()        -> [1123218688]               WRONG (should be 122)
```

`1123218688 = 0x42F2F500` is the raw **float32 bit pattern** of ≈121.47: the `float32→int64` copy kernel
returns the source bits instead of the converted value. The very next line,
`chunk_lengths = torch.tensor([100] * chunk_num.sum(), ...)`, then builds a **1.12-billion-element Python
list** (`[100] * 1123218688`) — that is the ~0.4 GiB/s anonymous-memory growth, with torch's own allocator
untouched (GPU `memory_allocated()` stays flat). It never reaches `pad_sequence`.

The exhaustive cast matrix (`analysis/audio_tower/kernel_steps/STEP_castmatrix.json`, 9 dtypes × 8 targets ×
20 lengths incl. 3-D shapes) shows **every generic dtype-conversion kernel is broken at most lengths**
(int64→f32, f32→int64/int32, int32→int64, f64→*, bool→f32, f16→bf16, …); only the specialised
**bf16↔f32 and f16↔f32** kernels and **all device copies (H2D/D2H, every dtype)** are bit-exact. Computed
kernels are correct: `int64 + 0.0 → f32`, `int64 * 1.0 → f32`, `(L + 99) // 100` all equal the CPU reference.

**The same defect sits in the thinker's hot path and silently invalidates every generated token:**
`Qwen3OmniMoeThinkerTextRotaryEmbedding.forward` does `position_ids[:, :, None, :].float()` (int64→f32) and
`get_rope_index` does `.float()` on int64 positions. Measured with the real class and config
(`STEP_castworkaround.json`): **native GPU RoPE cos/sin vs CPU: `cos_max_abs_diff = NaN`.** The previous
7/7 GPU preflight only checked GPU-vs-GPU self-consistency (determinism), never GPU-vs-CPU correctness.

### 2.2 Defect B — unaligned same-dtype slice writes for sub-4-byte element types

`pad_sequence` builds the after-CNN boolean frame mask. With the real shapes (122 chunks × 13) the GPU
result had **91 of 1579 `True` positions dropped** (`padded_mask_after_cnn.sum()` garbage, mask ≠ CPU),
so the wrong frames were selected for the transformer (seq 1482 instead of 1579). Mechanism: any slice
whose byte offset is **not 4-byte aligned**, holding bool/u8/i8/i16/**bf16**/f16, loses bytes when written
by the vectorised `copy_`/`fill_`/`pad_sequence`/`__setitem__` kernels (odd row widths 3,5,7,13,17,33,
101,1579,2077 all fail; 4/8-byte dtypes and 16-byte-aligned offsets are fine; KV-cache-style writes are fine).

### 2.3 Defect C — MIOpen bf16 convolution is numerically wrong

With the real weights and the real `(122,1,128,100)` input, each conv isolated against a CPU fp32 reference
(`analysis/audio_tower/conv_matrix/`, `MIOPEN_BACKEND_NUMERICS.csv`):

| path | conv2d1 | conv2d2 | conv2d3 | chain (500) | wall |
|---|---|---|---|---|---|
| **MIOpen bf16 (MIOPEN_FIND_MODE=FAST)** | **0.321** | **0.227** | **0.362** | **0.254** | 2.60 s first / 0.06 s cached |
| aten native bf16 (MIOpen disabled) | 0.0017 | 0.0017 | 0.0019 | **0.0021** | **0.07 s** |
| MIOpen fp32 | 0.0017 | 0.0017 | 0.0019 | 0.0021 | 1.09 s |
| unfold+matmul bf16 (no MIOpen) | 0.0024 | 0.0024 | 0.0024 | 0.0022 | 0.09 s |

(relative L2 vs CPU fp32.) The error is **independent of `conv_chunksize`** (500/128/64/32/16/8 all 0.253
for MIOpen bf16, all 0.0021 for the native path) — the chunking hypothesis is ruled out; the MIOpen bf16
solver itself is wrong. With the cast fix but MIOpen conv still on, the isolated tower embedding was at
**rel_l2 0.61 vs CPU bf16** (`PROBE_RESULT_castfix_only_conv_still_miopen.json`); with MIOpen conv disabled
it is **rel_l2 1.69e-2** — bf16 precision. The transformer layers themselves (q/k/v/out projections, SDPA on
flash/efficient/math, LayerNorm, FFN) are all at 1.6–2.5e-3 vs CPU fp32 (`layerwise_diff_stdout.log`).

## 3. What was NOT the cause

* **MIOpen workspace / solver search / convolution fallback**: MIOpen was never reached before the stall in
  the unfixed runs (no `conv2d1` enter event); after the cast fix the conv stage runs in 0.06 s.
* **SDPA Math backend / attention intermediates**: the attention matrix for 1579 frames is 100 MB; SDPA is
  numerically correct on all three available backends; `CUDNN_ATTENTION` is not compiled in.
* **CPU/GPU implicit transfers, accelerate hooks, duplicate weights, pinned buffers, CPU allocator, WSL2
  guest limit, Windows commit**: the isolated tower has none of the 30B placement (no pinned buffers, no
  hooks beyond `audio_tower`) and still blows 59 GiB. RssAnon grows while `torch.cuda.memory_allocated()`
  is flat → the growth is a **Python list on the host**, not GPU memory.
* **`input_ids` on CPU**: the warning is benign (accelerate `AlignDevicesHook` moves it); the tensors the
  tower reads (`input_features`, `feature_lens`) are moved to the tower device by the audio_tower hook —
  which is exactly what exposes `feature_lens` (CUDA int64) to the broken `.long()`.

## 4. Fix (`scripts/q3o_gfx1151_castfix.py`, installed by `q3o_rocm_engine_v16q.RocmJudgeCoreV16q` before load)

| shim | condition | routed path | verification |
|---|---|---|---|
| `Tensor.float` | CUDA int64/int32/bool | `self + zeros((), f32)` (computed add) | bit-exact vs CPU, 24 shapes incl. (3,1,4097) |
| `Tensor.to` / `.long` / `.int` / `.double` | any non-verified dtype pair | CPU round-trip (tiny tensors) | bit-exact vs CPU |
| `Tensor.bool` | CUDA int/float | `self != 0` (computed compare) | bit-exact vs CPU |
| `Tensor.copy_` / `.fill_` / `__setitem__` | CUDA view, itemsize < 4, `data_ptr % 16 != 0` | write via outermost base on CPU | `pad_sequence(bool) 122×13` = CPU, bf16 odd-width rows = CPU |
| `nn.utils.rnn.pad_sequence` | CUDA, itemsize < 4 | CPU round-trip | = CPU |
| `torch.backends.cudnn.enabled = False` | process-wide | aten native conv (unfold + hipBLAS GEMM) | conv2d1 real shape rel_l2 1.7e-3 vs CPU fp32 |

bf16↔f32 conversions and every same-dtype / device-only `.to()` stay on the native fast path (they are
correct and are the model's hot path). `install()` runs a 24-check bit-exact self-test against CPU and
**refuses to install if any check fails** (fail-closed); the receipt is `GFX1151_CAST_FIX_RECEIPT.json`
(`self_test.all_ok = true` in the engine journal). The values produced are the ones the official code computes
on a correct GPU (CUDA/W7900D): this is a platform-defect fix, not a scoring-semantics change. The only
residual platform difference is libm `sin/cos` at ≤2 ulp (1 of 132 992 bf16 RoPE sin values differs by one
bf16 ulp), the same class of difference that exists between CUDA and ROCm.

## 5. Verification

* isolated tower, real song B_p020_c1 (121.479 s, 12 148 mel frames): forward **completes** in 1.2 s,
  embedding `[1579, 2048]` bf16 (121·13 + 6), **GPU bf16 vs CPU bf16 max_abs 1.5e-2, rel_l2 1.69e-2**;
  RssAnon flat at 2.87 GiB (`analysis/audio_tower/fixed/`).
* real shapes captured by forward hooks: `AUDIO_ENCODER_REAL_SHAPES.csv`; per-operator memory and wall time
  (entry/exit/peak GPU, RssAnon, VmRSS, VmSwap, WSL MemAvailable): `AUDIO_ENCODER_OPERATOR_MEMORY.csv`,
  `AUDIO_ENCODER_OPERATOR_TIMELINE.csv`; independent-process sampler: `EXTERNAL_MEMORY_TIMELINE.csv`.
* full model: see `Q3O_CALIBRATION.md` / `Q3O_TWO_STAGE_EQUIVALENCE.json` (generated tokens vs the
  historical W7900D reference).

## 6. Memory protection added (so this can never thrash the host again)

`scripts/q3o_mem_watchdog.py` runs as a **sibling process** (own session; a GPU/MIOpen block cannot stall
it), samples the worker's `/proc`, WSL `MemAvailable`, and the worker's published torch counters every
0.5 s, continuously rewrites `LAST_OPEN_OPERATOR.json` (the last entered-but-not-exited operator is on disk
even after SIGKILL), and SIGTERM/SIGKILLs the worker's process group when MemAvailable < 1.5 GiB for 4
samples, VmSwap > threshold, RssAnon > threshold, or wall time > limit — then writes `WATCHDOG_TRIP.json`.
The stage markers are written by the worker with `fsync` on every operator enter/exit **before** any GPU
sync (`q3o_audio_tower_probe.py`), so an open marker is always honest.

## 7. Whole-model findings after the tower fix (same session)

### 7.1 Pinned host expert buffers count against the GPU budget on this APU → `hybrid` (pinned) is not viable

With the tower fixed, the full model loaded (reserve 8 → 33 resident / 15 streamed, GPU allocated
41.6 GiB) but the Windows side reported **GPU Adapter Memory: shared usage 70.8 GiB, total committed
74.7 GiB** — far past the ~54–56 GiB cliff (F1). The difference is the **pinned host expert buffers
(15 × 1.13 GiB)** which are mapped into the GPU address space on this APU under WSL2. Even 20/28 would
commit ≈59 GiB, so no reserve makes pinned-hybrid fit. Consequence observed: decode ran 520 tokens at
~0.5 s/token and then the GPU stopped completing work (next section).

**Placement that fits: `hybrid_disk`** (v1.5 `DiskExpertStore` / `DiskStreamedMoe`, wired into the v16q
planner this session): 33 resident layers on GPU, 15 layers mmap-streamed from the safetensors shards,
no pinned copy → **GPU committed 44.5 GiB**, worker RSS 12 GiB. `reserve_gib=8` → 33/15 confirmed in the
live receipt (`Q3O_MEMORY_BUDGET.json`, `Q3O_PLACEMENT_FINAL.json`).

### 7.2 The stalls (three full-model runs, GPU idle) and what was tried

Three full-model runs stalled at three different points (decode token 520; first forward; first forward) with
the **GPU compute engine idle (0.4 %)** and the main thread busy-waiting in ROCr at the next synchronous
copy. Not an operator: SDPA was swept over 115 KV lengths × 4 backends without a stall, and the isolated
tower never stalled. It is the platform-level unreliability of `GFX1151_PLATFORM_VERDICT.md` §3 showing up as
a completion that never arrives.

Tried and **not adopted** (none changed the failure profile):
1. Inputs placed on the model device before `generate()` — reverted: it moved
   `feature_attention_mask.sum()` onto the GPU, where this platform's reductions are unreliable (12 124 for
   12 148 → `split_with_sizes` crash). The frozen engine keeps the batch on CPU.
2. `HSA_ENABLE_SDMA=0` — removed from `activate_q3o_8060s.sh` (no effect measured).
3. Memory-timeline sampler no longer calls HIP from its thread (host-side counters + procfs only) — kept;
   it is strictly safer and loses nothing.
4. In-worker decode-stall watchdog (`_ProgressStreamer._watch_loop`): no token for `Q3O_DECODE_STALL_EXIT_S`
   (120 s) → stack dump to `decode_stall_stack.log`, journal `decode_stall`, worker exit (rc 70) — kept; the
   frozen worker has already cached every completed receipt, so a restart repeats nothing.
5. Supervisor `--stall-min` restarts an attempt that produces no new valid receipt.
