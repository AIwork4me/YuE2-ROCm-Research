# Audio Encoder Precision Report — Qwen3-Omni-30B-A3B `thinker.audio_tower` on Radeon 8060S (gfx1151)

Mission YuE2 INT8 1.6-Q-R2, 2026-12-27. Real frozen weights (revision `26291f79…`), real song
**B_p020_c1** (`wsb_020_r1_s831039`, seed 831039, zh, 121.479 s → 12 148 mel frames), input built by the
frozen WildSongBench path (`PaperQ3OScorer` → `LocalVllmQwenJudge._build_audio_input` → `process_mm_info`
→ `pad_to_hop_length` + `Qwen3OmniMoeProcessor(truncation=False)` → `get_audio_features` slicing).

> **Platform caveat (`GFX1151_PLATFORM_VERDICT.md`).** The per-operator numbers in §3 were measured in a
> single process each; on this stack the same kernels are correct in ~1 of 6 processes and wrong otherwise,
> so a "0.32 vs 0.0017" pair records what that process did, not a fixed property of MIOpen or of the cast
> kernels. What is robust: the aten native conv path, bf16↔f32 casts, hipBLAS GEMM, sort/softmax/mean were
> correct in **every** measurement; the isolated-tower end-to-end result with `q3o_gfx1151_castfix.py`
> (rel_l2 1.69e-2 vs CPU bf16) was reproduced in 3 repetitions and the 24-check self-test in dozens of engine
> starts. Disabling MIOpen keeps the tower on the path that was correct every time.

## 1. Isolated load (no 30B model)

`Qwen3OmniMoeAudioEncoder` instantiated from the official class; **525 tensors, 1 295 854 336 B = 1.207 GiB,
all BF16, all in `model-00001-of-00015.safetensors`**, loaded selectively through the safetensors index
(`thinker.audio_tower.*` only; the full model is never instantiated). Key census: expected == found (no
missing/unexpected/shape mismatch); every parameter re-compared **byte-equal** against the shard after the
bf16 move (`params_byte_equal_to_shard = 525/525`); weight fingerprint
`weights_sha256_in_key_order = …` in `analysis/audio_tower/fixed/AUDIO_TOWER_LOAD_RECEIPT.json`.
GPU allocated after load: 1 300 442 112 B = 1.212 GiB.

| module | weights | shape |
|---|---|---|
| conv2d1 | Conv2d(1→480, k3, s2, p1) | weight [480,1,3,3], bias [480] |
| conv2d2 | Conv2d(480→480, k3, s2, p1) | weight [480,480,3,3] |
| conv2d3 | Conv2d(480→480, k3, s2, p1) | weight [480,480,3,3] |
| conv_out | Linear(7680→1280, no bias) | [1280, 7680] |
| 32 × encoder layer | d_model 1280, 20 heads, FFN 5120 | q/k/v/out [1280,1280], fc1 [5120,1280], fc2 [1280,5120], 2 LayerNorm |
| ln_post, proj1, proj2 | LayerNorm(1280), Linear(1280→1280), Linear(1280→2048) | |

(The earlier `analysis/moebench/q3o_convprobe.py` tested 128→128 convs on a hand-made (1,128,12000,128)
tensor — unrelated to the real model; its `max_abs=10.2253` was a real signal of defect C below.)

## 2. Real shapes captured by forward hooks (`AUDIO_ENCODER_REAL_SHAPES.csv`)

| op | input | output | calls | wall (measured) | peak ΔGPU |
|---|---|---|---|---|---|
| audio decode (frozen path) | MP3 2.9 MB | float32 16 kHz, 1 943 664 samples | 1 | 1.70 s | — |
| preprocessing (WhisperFE) | 1 943 664 samples | `input_features (1,128,12148)`, 12 148 frames | 1 | 27 ms | — |
| to device | (128,12148) f32 | bf16 cuda | 1 | 8 ms | 3 MiB |
| `pad_sequence` | 122 × (100,128) | (122,100,128) bf16 | 2 / rep | 16–21 ms | — |
| conv2d1 | (122,1,128,100) | (122,480,64,50) | 1 / rep | 11 ms (92 ms first call, lazy init) | 361 MiB |
| GELU | (122,480,64,50) | same | 3 / rep | 0.6–41 ms | — |
| conv2d2 | (122,480,64,50) | (122,480,32,25) | 1 / rep | 26 ms | 358 MiB |
| conv2d3 | (122,480,32,25) | (122,480,16,13) | 1 / rep | 17 ms | — |
| conv_out | (122,13,7680) | (122,13,1280) | 1 / rep | 1.6–16 ms | — |
| positional + mask select | (122,13,1280) | **(1579,1280)** | 1 / rep | — | — |
| 32 × encoder layer | (1579,1280) | (1579,1280) | 32 / rep | 29 ms steady (layer00 first call 285 ms, lazy init) | — |
| SDPA | q,k,v (1,20,1579,64) bf16, no mask, not causal | (1,20,1579,64) | 32 / rep | 1.3 ms steady (79 ms first call) | ~100 MiB |
| ln_post / proj1 / GELU / proj2 | (1579,1280) | **(1579,2048) bf16** | 1 each / rep | 0.4 / 0.6 / 0.4 / 0.6 ms | — |
| **whole tower forward** | (128,12148) bf16 | **(1579,2048) bf16** | 3 reps | **1.90 s first / 1.23 s / 1.22 s** | 1.29 GiB peak |

(`analysis/audio_tower/fixed/AUDIO_ENCODER_OPERATOR_MEMORY.csv`, `AUDIO_ENCODER_OPERATOR_TIMELINE.csv`.)
Whole-tower peak allocated 1.29 GiB; the per-op "peak Δ" column of nested ops includes the parents' buffers.

Frame arithmetic: 121 chunks of 100 frames → 13 frames each after three stride-2 convs with the official
`_get_feat_extract_output_lengths`, plus the 48-frame tail → 6; **121·13 + 6 = 1579**.

## 3. Numerics (`MIOPEN_BACKEND_NUMERICS.csv`, `LAYERWISE_DIFF`, probe results)

### 3.1 GPU bf16 vs CPU bf16 — whole tower

| configuration | rel_l2 | max_abs | cosine | note |
|---|---|---|---|---|
| native gfx1151 (no fixes) | — | — | — | **never completes**: host OOM (defect A) |
| + cast fix, MIOpen bf16 conv still on | **0.610** | 0.172 | 0.812 | wrong conv (defect C) |
| + cast fix + MIOpen conv disabled (**shipped**) | **1.69e-2** | 1.5e-2 | ≈1.000 | bf16 precision |

### 3.2 Per operator — GPU bf16 vs CPU fp32, same input each stage

| stage | rel_l2 | max_abs | verdict |
|---|---|---|---|
| conv2d1 MIOpen bf16 | **0.321** | 1.92 | wrong |
| conv2d1 aten bf16 (MIOpen off) | 0.0017 | — | bf16 |
| conv2d2 / conv2d3 (same pattern) | 0.227 / 0.362 vs 0.0017 / 0.0019 | | |
| encoder layer 00–03 (attention+FFN) | 2.1–2.5e-3 | 0.68 | bf16 |
| q/k/v projections | 1.6–1.7e-3 | | bf16 |
| SDPA flash / efficient / math | 1.613e-3 / 1.613e-3 / 1.613e-3 | | bf16, three backends agree; `CUDNN_ATTENTION` not compiled |
| self_attn_layer_norm | 1.7e-3 | | bf16 |

### 3.3 Convolution backend × chunk size (`AUDIO_CONV_CHUNK_COMPARISON.csv`)

Relative L2 of the conv chain vs CPU fp32; every chunk size 500/128/64/32/16/8:

| path | 500 | 128 | 64 | 32 | 16 | 8 | wall (cs 500) |
|---|---|---|---|---|---|---|---|
| MIOpen bf16 (FAST) | 0.2536 | 0.2531 | 0.2530 | 0.2535 | 0.2532 | 0.2533 | 2.60 s first, 0.06 s cached |
| **aten bf16, MIOpen off** | **0.00207** | 0.00207 | 0.00207 | 0.00207 | 0.00207 | 0.00207 | **0.07 s** |
| MIOpen fp32 | 0.00207 | 0.00207 | 0.00207 | 0.00207 | 0.00207 | 0.00207 | 1.09 s |
| unfold+matmul bf16 | 0.00223 | — | — | — | — | — | 0.09 s |

Chunk size has **no** effect on error in either path; smaller chunks only lower peak memory (716 → 50 MiB).
`MIOPEN_FIND_MODE=DEFAULT` (benchmark-based find) does not complete under WSL2 (the HIP event timing
returns elapsed ≤ 0, every solver is rejected — the historical F3 finding); `HYBRID` was not needed.

## 4. Dispatch confirmation (not by env-var names)

* MIOpen on/off is decided by `torch.backends.cudnn.enabled` at call time and proven by the numbers: the
  same conv gives rel_l2 0.32 with it on and 0.0017 with it off, with a 2.6 s first-call compile on one
  side and none on the other. `MIOPEN_LOG_LEVEL=3` was captured in `worker_stderr.log`.
* SDPA backend confirmed by forcing each (`torch.nn.attention.sdpa_kernel`) and by the identical
  rel_l2 on flash/efficient/math; `CUDNN_ATTENTION` raises "No available kernel".
* dtype-cast kernels confirmed by the bit-exact cast matrix (9 dtypes × 8 targets × 20 lengths) and the
  bit-exact working paths; `GFX1151_CAST_FIX_RECEIPT.json` records the 24-check self-test
  (`self_test.all_ok = true`) run at every engine start.

## 5. Memory (`AUDIO_ENCODER_OPERATOR_MEMORY.csv`, `EXTERNAL_MEMORY_TIMELINE.csv`)

Independent-process sampler (0.5 s) + per-operator entry/exit/peak of GPU allocated/reserved/peak, RssAnon,
VmRSS, VmSwap, WSL MemAvailable. Fixed tower: worker RssAnon flat at **2.87 GiB**, GPU peak **1.29 GiB**
(1.21 weights + activations), no swap, MemAvailable ≥ 56 GiB. Unfixed tower (defect A): RssAnon
2.3 → **59.5 GiB** in 140 s, MemAvailable **50.7 MiB**, watchdog SIGTERM at 158.7 s
(`analysis/audio_tower/unfixed_stall/`).

## 6. Conclusion

With the three platform fixes shipped in `scripts/q3o_gfx1151_castfix.py` (bit-exact self-test, fail-closed),
the audio tower on the 8060S is **numerically at bf16 precision against a CPU reference** (1.7e-2 rel_l2
end-to-end; 1.6–2.5e-3 per transformer op; 1.7e-3 per conv), completes in 1.2 s for a 121 s song with no
host-memory growth, and the attention stack agrees across all three available SDPA backends. The shipped
conv path is the aten native bf16 path (MIOpen disabled process-wide), which is both the correct and the
fastest option on this device.
