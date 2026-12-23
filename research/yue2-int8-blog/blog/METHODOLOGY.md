# Methodology — W7900 YuE2 BF16 vs INT8 H128

## 1. Hardware and software pins

| Item | Pinned value |
|---|---|
| GPU | AMD Radeon PRO W7900D (reports `gfx1100`, 48 GB, 48 CUs) |
| Host OS / kernel | Ubuntu 24.04.5 LTS, kernel `6.8.0-79-generic` |
| ROCm / HIP | ROCm 10.1.0 userspace (torch wheels), HIP 7.16.26385 |
| PyTorch | `2.14.0+rocm10.1.0` |
| SGLang fork | `yiakwy-xpu-ml-framework-team/AMD-sglang-benchmark-fork` @ `5a105f03787dd0e6cea184fcff3353afa9857534` (`add_yue2`, PR #5) |
| Flash Float JIT | `yiakwy-xpu-ml-framework-team/flash-float-jit-kernels` @ `ce4bdb51fa4361591cbd7c6a3552cfe352c2d5e0` |
| Base model | `m-a-p/YuE2-3B` @ `8f24312f187763b9854adeec87e437e2b03bbff1` |
| VAE | `m-a-p/YuE2-Vae` @ `9a63959a7e34304bd31ef7bf9940ba03ee978c51` |
| INT8 delta | `yiakwy-xpu-team/YuE2-3B-INT8-H128` @ `039ec60a5fafdef914b47962234648cc12e81611` |

The exact file sizes and SHA-256 digests are in
`protocol/model_manifest.json`; the Python environment is frozen in
`environment/pip_freeze.txt`.

## 2. Source changes on top of the pinned author tree

Two minimal patches are applied before running (`patches/0001-...`,
`patches/0002-...`):

1. **W7900 optional-dependency compatibility** — guard unconditional `aiter`
   imports in three quantization modules so the ROCm runtime can import without
   AITER installed.
2. **W7900 Flash Float compatibility** — resolve `ROCM_HOME`/`rocminfo`/`hipcc`
   from the actual environment instead of hard-coded `/opt/rocm`, and compile the
   TopK extension with C++20 (required by PyTorch 2.14 headers).
3. **YuE2 VAE platform hook** — call `current_platform.optimize_vae()` for the
   YuE2 pipeline (the generic VAE loader hook was bypassed). On this host the
   actual VAE speedup comes from `MIOPEN_FIND_MODE=FAST`; `cudnn.benchmark` is
   kept off because it is slower for variable-length 1-D convolutions.
4. **Fused H128 activation quantization** — replace the ~12 PyTorch ops per
   activation block rotation (`_rotate`, absmax, scale, round, clamp, cast) with
   one HIP kernel `quantize_act_h128_kernel` that performs the Sylvester
   Hadamard-128 butterfly and per-128 int8 quantization in 3.36 µs (device
   time) with the same bf16-rounded coefficient as the Python reference. The
   original path remains available with `SGLANG_YUE2_INT8_FUSED_QUANT=0`.

The INT8 delta checkpoint was validated separately (`verify_int8_model.py`):
330 tensors = 165 `weight_int8` + 165 `weight_scale`; 165 `Int8H128Linear`
modules; `lm_head` BF16; `*.v`, `9.down`, `16.down`, `17.down` kept BF16; NAR
untouched. The `yue2-3b` registry basename is provided by a symlink to the
canonical delta directory.

## 3. Pre-registered formal experiment design

`protocol/PREREGISTRATION.json` was committed before formal execution. The
protocol contains **31 paired request specifications × 2 variants = 62 formal
requests**. The same prompt, seed, CoT, ODE steps, token budgets and VAE frames
are sent once to BF16 and once to INT8:

| Group | Requests per variant | Parameters |
|---|---:|---|
| short ODE2 EN | 6 | 1024 semantic tokens, 128 ABC tokens, 1024 VAE core frames, ODE 2 |
| short ODE2 ZH | 6 | same |
| short ODE32 EN | 6 | same, ODE 32 |
| short ODE32 ZH | 5 | same, ODE 32 |
| long 2048 ODE32 EN | 2 | 2048 semantic tokens, 128 ABC tokens, ODE 32 |
| long 2048 ODE32 ZH | 2 | same |
| full ODE32 EN | 2 | 4096 semantic tokens, 512 ABC tokens, ODE 32 |
| full ODE32 ZH | 2 | same |

Prompts are original lyrics stored in `protocol/prompts/`; the first line is the
style and the `LYRICS:` section is the lyric body. No WildSongBench text or ASR
transcript is committed.

Serving is single-process SGLang YuE2 pipeline (`bs=1`, sequential requests,
warm caches, `--warmup-mode off`), reached through `POST
/v1/audio/generations`. Warmups, pilots, diagnostics, failures and retries are
recorded separately and never count toward the 62 formal requests. Every formal
request must return HTTP 200, a 48 kHz stereo WAV and finite timings; early EOS
is a valid observed outcome, not a failure.

Measurement definitions:

- **Client wall**: `perf_counter` around the HTTP POST (loopback + server).
- **Server inference**: `inference_time_s` from the server response.
- **Stages**: AR (`yue2_timing.total_seconds`, with ABC and semantic sub-times),
  NAR (`yue2_nar_seconds`), VAE (`yue2_vae_seconds`), actual audio duration
  (`yue2_audio_seconds` and WAV header/frames).
- **RTF**: server inference seconds divided by actual generated audio seconds
  (lower is faster; `<1` is faster than real time). Client RTF uses client wall.
- **Early EOS**: semantic phase ended with `truncated=false` before the
  requested semantic token budget (for the 4096-token full requests this is
  identical to the previously reported long-song early EOS issue).
- **Memory**: server `peak_memory_mb` (PyTorch peak reserved) and board VRAM
  sampled from the selected DRM GPU device `mem_info_vram_used` attribute at ≥20 Hz during
  each request (peak sample). Both are reported; the board value includes the
  server process plus CUDA/ROCm context overhead.
- **Audio**: SHA-256, bytes, sample rate, channels, duration, RMS, peak,
  clipping fraction, silence fraction, plus objective spectral/onset diagnostics
  computed by `scripts/audio_diagnostics.py`.

Paired comparisons use `ratio = BF16 / INT8` per specification (same seed and
parameters). Ratios > 1 mean INT8 is faster. Group summaries report n, mean,
median, sample standard deviation, min and max. The 40.96 s subset is defined
by `semantic_output_tokens == 1024` and audio duration 40.9587 ± 0.05 s.

## 4. Kernel evidence

- `scripts/verify_int8_model.py` verifies checkpoint structure/load.
- `sglang/srt/models/yue2/csrc/test_gemv.py` checks BF16 JIT GEMV correctness,
  INT8 block GEMV correctness against a dequantized BF16 reference (relative L2
  ≤ 0.05 gate) and fallback paths.
- `scripts/benchmark_kernels.py` microbenchmarks actual AR shapes (`q/o`, `k/v`,
  `gate/up`, `down`, `lm_head`) for `F.linear`, BF16 JIT GEMV and INT8 block
  GEMV, plus fused vs reference activation quantization parity and timing.
- A real HTTP generation request is profiled with `SGLANG_YUE2_PROFILE` /
  `torch.profiler`, exporting a Chrome trace that is parsed into kernel launch
  counts and a timeline CSV. The raw trace is archived on persistent NFS; the
  public package includes the summary, timeline, size and SHA-256.
- `scripts/analyze_trace.py` summarizes GPU kernel launches; INT8 evidence
  requires non-zero `gemv_int8_block_kernel` and `quantize_act_h128_kernel`
  launches during generation, with zero such launches in the BF16 trace.

## 5. Quality methodology and limitations

- Objective audio diagnostics are reference-free and are **not** a MOS model.
- Lyrics coverage uses `openai/whisper-small` (multilingual, deterministic
  decoding) on generated WAVs. English uses word-level Levenshtein error rate;
  Chinese uses character-level error rate; coverage = `1 - edit_distance /
  reference_units`; multiset token recall/precision are also reported. Raw ASR
  transcripts are restricted artifacts stored only on persistent NFS; the public
  package contains numeric metrics, lengths, SHA-256 and archive IDs.
- Paired 128 kbps MP3 excerpts are provided for human listening. **Human
  listening/MOS evaluation is not completed** and is marked pending.
- No official WildSongBench scoring, MuQ/PER/Q3O re-run, or multi-GPU/batched
  scaling is claimed for this INT8 experiment. The study is a single W7900D,
  batch-1, paired engine/kernel evaluation.
- Seeds and prompts reproduce the request definition, not bit-identical audio
  across devices; GPU split-K/atomic accumulation makes even same-GPU repeats
  non-bit-exact.
