# Accelerating YuE2 Music Generation Beyond Real Time with INT8 and AMD ROCm on Radeon GPUs

*Engineering draft for joint review by Alex Zhang and Yi Wang. Authorship, attribution, and publication are pending confirmation.*

YuE2 produced **24.09 hours of audio in 22.60 cumulative hours of client time** on one Radeon RX 7900 XTX workstation. Of the 384 offline generation requests, 308 finished in less time than it took to play the resulting song. The other 76 tell us why a single throughput number needs context.

We measured each request from the client and divided the sum of elapsed times by the sum of audio durations. This gives a duration-weighted real-time factor (RTF) of **0.9382**. The median request RTF was 0.9109, and the 95th percentile was 1.1062. The [generation ledger](qualification-v1.1/execution-v1.6/closeout-rx7900xtx-final/public_evidence/generation_384.csv) includes every candidate, including ten that reached at least one generation limit. These timings describe offline throughput. Streaming time to first audio remains unmeasured.

## What the GPU does for each token

The [YuE2 H128 checkpoint](https://huggingface.co/yiakwy-xpu-team/YuE2-3B-INT8-H128) supplies quantized weights for the autoregressive decoder. At each step, the changing activations still need to be transformed and quantized. We kept the language-model head and designated projections in BF16. The [runtime record](qualification-v1.1/execution-v1.6/closeout-rx7900xtx-final/public_evidence/hardware_identity.json) identifies the 165 patched modules and the exceptions.

Our [HIP implementation](qualification-v1.1/execution-v1.4/rx7900xtx-wsl2-int8-only/patches/0001-sglang-gfx1100-compat-fused-int8-quant-server-identity.patch) assigns a block of 128 threads to 128 activation values. Each thread loads one value. Seven rounds of additions and subtractions implement the Hadamard transform using two buffers in shared memory. The kernel normalizes the result, rounds it to BF16, finds the maximum absolute value across the block and writes INT8 values with their scale. Keeping the intermediate work inside one kernel avoids dispatching the individual operations from Python.

A separate matrix-vector kernel consumes the packed inputs. Its compiled gfx1100 code contains [16 occurrences of `v_dot4_i32_i8`](qualification-v1.1/execution-v1.6/closeout-rx7900xtx-final/public_evidence/isa_summary.json). This is a static instruction count for the integer dot-product path. We did not measure dynamic instruction counts or WMMA throughput.

The SGLang fork already provided graph replay. To check which path the worker used, we counted calls during [18 instrumented requests after warm-up](qualification-v1.1/execution-v1.6/closeout-rx7900xtx-final/public_evidence/graph_request_counts.csv). We observed 42,547 autoregressive graph replays, 1,152 velocity graph replays for the non-autoregressive stage, and 35 eager decode steps. These hooks establish execution coverage. A separate graph-on versus graph-off experiment would be needed to assign a speedup to graphs alone.

## How much time does fusion save?

We first replayed the same eight token trajectories through both implementations. Across 48,888 timed steps per arm, fusion saved 177.9 seconds, a **1.2115×** ratio of reference to fused time. Separate stage instrumentation put the ratio at 6.6567× for activation quantization and 1.0271× for matrix-vector work. The rest of each step limits how far the end-to-end result can move.

We then let the model sample tokens in [76 paired comparisons](qualification-v1.1/execution-v1.6/closeout-rx7900xtx-final/public_evidence/f07_pairs_152.csv). Both arms used the same INT8 weights and matrix-vector implementation. We changed activation quantization between the original Python path and the fused HIP path. The table divides total reference client time by total fused client time within each group.

| Semantic token budget | Pairs | Time ratio | 95% interval clustered by prompt |
|---|---:|---:|---:|
| 1,024 | 20 | 1.1632× | 1.1305–1.1807 |
| 2,048 | 20 | 1.1817× | 1.1608–1.2225 |
| 4,096 | 12 | 1.2006× | 1.1259–1.3238 |
| Natural length | 24 | 1.0784× | 0.9403–1.1999 |

A budget caps the sequence length. Different sampled tokens can change where a song ends. In the natural-length group, the reference produced 198.07 seconds of audio per request on average and the fused path produced 203.74 seconds. The elapsed-time interval includes 1. A reliable reduction in time to finish an unconstrained song remains unproven. The 0.9382 RTF above describes the complete production run, independently of this comparison.

## From latent audio to a waveform

For the VAE decoder, we compared default MIOpen search with an isolated cache against `MIOPEN_FIND_MODE=FAST` with the campaign cache. On [48 real latent inputs](qualification-v1.1/execution-v1.6/closeout-rx7900xtx-final/public_evidence/vae_timing_raw.csv), the sum of steady-state per-input medians fell from 1,644.7 to 112.6 seconds. That **14.60×** ratio applies only to the decoder in these configurations. Cache state differed and we did not trace the solver for each launch.

All 48 inputs and three boundary cases met the numerical tolerances. None of the 51 paired PCM24 outputs matched byte for byte. The native speech evaluator changed the winning candidate on one of 24 prompts. We also found that two numerical references for INT8 disagreed at rounding boundaries. The production kernel failed the original forced-replay thresholds. We kept that kernel and its measured outputs for this study. [The numerical review](RELEASE_REVIEW.md) explains why we make no lossless or quality-parity claim.

## How the songs scored

WildSongBench supplied 94 Chinese and 98 English prompts. We generated two candidates per prompt and scored both. For each candidate, the evaluator kept the best of four speech-recognition runs. We then selected one candidate per prompt using phoneme error rate (PER), resolving ties by edit count, absolute phoneme-length difference and candidate index. Micro PER is total edits divided by total reference phonemes.

| Population | Micro PER ↓ | SongBench | MuQ-MuLan | AllMusicCaps | Q3O out of 5 |
|---|---:|---:|---:|---:|---:|
| All 384 | 17.755349% | 6.709830 | 0.501164 | 0.405755 | 4.702172 |
| Selected 192 | 8.410751% | 6.720979 | 0.503760 | 0.409897 | 4.709890 |

Selection directly favors lower PER. The change between rows reflects which songs were retained. Q3O played no role in selection. Its prompt-level, language-stratified [bootstrap intervals](qualification-v1.1/execution-v1.6/blog-review/numeric/five_metrics_ci.csv) were 4.6213–4.7745 and 4.6285–4.7836, respectively. An automated judge cannot establish listener preference.

The RX 7900 XTX system ran Windows 11, WSL2 Ubuntu 24.04.3, ROCm 10.1.0 and PyTorch 2.14.0+rocm10.1.0. The [capacity patch](qualification-v1.1/execution-v1.4/rx7900xtx-wsl2-int8-only/patches/0003-v14-24gb-memory-controls.patch) limited idle graph sessions and retained one active velocity graph shape. [Windows adapter counters](qualification-v1.1/execution-v1.4/rx7900xtx-wsl2-int8-only/memory_384.csv) recorded shared memory use throughout the campaign, with a maximum sampled peak of 6.50 GiB. These counters include desktop activity. The card's 24 GB of dedicated VRAM does not describe the entire memory footprint.

We ran the Qwen3-Omni BF16 judge separately on Radeon 8060S with native Windows ROCm and a WSL2 controller. Expert weights for 42 layers stayed resident and six streamed from storage. Evaluation time is excluded from generation RTF. Of 223 matching audio files scored with an earlier W7900D protocol, 177 received identical Q3O scores. We report the Windows protocol separately and draw no cross-device equivalence conclusion.

If you are tuning a similar model, start by fixing the token trajectory to isolate the kernel change. Then let the model sample freely and report both elapsed time and audio duration. In this study those measurements answer two different questions a developer cares about. How much work did the kernel save per step? How long did the user wait for the song?

[Reproduce the measurements from the exported data](README.md) · [Listen to the model authors’ examples](https://yiakwy-xpu-ml-framework-team.github.io/AMD-sglang-yue2/)

The examples come from the authors' demonstration. This study did not conduct a listening panel or repeat the 384-song campaign with BF16 generation.
