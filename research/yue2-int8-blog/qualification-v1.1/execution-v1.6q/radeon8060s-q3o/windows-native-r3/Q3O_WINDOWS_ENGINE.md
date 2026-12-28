# Q3O Windows-native engine (mission R3) — Qwen3-Omni-30B-A3B-Instruct BF16 on the Radeon 8060S

Engine variant (formal run): `ROCM_PORTED_Q3O_SDPA_WIN_R3+HYBRID_DISK` — 42 of 48 MoE layers GPU-resident, 6 layers
streamed from the safetensors shards through a read-only Windows mmap with double-buffered prefetch. Code:
`scripts/q3o_win_worker.py` (Windows GPU worker), `scripts/q3o_win_bridge.py` + `scripts/q3o_rocm_runner_win.py`
(WSL2 control plane), `scripts/q3o_supervisor_win.py` (supervisor), `scripts/q3o_mem_watchdog_win.py` (Windows memory
watchdog), `scripts/q3o_platform_baseline.py` + `scripts/q3o_platform_matrix.py` (numerical audit),
`scripts/q3o_win_budget_probe.py` (GPU memory budget), `scripts/q3o_expected_audio_lengths.py` (independent
full-audio lengths), `scripts/q3o_receipt_validation.py` (single validity predicate), `scripts/r3_environment.py`,
`scripts/r3_evidence.py`, `scripts/r3_final_report.py`, `scripts/r3_remote_verify.py`, `analysis/*.py`.

## 1. Architecture (mission §5: control plane in WSL2, inference on Windows-native ROCm)

```
frozen WildSongBench evaluator (WSL2, CPU only, byte-identical, hash-gated)
  wsb_eval.py score -> mot_infer.eval_worker.run -> wsb_q3o.PaperQ3OScorer.score(row)
    -> LocalVllmQwenJudge.judge_score (frozen _build_audio_input: chat template + qwen_omni_utils.process_mm_info,
       librosa 0.11.0 / soundfile 0.13.1 / libsndfile 1.2.2 -> float32 16 kHz PCM)
    -> _generate_text -> self.llm.generate([inp], sampling_params)   <-- engine boundary (same stitch as every ROCm engine since v1.4)
         ||  TCP 127.0.0.1:47100 (the WINDOWS worker connects OUT into WSL2; WSL2->Windows is blocked by the
         ||  Hyper-V firewall and no firewall setting is changed; a per-run token file authenticates both ends)
         \/  q3o_win_worker.py (Windows native, torch 2.12.0+rocm7.14.1 / HIP 7.14.60850, gfx1151)
    <- {text, token_ids, finish_reason, input_ids, prompt sha256, PCM sha256, metrics, canary pre/post}
  <- frozen parser / frozen weights / traditional-key MIREX override (key worker, WSL2 CPU) -> receipt
```

Process management: `q3o_supervisor_win.py` (WSL2) drives the frozen `wsb_eval.py score` and asks a Windows-side
babysitter (`scratch/r3/win_babysitter.ps1`, started once from Windows) through `LAUNCH_request.json` /
`LAUNCH_result.json` to start the worker and its watchdog. A Windows process started from inside WSL keeps the
interop console alive for its whole lifetime, so long-lived Windows processes must be started from the Windows side.

Why the split: the frozen evaluator is Linux-only (`import fcntl`, `.venvs/*/bin/python`, Python 3.12.11 lock,
madmom key worker on Python 3.10.18) and hash-gated (`release.json`); keeping it byte-identical preserves the
receipt identity (`code_files`) used since v1.3. The control plane never creates a HIP/GPU-PV context
(`HIP_VISIBLE_DEVICES=""`, `torch.cuda.get_device_name` / `synchronize` shimmed — the only Windows compatibility
patch on the frozen path, journaled in `headless_shims`). The Windows libsndfile build rounds MP3 samples
differently from the Linux build (same sample count, max |diff| 1.8e-7), so the PCM always comes from the frozen
decoder on the control plane and its sha256 is verified on both sides.

Per-request cross-checks (both sides independently): PCM sha256 and sample count, prompt sha256, sampling
parameters, model identity, input-token count, generated-token count and finish_reason, control-plane re-decode of
the generated ids with its own tokenizer (must equal the worker text), `feature_frames == ceil(input_samples/160)`,
engine variant and runtime fingerprint (constant over the run), audio-tower chunk guard.

## 2. Numbers (inherited from the frozen v15 module, sha256 66f2f32b...)

* weights: BF16 original safetensors, revision `26291f793822fb6be9555850f06dfe95f2d7e695`, 23/23 asset sha256 verified
  at every worker start (`WINDOWS_MODEL_IDENTITY.json`); no INT8/INT4, no GGUF.
* preprocessing: vLLM-parity `pad_to_hop_length` + `Qwen3OmniMoeProcessor` (WhisperFeatureExtractor), `truncation=False`.
* decoding: greedy (`do_sample=False`, temperature/top_p/top_k None), `max_tokens=1024`, eos 151645.
* routing: `STABLE_SORT_TOPK_LOWEST_INDEX_TIES` (frozen `deterministic_topk`), all 48 MoE blocks patched.
* components: audio tower, text embedding, all 48 MoE layers, attention, LM head; `enable_audio_output=False`
  (talker / code2wav never instantiated); vision encoder never executed (a forward hook raises if it ever runs;
  `visual_forward_calls` is 0 in `Q3O_COMPONENT_LOADING.json`).

## 3. Platform-specific decisions, each verified against the frozen behaviour

| item | decision | evidence |
|---|---|---|
| SDPA backend | MATH forced process-wide; flash / efficient fused kernels raise `hipErrorInvalidValue` or return garbage (rel_l2 5-30) on gfx1151 torch 2.12.0+rocm7.14.1 | `fused_sdpa_probe.json`, baseline `sdpa_bf16_MATH_*` (rel_l2 1.6e-3) |
| convolutions | MIOpen disabled, aten native bf16 conv (as in v16q) | baseline `conv_bf16_aten_native*` (1.7e-3), audio-tower validation |
| MoE loop | decode steps (sequence_length == 1): hit experts from ONE stable sort + ONE host sync per layer (same operands as the frozen loop); prefill: frozen row order with one host sync; experts through `F.linear` with their own weights (identical kernels); accelerate dispatch hooks removed and inputs handed over on the device | `moe_forward_selftest`: bit-exact vs the frozen closure (decode + prefill) |
| streamed experts | `PrefetchDiskStreamedMoe`: frozen `DiskStreamedMoe` semantics with two staging buffers and a copy stream (next expert copied while the current one computes); Windows `mmap.ACCESS_READ`, no `posix_fadvise` | `streamed_prefetch_selftest`: bit-exact vs the frozen sequential path on real streamed layers |
| audio-tower chunk guard | `feature_lens` / `chunk_num` / `chunk_lengths` / after-CNN lengths verified with CPU integer references BEFORE the official forward builds its Python lists; output rows verified after | `audio_tower_guard` events, `Q3O_AUDIO_ENCODER_VALIDATION.json` |
| platform canary | 15 CPU-referenced checks of the R2 failure family (casts, reductions, argmax, pad_sequence, slice writes, RoPE, SDPA backend) at start, before and after every generation; a failed canary invalidates the response and the validator refuses the receipt | `platform_canary` in every result, `validate_q3o_receipt` |
| placements validated | 30/18, 33/15, 36/12, 42/6, 48/0 all produce identical outputs for B_p020_c1; 48/0 needs up to 87 GiB WDDM committed on 360-s songs (unsafe), 42/6 peaks at 71 GiB | `Q3O_MEMORY_PLACEMENT.json`, watchdog timelines |

## 4. Equivalence evidence

* B_p020_c1: Q3O **3.888888888888889**, 130 generated tokens, prompt 2078 tokens — identical across the placements
  30/18, 33/15, 36/12, 42/6, 48/0, every MoE loop variant, both streamed-expert implementations, and equal to the
  W7900D v1.3 reference (3.888888888888889).
* Calibration (mission §9), 8 slots x 3 repeats, all bit-identical across repeats (score, tokens, token ids,
  prompt sha256, input ids sha256): B_p020_c1 3.888888888888889, B_p014_c1 1.6, B_p059_c0 5.0, B_p172_c1 5.0,
  B_p189_c1 5.0, B_p094_c1 2.75, B_p080_c1 5.0, B_p112_c1 5.0. W7900D reference: 3.888888888888889, 1.0, 5.0, 5.0,
  4.814814814814815, 2.25, 5.0, 5.0 -> 5/8 equal; prompt token counts identical for all 8.
* Audio tower, real songs, GPU bf16 vs CPU bf16 on the same frozen features: B_p020_c1 (12 148 frames -> [1579, 2048])
  rel_l2 0.01677; B_p112_c1 (36 000 frames -> [4680, 2048]) rel_l2 0.01684; 3 repetitions bit-identical.
* Cross-device: free-text reasoning diverges under bf16 kernel differences between gfx1100/vLLM-flash-attn and
  gfx1151/MATH-SDPA. Strict cross-device equivalence is therefore **not** claimed; the Windows results are reported
  as an independent runtime protocol and compared with the historical same-audio set in `Q3O_CROSS_DEVICE_COMPARISON.csv`.

## 5. Memory and throughput (native Windows, WDDM)

Budget probe (`Q3O_WINDOWS_MEMORY_BUDGET.json`): 80 GiB allocated / 85.5 GiB WDDM committed without a cliff, canary OK
at every level, bf16 GEMM 30-34 TFLOPS, 1-GiB copy 161-190 GB/s. Formal placement 42/6: 56 GiB committed after load,
~71 GiB peak on the longest prefills (MATH-SDPA attention matrices), system available >= ~25 GiB. Watchdog: kills only
the worker (by PID) above 86 GiB committed, below 8 GiB system available, or on wall time. Throughput is power/thermal
limited at ~0.3 s/token sustained (~100-140 s per song); cool-GPU micro-benchmarks (127-170 ms/token) are not
representative.

## 6. What is NOT claimed

* No cross-device strict equivalence (see §4); historical scores are never mixed into the R3 result set.
* The platform can fail after long uptime / heavy load (R2 and the pre-reboot R3 measurements); the per-request canary
  makes every receipt self-certifying for the platform state at the time of its generation.
