# RC7.4-Y Q3O Root-Cause / Recovery Report

## Verdict

Q3O is **executable at the official selected-set protocol on a 48 GB
W7900D** with the recovered frozen scorer and weights. Fresh selected-set
score: **4.5833 / 5** (official YuE2 paper reference 4.6819), a descriptive
delta of **−0.099** on four deliberately extreme pilot prompts.

## Why the official engine does not run unmodified

* The frozen `PaperQ3OScorer` requires `flash_attn==2.8.3`; the bundled wheel
  is the ROCm/Triton-AMD fork and the admission check passes on gfx1100.
* The actual blocker is `vllm==0.14.0`: the pinned wheel is CUDA-only and
  resolves to `UnspecifiedPlatform` on ROCm, so `LLM(...)` cannot construct.
* Even a working vLLM would not fit: the 30B-A3B thinker is ~62.4 GB bf16
  against 47.98 GiB VRAM.

## Port (R2, declared)

`scripts/q3o_rocm_engine.py` + `q3o_rocm_runner.py`:

* keeps `PaperQ3OScorer`, frozen candidate weight lookup, `score_judgement`,
  traditional-key MIREX override and aggregation untouched;
* replaces only the judge engine with a thinker-only
  `Qwen3OmniMoeForConditionalGeneration` transformers/SDPA path
  (`enable_audio_output=False`, greedy, max_new_tokens 1024, EOS 151645);
* reproduces vLLM's audio preprocessing (pad to hop 160, Whisper mel,
  full-song feature mask — **no 30 s truncation**);
* explicit `device_map` with hybrid streaming: dense parts on GPU, expert
  weights of tail layers in pinned CPU memory, one H2D copy per selected
  expert; bf16 everywhere, no quantization;
* deterministic routing (stable top-k, lowest-index tie-break);
* opens the frozen scorer's flash-attn gate and capture wrapper unchanged.

## Frozen assets / identity

* Qwen3-Omni-30B-A3B-Instruct @ `26291f793822fb6be9555850f06dfe95f2d7e695`,
  23 files / ~65.7 GiB, every SHA-256 verified against `assets.lock.json`.
* `wsb_q3o_candidate_weights.jsonl` identity and per-row weight hashes
  verified by the frozen scorer.
* Q3O support config and code hashes verified by `q3o_preflight.py`
  (`flash_attn_admission_passes_on_rocm=true`,
  `vllm_engine_unusable_on_gfx1100=true`, `key_venv_ready=true`).

## Fresh pilot result (official selected set, S3 = B4-Safe)

| prompt | lang | Q3O (0–5) | judge tokens | finish | wall |
|---|---|---:|---:|---|---:|
| 022 | zh long | 4.8333 | — | stop | ~81 s |
| 031 | zh short | 3.5000 | — | stop | ~38 s |
| 101 | en long | 5.0000 | — | stop | — |
| 120 | en short | 5.0000 | — | stop | — |
| **mean** | | **4.5833** | | | |

* `audio_frames` 17,860–21,984 = 178.6–219.8 s of audio at the tower's
  100 Hz feature rate; the whole song is passed, no truncation.
* Peak allocated VRAM ≈ **44.26 GiB** (≤ 47.98 GiB), model ready in ~56 s.
* Key worker: frozen madmom 0.16.1 in Python 3.10.18; prompt 31 has no
  requested key, so the key dimension weight is zero and is dropped by the
  official rule (not silently scored).
* All four selected judgements parsed as complete; no `finish_reason=length`,
  no invalid score. No sample was filtered.

S0 (B3 reconstructed) audio is byte-identical to S3 for all selected
candidates, so the same Q3O values apply to both arms by audio identity.

## Gap analysis

* Q3O is the closest metric to the paper (−0.099 on a 4-prompt extreme
  pilot), consistent with the judge being a protocol-faithful port.
* The gap is **not** attributable to B4-Safe: B4-Safe audio equals B3 audio
  bit-for-bit.
* The remaining gap is within the noise of four extreme prompts and a
  cross-backend (transformers vs vLLM) judge; a 192-prompt campaign is
  required before any population claim.

## Not claimed

* Q3O CUDA/vLLM numerical equivalence (requires an NVIDIA host).
* All-16 Q3O scores as independent runs: S0 is mapped by exact audio identity;
  S3 all-8 is being scored to complete the all-candidate table.
* Any quality admission from four prompts.
