# 01 — Compatibility RCA: running the frozen Q3O on gfx1100 (Mission M2/M4)

Failure-first record. Every claim below is backed by a captured command +
result; scripts are in `scripts/q3o_*`, receipts under
`/data/yue2-runs/q3o_48g/` (public copies: numeric/哈希 only, see
`05_INDEPENDENT_AUDIT.md`).

## RCA-C1 — "flash-attn 2.8.3 is CUDA-only ⇒ Q3O impossible on ROCm"

* **Before (repo claim):** `docs/KNOWN_LIMITATIONS.md` #3 and README §8:
  "Q3O not tested — requires flash-attn 2.8.3 (CUDA-only kernel library);
  `RuntimeError('Q3O protocol requires FlashAttention 2.8.3…')` on any ROCm
  host."
* **Reproduce:** `import flash_attn` in the frozen metrics venv (no env
  override) → `ImportError: libcudart.so.12: cannot open shared object file`
  (the wheel's CUDA `.so`, 998 MB, links `libcudart.so.12/libtorch_cuda.so`).
* **Root cause:** the statement is true for the wheel's *CUDA binary* but
  false for the package: the bundled
  `vendor/wheels/flash_attn-2.8.3-cp312-cp312-linux_x86_64.whl` is built from
  the **ROCm/flash-attention fork** and ships `flash_attn_triton_amd` (AMD
  Triton kernels). `flash_attn/flash_attn_interface.py` picks the backend at
  import: `FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE` (set system-wide on this
  rig by the AMD one-click runtime) selects the Triton-AMD path and the
  import succeeds with `__version__ == '2.8.3'`.
* **Fix:** none required — the frozen admission gate
  (`wsb_q3o.py:24-26`) passes on ROCm **unmodified**.
* **After:** preflight receipt `flash_attn_admission_passes_on_rocm: true`
  (import backend = triton_amd; the unused CUDA `.so` stays unloadable).
* **Negative control:** unsetting the env var reproduces the original
  ImportError deterministically.
* **Correction to repo docs:** the actual CUDA-only blocker is **vLLM
  0.14.0** (below), not flash-attn. KNOWN_LIMITATIONS is updated in this PR.

## RCA-C2 — vLLM 0.14.0 engine unusable on gfx1100 (the real Path A blocker)

* **Reproduce** (metrics venv, exact official construction path):
  1. `from vllm import LLM` → imports OK (the CUDA `_C.abi3.so` is lazily
     loaded; `ldd` shows `libcudart.so.12/libcuda.so.1/libtorch_cuda.so ⇒
     not found`).
  2. `from vllm.platforms import current_platform` →
     `UnspecifiedPlatform`; `is_cuda()=False`, `is_rocm()=False`
     (`torch.version.cuda` is None on ROCm torch; the wheel's CUDA platform
     probe fails, and its ROCm plugin is never selected by this wheel).
  3. `EngineArgs(model=…).create_engine_config()` (what `LLM(...)` runs) →
     **`RuntimeError: Device string must not be empty`** — the exact failure
     point of the unmodified official judge on this host.
* **Root cause:** the pinned `vllm==0.14.0` exists only as the CUDA wheel in
  this environment; no ROCm build of 0.14.0 matches this stack, and AMD's
  vLLM ROCm support targets CDNA (MI2xx/MI3xx)/RDNA4 — not gfx1100 (RDNA3).
* **Why not install a ROCm vLLM anyway:** (a) version lock violation
  (`metrics.installed.lock.txt` pins 0.14.0) with no ROCm 0.14.0 wheel;
  (b) even a hypothetical working build has no weight-CPU-offload for V0,
  and the thinker needs ~62.4 GB bf16 > 47.98 GiB VRAM; (c) mission rule:
  no blind stack surgery.
* **Fix (design decision):** keep 100 % of frozen scoring code; replace only
  the judge engine with a Transformers (SDPA) port that reproduces vLLM
  0.14.0's model path for this checkpoint:
  * `Qwen3OmniMoeForConditionalGeneration` thinker-only — matching vLLM
    0.14.0's registry, which maps this architecture to
    `Qwen3OmniMoeThinkerForConditionalGeneration` (text output; talker/
    code2wav never constructed → official `enable_audio_output=False`
    flag, equivalent to `disable_talker()`);
  * same checkpoint files, bf16, greedy (`temperature=0 ⇒ argmax`),
    `max_new_tokens=1024`, eos `<|im_end|>` (151645) — the frozen
    `LocalVllmConfig` values;
  * vLLM's audio preprocessing parity: `pad_to_hop_length(160)` +
    Whisper mel + the frame-count rule
    (`vllm/.../qwen3_omni_moe_thinker.py::_call_hf_processor`),
    reproduced in `scripts/q3o_rocm_engine.py` and unit-tested;
  * M-RoPE equivalence: for audio-only prompts both vLLM
    (`get_mrope_input_positions`) and HF (`get_rope_index` fallback when no
    image/video grid is present — verified in the installed 4.57.6 source)
    reduce to plain contiguous positions on all three axes; audio tokens
    get consecutive `arange` positions in both.
* **After:** single-song closed loop on real frozen audio (M3 receipts).
* **Negative control:** the patched judge refuses to construct if the
  placement plan does not fit the measured free VRAM; the frozen scorer's
  flash_attn gate and its `llm.generate` capture wrapper keep running
  unmodified (verified by the `raw_decode` receipts they produce).

## RCA-C3 — 48 GiB < 62.4 GiB thinker: mandatory CPU offload (Path C)

* **Facts (from the pinned config.json, analytic + runtime-verified):**
  * experts: 48 layers × 128 experts × (3 × 2048 × 768) params × 2 B =
    57.96 GiB;
  * dense (attn+gate+norms+embed+lm_head+audio tower): ≈ 4.5 GiB;
  * KV cache: 48 × 4 kv-heads × 128 × 2 × 2 B = 98,304 B/token ⇒ ~0.63 GiB
    for a 6.5 k-token prompt+completion.
* **Design:** explicit, receipted `device_map` (not "auto") computed from a
  live `torch.cuda.mem_get_info` probe + exact per-module byte math
  (`scripts/q3o_rocm_engine.plan_placement`); two cross-verified variants:
  * `layered` (baseline): whole decoder layers on CPU (accelerate dispatch
    + hooks — the official offload mechanism);
  * `hybrid`: all dense parts on GPU; only the tail layers' expert weights
    stay in **pinned** CPU memory and stream per forward (one contiguous
    pinned buffer per expert; a single H2D copy per selected expert;
    identical MLP module code and op order ⇒ identical arithmetic).
* **First-round constraint honored:** no quantization, no dtype change, no
  weight edits — bf16 everywhere; the 4-bit/8-bit option was never used.
* **Results:** `02_MEMORY_AND_OFFLOAD.md`.

## RCA-C4 — downloader/egress-proxy environment issues (mission-support)

* uv wheel downloads stall behind the egress proxy (documented repo
  limitation): the frozen key venv (`prepare --install`) hung 18+ min on a
  33 MB scipy wheel → **fix:** installed the exact same pinned set with
  plain pip (documented workaround), then verified every pin via the key
  worker's own lock check (`KEY_ENV_VERIFIED`, all 9 pins match, Python
  3.10.18).
* hf-mirror throttles long-lived connections to <1 MB/s after the first
  ~20 GB; fresh connections start at ~5–7 MB/s each → the 71.09 GB judge
  download used the official `download()` acceptance (sha256 per file) with
  a chunked parallel transport; the official function re-verified every
  file (`downloaded=[]`, `already_verified=24`).

## RCA-O1 — second song in the same process OOM'd (layered, 360 s song)

* **Before:** S3 smoke (longest song, 2 attempts in one process): attempt 1
  complete, attempt 2 → `torch.OutOfMemoryError: HIP out of memory. Tried to
  allocate 1.29 GiB … 1.06 GiB is free` inside the audio tower `conv2d2`
  (MIOpen workspace request).
* **Root cause:** HF's default dynamic KV cache stays attached to the thinker
  after `generate` returns (`GenerationMixin._cache`), so the finished song's
  KV tensors (~0.6 GiB for 5.6 k prompt + 0.5 k completion) plus allocator
  fragmentation were still resident when the next song's audio tower asked
  for its ~1.3 GiB conv workspace; with 36 expert layers resident the plan
  only left ~3.5 GiB headroom.
* **Fix (no numerical effect):** release `thinker._cache`, `gc.collect()`,
  `torch.cuda.empty_cache()` after every song; default reserve raised from
  3.0 GiB to 4.0 GiB (`layered`) / 4.5 GiB (`hybrid`) in the placement
  planner (one fewer resident expert layer). Per-song peak now receipted
  (`vram_peak_alloc_gib`).
* **After:** same test (S3 v2): attempt 1 and 2 both complete; peak allocated
  45.61 / 45.69 GiB on a 47.98 GiB card.
* **Negative control:** the pre-fix log (`smoke_S3_layered_longest.log` of
  the first run) reproduces the OOM deterministically at attempt 2.

## RCA-H1 — hybrid layout: expert weights unreadable at load time ("meta tensor")

* **Before:** `hybrid` placement with a sub-layer `device_map`
  (`…mlp.experts → cpu`) → `NotImplementedError: Cannot copy out of meta
  tensor` when pinning expert buffers.
* **Root cause:** with an explicit `device_map` containing `cpu` targets,
  transformers/accelerate leave those parameters on the **meta device** and
  materialise them lazily inside the module's forward hook ("Some parameters
  are on the meta device because they were offloaded to the cpu"). The
  layered variant works because the hooks load the CPU layers on first use;
  code that reads `.weight.data` at load time sees meta. Also relevant for
  review: `_load_state_dict_into_meta_model` resolves a parameter's device by
  an **unanchored regex search** over all device_map keys (longest-first
  string order), which is why keys like `thinker.model.layers.4` do not
  collide with `…layers.47` only thanks to the trailing digit pattern.
* **Fix:** hybrid is built on top of the layered load: streamed layers'
  experts and dense parts are read **directly from the sha256-verified
  safetensors shards** (via `model.safetensors.index.json`) into pinned host
  buffers / GPU tensors, then the layer's accelerate hooks are removed.
* **After:** S6 (hybrid, 74.7 s song): complete, 5.0, 78 s cold / 62 s warm
  (vs 125 s layered), peak 43.2 GiB.

## RCA-H2 — hybrid layer forward: RoPE cos/sin on CPU

* **Before:** `RuntimeError: Expected all tensors to be on the same device,
  but found at least two devices, cuda:0 and cpu!` in `apply_rotary_pos_emb`.
* **Root cause:** `thinker.model.rotary_emb` was not in the device map, so
  cos/sin were computed on CPU and the (now removed) accelerate hooks had
  been moving them per layer.
* **Fix:** `thinker.model.rotary_emb → gpu` in both placement maps (RoPE
  tables are computed on the GPU as in vLLM); `rotary_emb.to("cuda")` in the
  hybrid installer.
* **After:** S6 complete (above).

## RCA-D1 — token-level run-to-run nondeterminism of the judge (→ per-song score jitter)

* **Before:** identical inputs/weights/greedy settings produced different
  generations: S3 (layered, 360 s song) in-process repeat: score equal but 461
  vs 482 tokens; fresh process (S5): 4.862 → 4.517; a placement change
  (36→34 resident layers): 4.379. Hybrid in-process repeat: 358 vs 308 tokens.
* **Reproduce / bisect** (`scripts/q3o_determinism_probe.py`,
  `scripts/q3o_layer_probe.py`, receipts in `preflight/`):
  * audio tower output: max |Δ| = 0.0 (deterministic);
  * prefill hidden states: embeddings and layer 0 identical, **layer 1 output
    differs** (max |Δ| 1.5), all later layers inherit the difference;
  * inside layer 1: attention 0.0, router GEMM 0.0, single-expert MLP 0.0,
    `index_add_` 0.0 — but **`torch.topk` returned different expert indices
    for identical weights** (`topk_values_max_diff = 0.0`,
    `topk_indices_equal = False`), MoE output |Δ| 0.035;
  * **523 of 1685 tokens have an exact tie between the 8th and 9th router
    weight** (bf16 router logits ⇒ identical softmax probabilities across
    experts), so the unstable top-k changes the expert SET.
* **Root cause:** ROCm's `torch.topk` is not stable for tied values
  (micro-test: 4 consecutive calls on the same tensor disagree; even the
  selected SET differs). HF's reference MoE loop relies on it.
* **Fix:** `deterministic_topk` = stable descending sort, first k — equal
  weights ordered by **lowest expert index** (unit-tested); installed on all
  48 MoE blocks (resident layers call their own expert modules; streamed
  layers stage the selected expert). This is the same tie rule vLLM's CUDA
  `topk_softmax` uses (ascending scan with strict `>`), i.e. the rule the
  official engine most plausibly applies; `torch.topk` values are unchanged
  (verified equal).
* **After:** prefill bit-identical across runs (49/49 hidden states, logits
  Δ=0), 48-token decode identical; S7 (hybrid, 360 s song) two in-process
  attempts → byte-identical judgement text, identical score.
* **Negative control:** the pre-fix receipts (above) remain as evidence of the
  jitter; the fix is tagged in every engine receipt
  (`routing_variant = STABLE_SORT_TOPK_LOWEST_INDEX_TIES`).
* **Consequence for comparability (disclosed):** the judge is sensitive to
  expert routing at ties (≈31 % of tokens per layer). The official CUDA/vLLM
  engine is believed to use the same lowest-index rule, but without a CUDA
  paired run this cannot be proven here ⇒ scores remain labeled
  `ROCM_PORTED_Q3O`.
