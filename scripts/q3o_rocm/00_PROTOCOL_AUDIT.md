# 00 — Q3O Protocol & Environment Audit (Mission M0)

**Rig:** AMD Radeon PRO W7900D 48 GB (gfx1100, DID 0x744c-class Navi 31 die,
`rocm-smi` reports `gfx1100`, VRAM 51,522,830,336 B = 47.98 GiB), host ROCm
7.2.1 userspace, evaluator venvs use AMD wheels `torch 2.10.0+rocm7.14.1`.
**Repo HEAD at audit:** `6f1b7f7` (branch `mission/w7900-rc4-1-fail-loud-health-evidence`,
PR #18 head). Mission branch: `mission/w7900-q3o-rocm-48g-full-scoring`.

All statements below were verified by reading/executing the frozen evaluator
bundle at `/data/yue2/benchmark/WildSongBench/wsb_metrics` (dataset
`m-a-p/WildSongBench@e361b85a`, git history `pristine → 0006+0007 → 0009 →
0010`; Q3O code files are byte-identical to the pristine release — their
`release.json` code hashes all verify; see M1 receipts).

## 1. What "Q3O" actually is in the frozen evaluator

`METRICS = ('per','songbench','mulan','allmusiccaps','q3o')`; scoring entry
`wsb_eval.py score --metrics q3o`. With `--per-results <scores/per_song.jsonl>`
the official CLI re-derives the selected-192 via `reuse_per` →
`select_candidates` (key: `per, edits, |Δphonemes|, candidate_index`) and
scores **only** those 192 rows (`mode='selected'`).

The metric worker for `q3o` is **`vendor/wsb_q3o.py::PaperQ3OScorer`**
("Paper Control"), not the older `eval_worker.Q3OScorer` (the latter is
never instantiated for the q3o metric; `eval_worker.run` imports
`PaperQ3OScorer` explicitly). PaperQ3OScorer:

1. **Frozen candidate-specific weights**: loads
   `data/wsb_q3o_candidate_weights.jsonl` (1536 rows = 8 systems × 192
   prompts × 1 candidate; sha256-verified against
   `configs/wsb_q3o_support.json:candidate_weights_sha256`, plus a
   per-row `object_hash(weight_judgement) == weight_sha256` check). For our
   arms only `(prompt_index, candidate_index∈{0,1})` rows are read. No
   weight-model inference happens at scoring time.
2. **Audio judgement**: `LocalVllmQwenJudge.judge_score` → vLLM 0.14.0 V0
   (`VLLM_USE_V1=0`), model
   `Qwen/Qwen3-Omni-30B-A3B-Instruct@26291f793822fb6be9555850f06dfe95f2d7e695`
   (BF16, 15 shards, 71.09 GB total per `assets.lock.json`), greedy
   (`temperature=0.0, top_p=1.0, top_k=-1`), `max_tokens=1024`,
   `max_model_len=32768`, `max_num_seqs=1`, `seed=1234`,
   `gpu_memory_utilization=0.86`, `tensor_parallel_size=1`,
   `limit_mm_per_prompt={"image":1,"video":3,"audio":3}`.
3. **System prompt**: `open_format_qwen35_omni_judge.txt` rendered with the
   active dimensions (`render_score_prompt`); user text = title/lang/genre/
   tags + raw `control_prompt` (full lyrics). Audio passed as a **local file**
   through `qwen_omni_utils.process_mm_info` (librosa 16 kHz mono; vLLM pads
   to a hop multiple (160) and overrides `feature_attention_mask` with
   ones(num_frame)). No chunking/truncation of full songs (songs ≈ 185–260 s
   → ≈ 2,300–3,300 audio tokens at 12.5 tok/s after the tower's 4× conv +
   2× avg-pool).
4. **Parsing**: `_parse_json_object` (fenced-block tolerant, one specific
   closing-quote repair); `score_judgement` computes
   `overall = Σ(score_d × weight_d)/Σ(weight_d)` over the 7 dimensions with
   `score = round(clamp(score,0..5))`, `weight = round(clamp(weight,0..5))`,
   counting `invalid_score` when weight>0 and score missing → status
   `failed`.
5. **Traditional-key override (the "paper" score)**: `wsb_key_worker.py` in
   `.venvs/key` (Python 3.10.18, numpy 1.23.5, scipy 1.10.1, madmom 0.16.1
   from `vendor/madmom_source`, `key_cnn.pkl` sha-pinned) runs
   madmom-cnn on the same audio (CPU, `CUDA_VISIBLE_DEVICES=''`),
   `parse_expected_key` extracts the requested key from the prompt; when a
   MIREX score exists the `key` dimension score is REPLACED by
   `key_mirex×5` (exact=1.0 / fifth=0.5 / relative=0.3 / parallel=0.2 /
   other=0); when no key was requested the dimension is dropped
   (`weight:=0`). `_recompute_row_overall` recomputes the weighted mean.
   Reported scale: **0–5** (`overall_0_5`; `overall_0_1` = /5).
6. **Per-song status**: `failed` if `invalid_score_count>0` or any captured
   judge output has `finish_reason == 'length'` (1024-token cap); else
   `complete`/`not_applicable`.
7. **Aggregation**: `extended_eval.summarize` — arithmetic mean of per-song
   `scores.q3o` (0–1) per group (`all`, `lang/…`, …); official YuE2
   reference 4.681896986601725 (0–5 scale) = mean×5.

## 2. The `flash_attn==2.8.3` gate — precisely where and what it is

* Locations: `vendor/wsb_q3o.py:24-26` (`PaperQ3OScorer.__init__`) and
  `src/mot_infer/eval_worker.py:224-226` (unused `Q3OScorer`):
  `import flash_attn; if flash_attn.__version__ != '2.8.3': raise`.
  It is an **installation-admission check at scorer construction**, not a
  per-op import; the attention kernels actually used are chosen by the vLLM
  engine.
* The bundle's pinned wheel
  `vendor/wheels/flash_attn-2.8.3-cp312-cp312-linux_x86_64.whl`
  (sha256 `eda27a8d…`) is the **ROCm/flash-attention fork build**: it ships
  the CUDA `.so` (998 MB) *and* `flash_attn/flash_attn_triton_amd/*` (AMD
  Triton kernels), selected at import via
  `FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE` (set system-wide on this rig by
  the AMD one-click ROCm runtime). **Therefore the frozen admission gate
  PASSES on this ROCm host** (`flash_attn.__version__ == '2.8.3'`, backend =
  triton_amd; `flash_attn_2_cuda` itself is unloadable, as expected).
  This corrects the repo's earlier blanket claim "flash-attn 2.8.3 is
  CUDA-only" (docs/KNOWN_LIMITATIONS.md #3/#Q3O): the frozen bundle's wheel
  is dual-implementation; what is CUDA-only is **vLLM 0.14.0**.

## 3. The real blocker: the judge engine (Path A record)

With the gate passing, the unmodified `PaperQ3OScorer` construction fails in
vLLM 0.14.0 (PyPI CUDA wheel, `cp38-abi3`, `_C.abi3.so` links
`libcudart.so.12/libcuda.so.1/libtorch_cuda.so`):

```
from vllm import LLM                       # import OK (lazy _C)
vllm.platforms.current_platform            # UnspecifiedPlatform (not CUDA, not ROCm)
EngineArgs(model=...).create_engine_config()
RuntimeError: Device string must not be empty
```

Platform resolution never reaches the ROCm plugin (the wheel's CUDA-specific
detection fails on a ROCm-only torch), and no ROCm build of vLLM 0.14.0
exists for this stack; even if it did, the official engine path has no CPU
offload and the thinker alone (~62.4 GB bf16: 48×128 experts = ~57.9 GB +
~4.5 GB dense/audio-tower/embeddings) exceeds 47.98 GiB VRAM. Full evidence:
`01_COMPATIBILITY_RCA.md`, `q3o_preflight` receipt
(`/data/yue2-runs/q3o_48g/preflight/q3o_preflight.json`).

## 4. Environment identity (summary; machine receipt in preflight JSON)

| Item | Value |
|---|---|
| GPU | AMD Radeon Pro W7900D, gfx1100, 96 CU, 47.98 GiB VRAM (51,522,830,336 B) |
| CPU/host | 2× AMD EPYC 9334 (64C/128T), 503 GiB RAM (no swap), Ubuntu 24.04.4, kernel 6.8.0-79 |
| Host ROCm | 7.2.1 (`/opt/rocm`), driver amdgpu |
| metrics venv | Python 3.12.11, torch 2.10.0+rocm7.14.1 (hip 7.14.60850), transformers 4.57.6, vllm 0.14.0 (CUDA wheel), flash-attn 2.8.3 (ROCm fork, triton_amd backend), accelerate 1.12.0, qwen-omni-utils 0.0.9 — matches `configs/metrics.installed.lock.txt` except the disclosed torch-family quartet (`WSB_ROCM_TORCH_OVERRIDE=1`, patches 0006–0010 audit unchanged) |
| key venv | Python 3.10.18, numpy 1.23.5, scipy 1.10.1, Cython 0.29.37, madmom 0.16.1 (built from `vendor/madmom_source`); all lock pins verified `KEY_ENV_VERIFIED`; madmom-cnn smoke on a real full song PASS (6.7 s) |
| Dataset / evaluator | `m-a-p/WildSongBench@e361b85a`; bundle release `2026.09.09.2`; Q3O model `Qwen/Qwen3-Omni-30B-A3B-Instruct@26291f79…` (all 24 q3o asset files sha256-verified; ffmpeg assets verified) |
| Arms | A: `armA_full_20261115f` (torch-eager), B: `armB_full_20261119T015756Z` (SGLang ced0ef7d); selected-192 verified 192/192 each (M1) |

## 5. Answers to the M0 question list

1. **Model/checkpoint** — Qwen3-Omni-30B-A3B-Instruct @ `26291f79…` (judge);
   madmom key_cnn 2018 (traditional key, CPU). Frozen weights for dimension
   weights; no weight-model inference.
2. **flash_attn check** — construction-time admission gate (see §2); passes
   on ROCm via the fork's Triton-AMD fallback; the CUDA kernels are never
   required by our port.
3. **Audio protocol** — full song, single audio input, 16 kHz mono via
   librosa, hop-pad to 160, Whisper mel (n_fft 400), no truncation;
   `max_model_len=32768` gives ample headroom (longest WSB prompt ≈ 3.3k
   audio tokens + ≈1.5k text tokens).
4. **Generation params** — greedy, max 1024 new tokens, eos
   `<|im_end|>`(151645); traditional key via MIREX mapping (§1.5).
5. **Parsing/aggregation** — §1.4–§1.7; 0–5 scale, mean over songs.
6. **`--per-results`** — reuses the frozen `per_song.jsonl` receipts
   (protocol/env/code hash-bound) and recomputes selection with the official
   key incl. the prompt-19 tie-break; our M1 gate additionally pinned the
   selection to the frozen `summary.json` values (identical).
7. **CUDA reference** — none available on this rig (no NVIDIA GPU); any
   score produced here is `ROCM_PORTED_Q3O` and labeled as such. Same-audio
   paired calibration against a CUDA vLLM run remains an author-side item.

## 6. Conclusion

The frozen Q3O protocol is fully deterministic about everything except the
judge engine's inference backend. The engine must be ported (Transformers +
SDPA + accelerate offload; vLLM is unavailable on gfx1100); every other
frozen component — weights file, audio preprocessing spec, prompts, sampling
params, parsing, key worker, aggregation — runs unmodified. This defines the
comparability boundary recorded as `ROCM_PORTED_Q3O`.
