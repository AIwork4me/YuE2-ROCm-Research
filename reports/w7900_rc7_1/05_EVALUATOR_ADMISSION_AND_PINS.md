# RC7.1 M5 — Evaluator Admission & Pins (all five metrics, real smokes)

Every admission below ran on REAL audio from this session's fresh pilot
candidates (not fixtures), on the physical W7900. Receipts:
`/data/yue2/rc71/pilot_eval/B3/`.

## 1. PER — vLLM-native Qwen3-ASR on ROCm: PASS

- Environment (rebuilt this session, `/data/yue2/environments/per-asr-vllm`):
  vLLM **0.19.1 built from source for ROCm** (`vllm._rocm_C` compiled with
  hipcc against the venv torch; PyPI ships only CUDA wheels and the AMD
  wheel index `pypi.amd.com` is blocked by this host's egress proxy — RCA
  below), torch `2.10.0+rocm7.14.1`, qwen-asr 0.0.6, greedy, seed 0,
  gpu_mem 0.85, bf16.
- Platform note: vLLM's engine subprocess resolves `RocmPlatform` only when
  `amdsmi` is importable; exported
  `PYTHONPATH=.../_rocm_sdk_core/share/amd_smi` (the RC5.1 runner's
  hardcoded `/usr/local/lib/...` path was stale for this venv — fixed and
  documented in the run env).
- Smoke: full transcript of wsb_000_r0_s831001 (玫瑰与白菜), natural stop,
  285 tokens, chunking/prompt/parse identical to the official path.
- **The ROCm transformers path is NOT used** (proven PER inflator:
  repetition-loop/empty transcripts, RC5.1 RCA).

## 2. SongBench — PASS

Frozen bundle + ROCm torch override (torch-family substitution recorded in
the environment receipt via the audited patch
`patches/0006-0007-0009-wsb-evaluator-rocm.patch`, env-gated
`WSB_ROCM_TORCH_OVERRIDE=1`; release.json entry updated to the patched
file's hash so `verify_release()` keeps covering it — the RC6.1 audit
pattern, `patches/EVALUATOR_PATCH_AUDIT.md`).
Smoke: all 7 dimensions + Global Avg **6.718** (wsb_000_r0).

## 3. MuLan — PASS

Official MuQ-MuLan-large, 24 kHz mono, clips=18. Smoke similarity
**0.3909** (wsb_000_r0), style_target bound to the frozen WSB target.

## 4. AllMusicCaps — PASS

Official caption scorer, clips=17. Smoke **0.4658** (wsb_000_r0).

## 5. Q3O — PASS

RC6.1-proven ROCm judge (`rc5_q3o_judge.py`): Qwen3-Omni-30B-A3B-Instruct
thinker-only BF16, accelerate hybrid placement (34 GPU layers / 14 CPU),
stable-tie MoE routing, greedy, official prompts/parser/weights.
Smoke: **q3o = 5.0** on wsb_000_r0, 118 generated tokens (natural stop),
prefill 39.5 s + decode 23.7 s, **peak VRAM 42.83 GiB** (RC6.1 reference:
42.41 GiB). Run identity (model shard hashes + prompts + config) written.

## 6. Model/asset pins (all sha256-verified by the frozen bundle's
`verify_assets` at worker start)

Qwen3-ASR-1.7B @ 7278e1e7, Qwen3-Omni-30B-A3B-Instruct @ 26291f79,
OpenMuQ/MuQ-MuLan-large, MuQ-large-msd-iter,
mtg-upf/allmusiccaps_te_trained_sigreg, clap_omarrq_mp_small_music,
all-mpnet-base-v2, xlm-roberta-base — downloaded this session through
hf-mirror with the bundle's hash gate (77 GB total; one uv HTTP-timeout
retry and one stuck-download restart, both disclosed in the logs).

## 7. Honest boundaries

- The ROCm judge/evaluator stack is NOT claimed numerically equivalent to
  the official CUDA stack (`OFFICIAL_EVALUATOR_EQUIVALENCE_NOT_ESTABLISHED`);
  the torch-family substitution is receipt-recorded on every run.
- The vLLM ROCm build from source is a disclosed environment substitution
  (same version, same engine class as RC6.1's corrected arm; PyPI/AMD
  wheel access blocked from this network).
