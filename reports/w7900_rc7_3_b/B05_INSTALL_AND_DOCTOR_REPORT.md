# B05 — Fresh-Workspace Evaluator Installation & Doctor Report (RC7.3-B)

**Date:** 2026-12-03, original W7900 host. No GPU lease held during installation
(one 1-second matmul probe on the idle GPU to validate the ROCm stack; no model
inference on frozen audio).

## 1. What was built

A genuinely new isolated evaluator workspace at `/data/yue2/rc73/fresh_ws/`:

| Component | Method | Identity |
|---|---|---|
| Source checkout | `git clone --branch mission/rc73-b-w7900-physical-closure` from the canonical remote | `2f0b0b9b2bfa92e04ac425b7afba72ae75159be8`, clean tree |
| Evaluator bundle | rsync copy of the official WSB `wsb_metrics` (code/configs/data/models/runtime), **`.venvs` excluded** | release 2026.09.09.2; `verify_release` PASS; `verify_assets` PASS (songbench/mulan/amc/control) |
| venv `metrics` | new uv venv (cpython 3.12.11 from the bundle runtime) + freeze install | 233 packages; **0-line diff** vs historical |
| venv `eval` | same method (3.12.11) | 77 packages; 0-line diff |
| venv `key` | same method (3.10.18) | 9 packages; 0-line diff |
| venv `per-asr` | new uv venv on `/usr/bin/python3.12` (same 3.12.3 base as historical) + freeze + fresh vllm wheel | 208 packages; version-identical (pip/uv name normalization only) |

Models (all copied + hash-verified, disclosed reuse, no re-download claim):
Qwen3-Omni-30B snapshot `26291f79…` — 22/22 files match the RC7.2 corrected-arm
identity; Qwen3-ASR-1.7B snapshot `7278e1e7…` — 10/10 files match the PER engine
identity; MuQ / songbench / AMC models verified through the bundle's own
`verify_assets`.

## 2. The non-pypi wheel problem and its honest resolution

The frozen evaluator depends on **11 packages that do not exist on pypi** (only
placeholder versions) and whose original index (`download.pytorch.org`) is
blocked by this network's egress policy: the `rocm`/`rocm-sdk-*` family,
`amd-torch-device-*`, `amd-torchvision-device-*`, `triton 3.6.0+rocm7.14.1`,
`flash-attn 2.8.3` (ROCm build), `madmom 0.16.1` (cp310).

Resolution: each of these wheels was **reconstructed file-by-file from the
pinned historical installation**, with every file verified against its
dist-info `RECORD` (sha256+size) before packaging — full wheel inventory with
payload hashes in `B05_FRESH_EVALUATOR_INSTALL_LOCK.json`. This is disclosed,
hash-verified reuse of pinned artifacts; it is NOT a copy of the historical
venv (all other ~530 packages across the four venvs installed fresh from
pypi/uv-cache/wheel-cache). Additionally, `vllm 0.19.1+rocm724` was **built
into a real wheel** from the pinned local source tree
(`SETUPTOOLS_SCM_PRETEND_VERSION=0.19.1`, `VLLM_TARGET_DEVICE=rocm`), removing
the historical environment's fragile editable-install dependency on
`/tmp/opencode/vllm-0.19.1`.

## 3. Doctor results (static contract checks, before any GPU acquisition)

- `wsb_eval.verify_release()` — PASS in the fresh metrics venv (all code hashes).
- `wsb_eval.verify_assets()` — PASS for songbench, mulan+allmusiccaps, control.
- GPU stack probe (metrics venv): torch 2.10.0+rocm7.14.1, device
  `AMD Radeon Pro W7900D` (gfx1100), bf16 matmul — PASS.
- per-asr venv: vllm 0.19.1+rocm724 imports, torch CUDA(ROCm) available — PASS.
- key venv: madmom 0.16.1 imports (pkg_resources deprecation warning only) — PASS.
- Fresh-checkout CPU test battery: **688 passed / 37 skipped / 0 failed**
  (the deselected `test_yue2_rocm_fallbacks.py` is the sglang generation-stack
  file requiring the generation venv — out of evaluator scope; its failures
  under system python are sglang-import errors only).
- RC7.3 integrity tests: **47/47 passed** (frozen verifier v1/v2, real-execution
  mutation-harness semantics, rc72 audit/parity).

## 4. ROCm-specific substitutions (all preserved exactly, none silently upgraded)

1. metrics venv: official lock `torch 2.9.1` → **2.10.0+rocm7.14.1** (lock-era
   substitution, wheel-cached).
2. eval venv: official lock `torch 7.0`-era pin → **2.10.0+rocm7.14.1**.
3. Q3O judge: the official vLLM `PaperQ3OScorer` (CUDA vllm 0.14.0 +
   flash-attn) is substituted by the RC7.x **HF transformers judge adapter**
   (identical protocol, weights, prompts, decoding; disclosed identity
   `fb0dc1c4…` corrected / `e1f61650…` legacy). `import flash_attn_2_cuda`
   fails with `libcudart.so.12` **in the fresh venv exactly as in the
   historical one** — the CUDA-only judge path never ran on this host.
4. PER ASR: vLLM-native Qwen3-ASR on ROCm (per-asr venv, vllm 0.19.1+rocm724).

No ROCm, PyTorch, SGLang, vLLM, Transformers, MIOpen or model-weight version
was changed relative to the historical evaluator identities.

## 5. Corrected vs legacy Q3O selection (fail-closed, no silent legacy)

`scripts/rc73_eval_profile.py` makes the arm explicit:
`--profile q3o-corrected` (RC7.2 full-audio arm, identity `fb0dc1c4…`, receipts
under `<out>/q3o_corrected`) vs `--profile q3o-legacy` (RC7.1 30 s-truncated
arm, identity `e1f61650…`, receipts under `<out>/q3o`). Composite profiles
`all-corrected` / `all-legacy` run the full five-metric workflow with the
chosen arm. Receipts cannot mix arms: distinct identities + distinct output
roots (the rescore adapter's resume logic also refuses foreign receipts).
The historical README command remains available for legacy reproducibility and
is now labeled as such (README update in B11).

## 6. Friction log (developer experience)

- pip's default index mirror lacks the AMD index packages; pypi.org carries
  placeholders → the reconstruction path (§2) is required on this network.
  On an unrestricted network the same packages install directly from the AMD
  index and the reconstruction step disappears.
- `uv` is needed to drive the bundle pythons (they have no pip); the bundle
  ships `bin/uv` and the wheel cache, so this is self-contained.
- The vllm wheel build from the pinned source tree takes ~4 minutes with the
  in-place build artifacts (128-core host) and reuses the same compiled
  kernels as the historical engine.

## 7. Verdict

**FRESH_EVALUATOR_INSTALL_PASS** — all five metric dependencies validated
(SongBench, Qwen3-ASR/PER, MuLan, AllMusicCaps, Qwen3-Omni/Q3O corrected and
legacy), static contract checks green, GPU-ready. Physical inference is
deferred to B06 under the repository GPU-lease protocol.
