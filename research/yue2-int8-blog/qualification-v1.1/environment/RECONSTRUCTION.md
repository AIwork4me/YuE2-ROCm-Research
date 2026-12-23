# Environment reconstruction and evaluator provenance

## Generator (verified existing stack)

- SGLang pinned fork `5a105f03787dd0e6cea184fcff3353afa9857534` plus Q patch
  [`patches/0001-sglang-gfx1100-compat-fused-int8-quant-server-identity.patch`](../patches/0001-sglang-gfx1100-compat-fused-int8-quant-server-identity.patch)
  (PR #55 critical fixes + live identity + FLOAT WAV + decode/write timing +
  optional HTTP profiling endpoint in `experimental/yue2/http_api.py`).
- Flash Float JIT `ce4bdb51fa4361591cbd7c6a3552cfe352c2d5e0` plus
  [`patches/0002-flash-float-gfx1100.patch`](../patches/0002-flash-float-gfx1100.patch).
- PyTorch `2.14.0+rocm10.1.0`, HIP `7.16.26385`, ROCm `10.1.0`, gfx1100
  AMD Radeon Pro W7900D. Model/delta/VAE weights pinned by SHA-256 in
  `protocol/PREREGISTRATION.json`.
- Q scripts are portable via env vars: `SGLANG_REPO`, `FLASH_FLOAT_REPO`,
  `MODEL_ROOT`, `INT8_LINK_ROOT`, `TORCH_EXTENSIONS_DIR`, `YUE2_QUAL_STATE`,
  `WSB_EVAL_ROOT`, `YUE2_TOKENIZER_DIR`.

## Evaluator freeze and ROCm reconstruction

Source: PR #54 commit `3e8e4d519c784c6d4fefa43d9afd99b702fa4f4b`
(`reports/rc75/RC75_EVALUATOR_FROZEN.json`, `EVALUATOR_CONTRACT.md`,
`REPRODUCTION_GUIDE.md`, `patches/0006*..0011*`, `scripts/rc74y_build_evaluator.sh`).
Only reviewed patches/protocol/scripts were referenced; the branch itself was
not merged. Copies are under `patches/evaluator/`.

Frozen official bundle: `evaluation/wsb_metrics.tar.gz` release
`2026.09.09.2`, SHA-256
`bd550b36f1fc43cad3254a9897dd3a078e50c4eb9e8d4f295ac4b5e81d1fc4fd`
(pristine extracted root has `wsb_eval.py` sha `29310259...` and
`src/mot_infer/eval_worker.py` sha `8c6ffe39...`).

Build (hash-gated at every step): run
`scripts/rebuild_evaluator_rocm.sh <pristine_extracted> <dest> patches/evaluator`.
Gates: 0006 `6a4a53ed...`, 0007 `569404c7...`, 0011 `8482d261...`,
0009 `729fd597...`, 0010 `efb89042...`; release.json updated to cover patched
files and the exact scope (scoring formulas/weights/selection unchanged).

### Python and dependency environments on this host

- Python `3.12.11` installed from pinned python-build-standalone
  `cpython-3.12.11+20250918-x86_64-unknown-linux-gnu-install_only_stripped`.
- `.venvs/metrics`: all 220 non-torch-family entries of
  `configs/metrics.installed.lock.txt` installed at exact versions; torch/
  torchaudio/torchvision/triton are the ROCm system packages
  (`2.14.0+rocm10.1.0`, `2.11.0.3+rocm10.1.0`, `0.29.0a0+rocm10.1.0`,
  `3.8.0+git669b31ac.rocm10.1.0`) and are the only divergent entries recorded
  in receipts under `WSB_ROCM_TORCH_OVERRIDE=1`. `flash-attn==2.8.3` installed
  from the bundle wheel metadata for lock completeness. `vllm==0.14.0` wheel
  metadata is installed for the official lock receipt but is not used by the
  ROCm PER substitute; native vLLM 0.19.1 is tracked separately.
- `.venvs/eval`: all 64 non-torch-family entries of
  `configs/eval.installed.lock.txt` at exact versions; same ROCm torch-family
  override.
- `verify_environment` receipts PASS for `mulan` and `songbench` with the
  disclosed 4-package override. Frozen assets are downloaded from the pinned
  revisions into `evaluation_models/` and SHA-256 verified against
  `configs/evaluation_assets.json` / `assets.lock.json`.
- PER primary protocol remains native vLLM 0.19.1 ROCm
  `scripts/rc5_asr_vllm_native.py` + official `rc5_score_transcripts.py`; if
  the engine cannot be recovered in this environment, the frozen evaluator's
  patch-0007 transformers engine is reported separately and never mixed into
  a claimed primary vLLM table.

### Known substitution disclosures

1. GPU is W7900D (reported as W7900D); no NVIDIA/CUDA cross-vendor equivalence
   is established.
2. torch-family quartet version override (recorded per metric receipt);
   scoring math/weights/selection/aggregation unchanged.
3. vLLM 0.19.1 vs official 0.14.0 for PER if native run is used.
4. Q3O requires the 30B frozen weights (~70.5 GB) and GPU/CPU hybrid
   placement; download/execute status is reported separately, no truncated
   audio or substitute judge is allowed.
