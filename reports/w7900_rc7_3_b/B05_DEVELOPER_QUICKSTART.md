# B05 — Fresh-Workspace Evaluator: Developer Quickstart (RC7.3-B)

Target: single Radeon PRO W7900/W7900D (gfx1100), ROCm-era evaluator stack
source-pinned exactly as the RC7.1/RC7.2 campaigns. Every step below was
executed on the original host in this session.

## 0. Prerequisites

- The WildSongBench evaluator bundle (with `.runtime` pythons, `bin/uv`,
  `.cache/uv` wheel cache, models) available locally, plus network access to
  pypi (the AMD/ROCm index packages either install from the AMD index, or —
  on egress-restricted networks — are reconstructed RECORD-verified from a
  pinned historical installation, see B05_INSTALL_AND_DOCTOR_REPORT.md §2).
- The three ROCm torch wheels (torch/torchaudio/torchvision
  2.10.0+rocm7.14.1, cp312).

## 1. Create the workspace

```bash
FW=/data/yue2/rc73/fresh_ws
mkdir -p $FW/{evaluator,venvs,locks}

# 1.1 clean source checkout at the exact SHA
git clone --branch mission/rc73-b-w7900-physical-closure \
    https://github.com/AIwork4me/YuE2-ROCm-Research.git $FW/repo
git -C $FW/repo rev-parse HEAD   # expect 2f0b0b9b2bfa92e04ac425b7afba72ae75159be8

# 1.2 evaluator bundle copy WITHOUT the old venvs
rsync -a --exclude='.venvs' <wsb_metrics_root>/ $FW/evaluator/

# 1.3 freeze exports from the pinned historical venvs (identity source)
export UV_CACHE_DIR=$FW/evaluator/.cache/uv
for v in metrics eval key; do
  <bundle>/bin/uv pip list --python <bundle>/.venvs/$v/bin/python \
      --format freeze > $FW/locks/$v.freeze.txt
done
/data/yue2/environments/per-asr-vllm/bin/pip freeze \
    | grep -v '^-e \|# Editable' > $FW/locks/per-asr.freeze.txt
```

## 2. Create the four venvs

```bash
UV=$FW/evaluator/bin/uv
$UV venv --python $FW/evaluator/.runtime/python/cpython-3.12.11-*/bin/python3.12 $FW/venvs/metrics
$UV venv --python $FW/evaluator/.runtime/python/cpython-3.12.11-*/bin/python3.12 $FW/venvs/eval
$UV venv --python $FW/evaluator/.runtime/python/cpython-3.10.18-*/bin/python3.10  $FW/venvs/key
$UV venv --python /usr/bin/python3.12 $FW/venvs/per-asr

$UV pip install --no-deps -r $FW/locks/metrics.freeze.txt \
    --python $FW/venvs/metrics/bin/python \
    --find-links /data/yue2/rc73/wheels --find-links <torch-wheel-cache>
# same for eval, key, per-asr (per-asr additionally installs the vllm wheel)
```

For the vllm engine wheel (only when no wheel is available):

```bash
cd <vllm-source-tree>   # /tmp/opencode/vllm-0.19.1 on this host
SETUPTOOLS_SCM_PRETEND_VERSION=0.191 VLLM_TARGET_DEVICE=rocm \
    pip wheel . --no-deps --no-build-isolation -w /data/yue2/rc73/wheels
# (pretend-version 0.19.1; setup.py appends +rocm724 for the rocm target)
```

## 3. Static contract checks (no GPU lease needed)

```bash
cd $FW/evaluator && $FW/venvs/metrics/bin/python -c "
import sys, json; sys.path[:0]=['src','vendor','.']
import wsb_eval as W
print(W.verify_release()['version'])          # expect 2026.09.09.2
print(W.verify_assets(['songbench']))          # expect hash dict, no raise
print(W.verify_assets(['mulan','allmusiccaps']))
print(W.verify_assets(['control']))
"
# GPU stack probe (idle GPU, seconds):
$FW/venvs/metrics/bin/python -c "
import torch; x=torch.randn(512,512,device='cuda',dtype=torch.bfloat16)
print(torch.cuda.get_device_name(0), (x@x).sum().item()!=0)"
# Fresh-checkout test battery:
cd $FW/repo && YUE2_WORKSPACE=<workspace> python3 -m pytest tests/ -q \
    --deselect tests/test_yue2_rocm_fallbacks.py   # 688 passed expected
```

## 4. Running the five metrics (EXPLICIT arm selection)

Use the profile tool — never run the historical README command when you mean
the corrected Q3O arm:

```bash
python3 $FW/repo/scripts/rc73_eval_profile.py --profile all-corrected \
    --repo $FW/repo --evaluator-root $FW/evaluator \
    --per-venv $FW/venvs/per-asr/bin/python \
    --campaign <campaign_dir> --out <eval_out> --exec
```

Single stages: `--profile inputs|per|select|metrics|q3o-corrected|q3o-legacy`.
Legacy reproducibility (RC7.1 numbers): `--profile all-legacy`.

Identity separation: legacy receipts land under `<out>/q3o` (arm identity
`e1f61650…`), corrected under `<out>/q3o_corrected` (identity `fb0dc1c4…`);
resume is identity-bound per arm and refuses foreign receipts.

## 5. What to expect (B06 proves this physically)

- PER: 4 ASR repeats per candidate, min-PER repeat, official best-of-2.
- SongBench/MuLan/AllMusicCaps: identity-cached per-candidate receipts.
- Q3O corrected: full-audio (hop-pad + truncation=False + feature mask
  override), ~110–140 s/song on the W7900D with the disclosed CPU-offload MoE
  placement; peak VRAM ≈ 44–45 GiB.
