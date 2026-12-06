# DISASTER RECOVERY RUNBOOK — YuE2-3B / gfx1100

## 0. Storage model (authoritative)

| Path | Backing | Persistence | Use |
|---|---|---|---|
| `/workspace` | NFS PVC (25 GB, 98% used) | survives container replacement | git repo, manifests, patches, small receipts |
| `/data` | overlayfs on container root | **not persistent** | venv, model weights, JIT cache, raw experiment output |

Never store the only copy of a result in `/data`. Commit hashes, manifests,
commands and conclusions; re-derive large assets from pins.

## 1. Recover model + VAE (exact content identity)

```bash
export HF_HUB_ENABLE_HF_TRANSFER=0
python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download("m-a-p/YuE2-3B", revision="1a96eca688d6ae5d7f0feb88573fec89920fcd19",
  local_dir="/data/yue2/models/YuE2-3B",
  allow_patterns=["model.safetensors","config.json","generation_config.json",
                  "yue2_generation_config.json","qwen.tiktoken","modeling_yue2.py",
                  "weights_manifest.json","LICENSE","THIRD_PARTY_NOTICES.md"])
snapshot_download("m-a-p/YuE2-Vae-legacy", revision="b54118f0fc462f08999d1ec07e88817f4ee3f770",
  local_dir="/data/yue2/models/YuE2-Vae-legacy",
  allow_patterns=["model.safetensors","config.json","modeling_vae.py",
                  "weights_manifest.json","LICENSE","THIRD_PARTY_NOTICES.md"])
PY
sha256sum /data/yue2/models/YuE2-3B/model.safetensors
# EXPECT 1d55c42c1a9875c34f5d736e15078449992b044e807ce2a138e6cf289a1e59e9
sha256sum /data/yue2/models/YuE2-Vae-legacy/model.safetensors
# EXPECT b6d283628913bb41145ba99e2314eef613905ee95f690eb70e8212d5f4965044
```

## 2. Rebuild the ROCm stack

```bash
python3.12 -m venv /data/yue2/environments/yue2-gfx1100
source /data/yue2/environments/yue2-gfx1100/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install --index-url https://repo.amd.com/rocm/whl-multi-arch/ \
  "torch[device-gfx1100]==2.12.0+rocm7.14.1" \
  "torchvision[device-gfx1100]==0.27.0+rocm7.14.1" \
  "torchaudio==2.11.0+rocm7.14.1"
# torch JIT links -lamdhip64; the SDK wheel ships only the versioned file:
ln -sf "$(python -c 'import _rocm_sdk_core,pathlib;print(pathlib.Path(_rocm_sdk_core.__file__).parent/"lib/libamdhip64.so.7")')" \
  "$VIRTUAL_ENV/lib/libamdhip64.so"
```

Expected: `torch 2.12.0+rocm7.14.1`, HIP 7.14.60850, `gfx1100`, BF16 matmul finite.

## 3. Reconstruct SGLang + patches

```bash
curl -sSL -o /data/yue2/upstream/pr5.tar.gz \
  https://codeload.github.com/yiakwy-xpu-ml-framework-team/AMD-sglang-benchmark-fork/tar.gz/3ec259fc297582d343d5791060aa64b9441e6c51
# sha256 EXPECT 6b0a829cf00cec77428c248905535922a70ac469e26c80c8ea373898c05b9683
mkdir -p /data/yue2/upstream/sglang-safe && tar -xzf /data/yue2/upstream/pr5.tar.gz \
  -C /data/yue2/upstream/sglang-safe --strip-components=1
cd /data/yue2/upstream/sglang-safe
git init -q && git add -A && git -c user.name=rec -c user.email=rec@local commit -qm base
git apply /workspace/YuE2-SGLang-ROCm/patches/rc74safe-0001-rows1-fused-projections.patch
SGLANG_BUILD_RUST_EXTS=none pip install --no-deps --no-build-isolation -e python
pip install -c /data/yue2/recovery/constraints.txt -r /data/yue2/recovery/requirements_runtime.txt
```

The patch is the complete runtime delta (aiter import guards, kvcacheio import
guards, templated rows1 GEMV, fused qkv/gate-up, **rows1 default = 0**).

## 4. Verify GPU path

```bash
cd /data/yue2 && source environments/yue2-gfx1100/bin/activate
python experiments/rc74safe_kernel_gate.py     # expect all_rows1_rows4_bitwise=true
python experiments/rc74safe_trajectory.py      # expect ALL_ARMS_BITWISE True
```

## 5. Resume after interruption

- Every run writes `receipt.json` via temp-file + atomic replace.
- `experiments/run_natural_ab.sh` skips a request whose `receipt.json` exists.
- Stale `.partial`/incomplete output is quarantined, never deleted
  (`tests/test_rc807r2_worker_lifecycle.py`).
- Re-running the same command after a crash is safe; check `receipt.json` for
  `status=complete` before counting a result.

## 6. Evidence policy

- Public git: sanitized receipts, hashes, timing tables, conclusions, commands.
- Private/authorized storage only: raw WSB lyrics, ASR transcripts, phoneme
  sequences, generated audio, model weights.
- `/workspace` free space is ~0.5 GB; do not attempt to commit audio or weights.

## 7. Known blockers

- WildSongBench evaluator + 192-prompt dataset: unavailable (404). Five-metric
  qualification cannot be run until the owner restores the bundle or provides
  authorized access.
- A second physical host/session for P3 persistence proof: NOT_RUN.
