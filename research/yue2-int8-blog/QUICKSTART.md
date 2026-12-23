# Quickstart — clean W7900 (gfx1100) reproduction

All paths below are examples; override with environment variables. The delivered
research package is `research/yue2-int8-blog/` in this repository.

## 1. Host and Python stack

Tested on:

- Ubuntu 24.04.5, kernel 6.8.0-79-generic, AMD Radeon PRO W7900D (`gfx1100`, 48 GB)
- ROCm 10.1.0 userspace / HIP 7.16.26385, PyTorch `2.14.0+rocm10.1.0`
- Python 3.12, ninja, `rocminfo`, `hipcc` on `PATH` (or under `$ROCM_HOME`)

The host does **not** need `/opt/rocm`; the patches resolve `ROCM_HOME` and the
ROCm tools from the actual environment. Do not install a CUDA torch wheel.
The exact tested Python packages are listed in `environment/pip_freeze.txt`.
A minimal install on top of the ROCm torch image is:

```bash
python3 -m pip install -r <(grep -vE '^(amd-torch|torch|triton|torchvision|torchaudio)' \
  research/yue2-int8-blog/environment/pip_freeze.txt | sed 's/==.*//')
```

(Use `environment/pip_freeze.txt` as the authoritative lock; packages with
`+local` versions and GPU packages may need the base image's wheels.)

## 2. Pinned sources and patches

```bash
git clone -b add_yue2 https://github.com/yiakwy-xpu-ml-framework-team/AMD-sglang-benchmark-fork.git sglang-yue2
git -C sglang-yue2 checkout 5a105f03787dd0e6cea184fcff3353afa9857534
git -C sglang-yue2 apply "$PWD/research/yue2-int8-blog/patches/0001-sglang-gfx1100-compat-and-fused-int8-quant.patch"

git clone https://github.com/yiakwy-xpu-ml-framework-team/flash-float-jit-kernels.git flash-float-jit-kernels
git -C flash-float-jit-kernels checkout ce4bdb51fa4361591cbd7c6a3552cfe352c2d5e0
git -C flash-float-jit-kernels apply "$PWD/research/yue2-int8-blog/patches/0002-flash-float-gfx1100.patch"
```

The patches are intentionally minimal:

1. guard optional `aiter` imports in three SGLang quantization modules;
2. fix Flash Float ROCm tool discovery and C++20 compile flags;
3. wire the YuE2 VAE platform hook;
4. add the fused H128 activation-quantization kernel (`quantize_act_h128_kernel`)
   with `SGLANG_YUE2_INT8_FUSED_QUANT=0` fallback to the original Python path.

## 3. Models (hash-verified)

Weights stay outside Git (base and INT8 delta are CC-BY-NC-4.0).

```bash
export MODEL_ROOT=$HOME/models
mkdir -p "$MODEL_ROOT"
hf download m-a-p/YuE2-3B --revision 8f24312f187763b9854adeec87e437e2b03bbff1 \
  --local-dir "$MODEL_ROOT/YuE2-3B"
hf download m-a-p/YuE2-Vae --revision 9a63959a7e34304bd31ef7bf9940ba03ee978c51 \
  --local-dir "$MODEL_ROOT/YuE2-Vae"
hf download yiakwy-xpu-team/YuE2-3B-INT8-H128 \
  --revision 039ec60a5fafdef914b47962234648cc12e81611 \
  --local-dir "$MODEL_ROOT/YuE2-3B-int8-h128"
sha256sum -c <(echo "20a95c25c4d0ebdeea164661adcfb8a6677b2a0a208e58634aabedd40fd5086d  $MODEL_ROOT/YuE2-3B-int8-h128/ar_int8.safetensors")
```

Expected SHA-256 values are in `protocol/model_manifest.json`.

## 4. Verify load, kernels and environment

```bash
export PKG=$PWD/research/yue2-int8-blog
export SGLANG_REPO=$PWD/sglang-yue2
export FLASH_FLOAT_REPO=$PWD/flash-float-jit-kernels
export PYTHONPATH="$SGLANG_REPO/python:$FLASH_FLOAT_REPO"
export FLASH_FLOAT_JIT_ROOT="$FLASH_FLOAT_REPO"
export TORCH_EXTENSIONS_DIR=$HOME/torch_extensions

python "$PKG/scripts/verify_int8_model.py" \
  --int8-dir "$MODEL_ROOT/YuE2-3B-int8-h128" --base-dir "$MODEL_ROOT/YuE2-3B" \
  --vae-dir "$MODEL_ROOT/YuE2-Vae" --output /tmp/int8_load_verification.json

python "$SGLANG_REPO/python/sglang/srt/models/yue2/csrc/test_gemv.py" --iters 20
python "$PKG/scripts/benchmark_kernels.py" --iters 50 \
  --out-json /tmp/kernel_microbench.json --out-csv /tmp/kernel_microbench.csv
```

## 5. Serve and generate (HTTP)

```bash
LOG=logs/yue2_bf16.log bash "$PKG/scripts/serve_yue2_w7900.sh" bf16
# wait for /health, then POST /v1/audio/generations
curl -s http://127.0.0.1:30065/health
```

For INT8 stop the BF16 server first, then:

```bash
LOG=logs/yue2_int8.log bash "$PKG/scripts/serve_yue2_w7900.sh" int8
```

The serve script sets the tested W7900 configuration: `MIOPEN_FIND_MODE=FAST`,
`SGLANG_YUE2_JIT_GEMV=1`, `SGLANG_YUE2_FAST_SAMPLER=1`,
`SGLANG_YUE2_EAGER_DECODE=auto`, `SGLANG_YUE2_NAR_QUERY_CHUNK=auto`.
For INT8 it sets `SGLANG_YUE2_INT8=1`, `SGLANG_YUE2_INT8_LM_HEAD=0`,
`SGLANG_YUE2_INT8_KEEP_BF16='*.v,17.down,9.down,16.down'`,
`SGLANG_YUE2_INT8_FUSED_QUANT=1`, and creates the required `yue2-3b` symlink
for the model registry. `SGLANG_YUE2_INT8_FUSED_QUANT=0` reproduces the author's
original Python activation-quantization path.

## 6. Formal protocol, analysis and figures

```bash
export RAW=volume_archive:yue2-int8-blog-w7900-20261223/raw
python "$PKG/scripts/run_formal_experiments.py" \
  --protocol "$PKG/protocol/PREREGISTRATION.json" --variant bf16 \
  --raw-dir "$RAW" --server-log logs/yue2_bf16.log --mode warmup
python "$PKG/scripts/run_formal_experiments.py" \
  --protocol "$PKG/protocol/PREREGISTRATION.json" --variant bf16 \
  --raw-dir "$RAW" --server-log logs/yue2_bf16.log --mode formal
# repeat with --variant int8 after restarting the INT8 server

python "$PKG/scripts/analyze_formal_results.py" --raw-dir "$RAW" \
  --protocol "$PKG/protocol/PREREGISTRATION.json" --out-dir "$PKG/evidence/formal"
python "$PKG/scripts/audio_diagnostics.py" --raw-dir "$RAW" \
  --output "$PKG/evidence/quality/audio_diagnostics.jsonl"
python "$PKG/scripts/make_figures.py" --package "$PKG"
python "$PKG/scripts/verify_public_package.py" --package "$PKG"
```

Warmups and diagnostics are logged separately and never count toward the 62
pre-registered formal requests. Raw WAVs, artifacts, logs, traces and raw ASR
transcripts remain on the persistent NFS directory; GitHub contains the
desensitised numeric evidence, hashes and verification code.
