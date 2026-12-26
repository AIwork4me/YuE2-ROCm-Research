# QUICKSTART_WSL2 — 从 Windows PowerShell 复现 YuE2 INT8 1.4（RX 7900 XTX 24 GB）

**状态：** 以下路径/命令就是本机 v1.4 实际使用的入口；环境与首次正式 pair 已按此路线跑通。干净 worktree 的全套复跑仍在收尾（见 `EVIDENCE_INDEX.md` 的复验状态）。  
**禁止：** 使用 `/opt/rocm` 7.2.4、`/opt/venv`、H 的 W7900D state、历史生成/ASR/分数；运行中不要同时启动两个 GPU 任务。

## 0. 先决条件（本机实测）

- Windows 11 Pro 26300，WSL2 Ubuntu-24.04，WSL 3.0.5.0，内核 `6.18.58.1-microsoft-standard-WSL2`；24 逻辑 CPU。
- **AMD Radeon RX 7900 XTX 24 GB（gfx1100，25,728,102,400 B；48 CU）**，Windows 驱动 32.0.32029.2010。必须通过 `/dev/dxg` + DXCore（WSL 没有 `/dev/kfd`）。
- 宿主 RAM 32 GiB；WSL 配 23.47 GiB RAM + 16 GiB swap；锁页 hard 64 MiB。完整长曲 + Q3O 容量非常紧，先读 `VRAM_24GB.md`。
- WSL ext4 至少留约 250 GiB（模型/评测资产/Q3O 原始下载）；本机 VHDX 在 C: 上，剩余空间见 `design/` 快照。

从 **Windows PowerShell**：

```powershell
wsl.exe -l -v
wsl.exe -d Ubuntu-24.04 -- bash -lc 'uname -a; ls -l /dev/dxg; test ! -e /dev/kfd && echo kfd-absent'
# 之后全部命令都在 Ubuntu-24.04 内执行（或 wsl.exe -d Ubuntu-24.04 -- bash -lc "..."）。
```

## 1. 目录约定

```bash
export YUE2_ROOT=/home/rocm/yue2-int8-blog-1.4
export D=$YUE2_ROOT/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.4/rx7900xtx-wsl2-int8-only
```

- 代码：`$YUE2_ROOT/src/sglang`（5a105f03 + 0001 + 0003）、`$YUE2_ROOT/src/flash-float`（ce4bdb51 + 0002）。
- 运行时：`$YUE2_ROOT/runtime-rocm101`（隔离 venv + 新 caches）。
- 模型：`$YUE2_ROOT/models/{YuE2-3B,YuE2-3B-int8-h128,YuE2-Vae-legacy}`；delta 软链 `models_int8/yue2-3b`。
- 数据/评测：`$YUE2_ROOT/assets/{WildSongBench,wsb_eval_rocm,...}`；状态：`$YUE2_ROOT/state-v14`。
- 公开可审计交付：`$D`。

## 2. 隔离 ROCm 10.1.0 环境（环境重建配方）

本机以 `Q/execution-v1.3/.../install_rocm101.sh` 为参考，在 `$YUE2_ROOT/runtime-rocm101` 新建 Python 3.12 venv，并仅从 AMD 的 `https://stable.repo.amd.com/rocm/whl-next/` 安装以下精确版本（不继承 `--system-site-packages`）：

```text
rocm[libraries,device-gfx1100]==10.1.0
rocm-sdk-core==10.1.0  rocm-sdk-devel==10.1.0  rocm-sdk-libraries==10.1.0
rocm-sdk-device-gfx1100==10.1.0  rocm-bootstrap==0.3.0
torch[device-gfx1100]==2.14.0+rocm10.1.0
torchvision[device-gfx1100]==0.29.0a0+rocm10.1.0
torchaudio==2.11.0.3+rocm10.1.0  triton==3.8.0+git669b31ac.rocm10.1.0
amd-torch-device-gfx1100==2.14.0+rocm10.1.0
amd-torch-device-gfx110x==2.14.0+rocm10.1.0   # gfx11xx AOTriton flash images
amd-torchvision-device-gfx1100==0.29.0a0+rocm10.1.0
```

然后 `rocm-sdk init`，并按 `requirements-generator.lock` 安装剩余 pin（`yue2-infer==0.1.5` 不在 PyPI，需本地 `models/YuE2-3B/yue2_infer-0.1.5-py3-none-any.whl`；`apache-tvm-ffi==0.1.16` 单独装入）。

**WSL 必需修复：** SDK 没有 unversioned `librocdxg.so`，ldconfig 会回退到旧 `/opt/rocm/lib/librocdxg.so` 并崩溃。`activate_rocm101.sh` 在 `runtime-rocm101/sdk_links` 建
`librocdxg.so -> _rocm_sdk_core/lib/librocdxg.so.1`（并给 `libamdhip64` 等同类链接），然后把
`sdk_links:_rocm_sdk_core/lib:_rocm_sdk_libraries/lib` 放进 `LD_LIBRARY_PATH`；不要用 `HSA_OVERRIDE_GFX_VERSION`。

验证（已实测 PASS，8/8）：

```bash
source "$YUE2_ROOT/runtime-rocm101/activate_rocm101.sh"
python3 "$D/scripts/verify_rocm101_runtime_v14.py" --out "$D/evidence/ENVIRONMENT_VERIFICATION.json"
```

期望：GPU name `AMD Radeon RX 7900 XTX`、gfx1100、25728102400 B；Flash seqused_k max diff 0.004307 / tail poison 0.0；HIP graph 3 replays；Triton；MIOpen；fresh hipcc 编译。

## 3. 固定源码

从 pinned 干净源应用补丁（`git apply --check` 后再应用；不要重复应用）：

```bash
cd "$YUE2_ROOT/src/sglang"
git log --oneline -3   # clean d0acbf10 -> 0001 2bd12569 -> 0003 169e03cc
git apply --reverse --check "$D/patches/0001-sglang-gfx1100-compat-fused-int8-quant-server-identity.patch"
git apply --reverse --check "$D/patches/0003-v14-24gb-memory-controls.patch"
cd "$YUE2_ROOT/src/flash-float"
git apply --reverse --check "$D/patches/0002-flash-float-gfx1100.patch"
```

补丁 SHA-256：0001 `7c7de790…`、0002 `c22aa711…`、0003 `479a184f…`。当前 HEAD/树哈希：
SGLang patched commit `169e03cc…`，flash-float patched commit `70a28e24…`；`evidence/source_verification.json` 记录 clean→patched 树与 reverse-check。运行时 source digest 由 server identity 计算。

## 4. 模型/数据下载与核验（hf-mirror；直接 huggingface.co 在本机不可用）

```bash
export HF_ENDPOINT=https://hf-mirror.com
# 固定 revision 下载（已实际完成并 SHA-256 核验）：
#   m-a-p/YuE2-3B@8f24312f...                  -> models/YuE2-3B         (model sha 1d55c42c...)
#   yiakwy-xpu-team/YuE2-3B-INT8-H128@039ec60a -> models/YuE2-3B-int8-h128 (ar_int8 20a95c25...)
#   m-a-p/YuE2-Vae-legacy@b54118f0...           -> models/YuE2-Vae-legacy  (sha b6d28362...)
#   m-a-p/WildSongBench@e361b85a...             -> assets/WildSongBench
#   Qwen/Qwen3-ASR-1.7B@7278e1e7...             -> assets/Qwen3-ASR-1.7B
#   Qwen/Qwen3-Omni-30B-A3B-Instruct@26291f79...-> models/Qwen3-Omni-30B-A3B-Instruct (70.53GB)
# 本次实际使用的可续传下载器: $YUE2_ROOT/ops/assets/fetch_hf_assets.py + download_state.json
# 上游 song.json: GitHub raw @1116bea... -> state-v14/inputs/upstream_song.json (sha 6b590fc4...)
# WSB manifest sha 859e5225...; prompts sha 1b554a82...
ln -sfn "$YUE2_ROOT/models/YuE2-3B-int8-h128" "$YUE2_ROOT/models_int8/yue2-3b"
cp "$YUE2_ROOT/assets/WildSongBench/benchmark/reproduction_manifest.jsonl" "$YUE2_ROOT/state-v14/inputs/"
```

注意：Q3O 70.5GB 下载尚未完成的期间，不影响四项指标/生成；不要把不完整文件写入正式 ledger。

## 5. 预检与首次小样例（P0，非正式）

```bash
source "$YUE2_ROOT/runtime-rocm101/activate_rocm101.sh"
source "$D/env_v14.sh"
python3 "$D/scripts/preflight_rocm101.py" --require-idle --out "$D/evidence/preflight_full.json"
python3 "$D/scripts/probe_p0.py" --tag p0_local --requests 4 --port 30085
# 输出 audio: $YUE2_ROOT/state-v14/probes/p0_local/requests/r0/audio.wav
```

P0 authority shape: cot=full, seed=831001, ABC≤128, semantic≤1024, frames from codec, halo=16, ODE32；truncated 是预期（是探针不是 WSB）。此后可跑 shape-switch（`--sem-cycle 1024,768,1024,512`）验证 24 GB 淘汰路径。正式数据见 `README.md` 的 supervisor 与 `run_formal_batch_v14.sh`。

## 6. 评分（四项指标）

评测器重建（已在 `assets/wsb_eval_rocm` 完成，7 gates PASS；不要用未 patch 的 pristine 环境直接评分）：

```bash
# 独立 3.12.11/3.10.18 + uv 位于 $YUE2_ROOT/assets/eval_python 与 $WSB_EVAL_ROOT/bin/uv
# metrics/eval 两个 venv 由 D/scripts/setup_evaluator_env_rocm.sh 建立（_system_site.pth -> runtime-rocm101 site-packages）
# 关键：WSB_ROCM_TORCH_OVERRIDE=1；WSB_ROCM_ASR_BATCH 默认 1；PATH 加 $WSB_EVAL_ROOT/bin。
source "$YUE2_ROOT/runtime-rocm101/activate_rocm101.sh"; source "$D/env_v14.sh"
export WSB_ROCM_TORCH_OVERRIDE=1 YUE2_ASR_BACKEND=transformers-rocm-fallback
export PATH="$WSB_EVAL_ROOT/bin:$PATH"
# score_and_collect 会 build_eval_inputs（int8 schema adapter）→ 冻结 wsb_eval → collect_scores
python3 "$D/scripts/score_and_collect.py" --state-root "$YUE2_QUAL_STATE/wsb" \
  --scores-root "$YUE2_QUAL_STATE/wsb/scores" --eval-root "$WSB_EVAL_ROOT" \
  --mode-file "$YUE2_QUAL_STATE/campaign_mode.json" --arms B --mode shard \
  --metrics per,songbench,mulan,allmusiccaps
```

- 当前唯一 ASR 后端冻结为 `transformers-rocm-fallback`（非 native vLLM；`NATIVE_PER` 未通过/未验证）。同一后端全 384×4 重跑，不混用。
- Q3O 尚未就绪：Q3O 需 70GB 模型 + 24GB 容量方案，状态为 PENDING；不允许截短/换模型/补 0。详见 `design/EVALUATOR_PLAN.md`。
- 评测输出受 `report/.lock` 保护；缓存命中会重写 per_song；不要并行跑同一 outdir。

## 7. 状态、暂停、恢复、独立复算

```bash
# 状态（无 GPU）
cat "$D/LIVE_PROGRESS.md"; python3 -m json.tool "$D/STATUS.json" | head -60
# 启动/幂等恢复 supervisor
bash "$YUE2_ROOT/ops/start_supervisor_v14.sh"
# 优雅暂停：当前 batch 跑完后暂停；删除文件继续
touch "$YUE2_ROOT/state-v14/SUPERVISOR_PAUSE"
rm -f   "$YUE2_ROOT/state-v14/SUPERVISOR_PAUSE"
# 只做 CPU 复算（不占用 GPU）
python3 "$D/analysis/recompute_public_B.py" --root "$D"   # v1.4 适配版，见 EVIDENCE_INDEX
```

**恢复边界：** WSL supervisor 是 `setsid nohup` 的持久进程，更新 `STATUS.json`/heartbeat。Windows 睡眠/重启会停掉 WSL → 醒来后执行上面“启动/幂等恢复”即可（会重新扫描缺槽，不重复已完成）。不要用原来的 PID 文件当锁；以 `state-v14/supervisor.lock` flock 为准。

## 8. 禁止事项

- 不新建 BF16 A、非融合 R 或旧 93-slot mechanism 作业。
- 不把 H 的 76 条生成/304 ASR/380 指标或旧 RTF 拿来填空；不跨平台/跨后端拼表。
- 不降低质量预算、不改 seed、不截词、不缩 context、不减 ODE、不改阈值。
- 不将 shared memory 写成专用显存；不将本机 24 GB 结果称为 BF16→INT8 加速比。
- 不发布原始歌词、ASR transcript、原始音频、权重；公开包只用脱敏聚合与哈希。

*若某个命令失败：先读 `RECOVERY_LOG.md` /`FAILURE_LEDGER` 和对应 `evidence` 回执；本文件不是“保证所有未完成步骤已成功”的声明。*
