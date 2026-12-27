# CHECKPOINT — MISSION YuE2 INT8 1.6-Q（Radeon 8060S WSL2 Q3O）

**状态：PAUSED_BY_USER（2026-12-27 ~09:40Z）。本文件是暂停时的完整落盘记录。**

分支 `validation/yue2-int8-v16q-8060s-q3o`，基准 = PR #57 head `452b5c3ce5d098576ff98f460c84f54272be03f5`（PR #57 仍 OPEN 未合并；未改动 main / PR #57 / v1.5 的 CANCELLED_BY_USER 状态）。**仅本地提交，未 push、未建 PR。**

## 1. 已完成（有证据）

| 阶段 | 结果 | 证据 |
|---|---|---|
| Phase 0 历史审计 | manifest `16671f96…`、wsb_q3o.py `3d3ed670…`、assets.lock.json `de1b1b9f…`、bundle tarball `bd550b36…`、冻结引擎 `91d9b5bf…`/`66f2f32b…` 全部核对一致；评测器按哈希门控重建（wsb_eval.py `efb89042…`、eval_worker.py `8482d261…` = 历史 v14 身份） | `EVALUATOR_RELEASE_PATCHED.json`、`scripts/rebuild_evaluator_rocm.sh` |
| Phase 1 音频身份 | 384/384 FLAC SHA256 匹配（16,989,125,066 B）；用冻结 ffmpeg 7.1.1/libmp3lame 192k **逐字节重建** 384 个 Q3O 输入 MP3（2,082,032,832 B，384/384 匹配）；`evaluation_inputs_B.jsonl` SHA256 与历史 `3a02eea6…` 完全一致；384 行通过冻结 `PaperQ3OScorer` 身份门控（seed/clip_id/target） | `AUDIO_HASH_VERIFICATION.json`、`Q3O_MP3_RECONSTRUCTION.json`、`analysis/inputs/` |
| Phase 2 环境 | Ubuntu 22.04.5 / WSL2 2.7.10；ROCm 10.1.0（pip rocm-sdk，gfx1151 device wheels）+ torch 2.14.0+rocm10.1.0 / HIP 7.16.26385 / transformers 4.57.6 / Python 3.12.11（metrics）+ 3.10.18（key/madmom）；flash_attn 2.8.3 为真实官方包经 AMD Triton 后端导入（无 stub）；冻结 `verify_environment('q3o')` PASS（仅 torch 家族 4 包按历史 `WSB_ROCM_TORCH_OVERRIDE` 披露替换）；GPU preflight **7/7 PASS**，执行设备 AMD Radeon 8060S / gfx1151 | `ENVIRONMENT.json`、`GPU_PREFLIGHT.json`、`requirements.lock`、`logs/env/` |
| Phase 3 模型 | 15 分片下载完成；冻结 `verify_assets(['q3o'])` 119 文件 SHA256 全部通过 | `MODEL_IDENTITY.json` |
| Phase 4 placement | 方案 A 全常驻 48/48 层**可加载**（cuda 62.37 GB，全 bf16，48/48 冻结路由），但 WSL2 下真实可用 GPU 池仅 ~54 GiB；方案 B hybrid 36 常驻 / 12 pinned-host（冻结 planner，预算 50 GiB）：cuda 47.9 GB + 13.5 GiB pinned，无磁盘 offload，加载 106 s | `analysis/placement_resident/`、`analysis/placement_hybrid/`、`analysis/bandwidth/` |
| Phase 9 四项复算 | 从 1536 条 native ASR repeat 独立重建：All-384 micro PER 17.755349% / SongBench 6.709830 / MuQ-MuLan 0.501164 / AllMusicCaps 0.405755；Selected-192 8.410751% / 6.720979 / 0.503760 / 0.409897，与历史完全一致；**192 个选优与 E/selected_192_B.csv 相同** | `analysis/baseline_recompute/` |

## 2. 关键工程发现（本机特有）

1. **GPU 内存悬崖**：HIP 报告 102.9 GiB，但实测提交 ≤54 GiB 时读取 ~215 GiB/s，56 GiB 时上下文崩溃。模型 62.4 GB 放不进快速区 → 方案 A 不可行。
2. **`expandable_segments:True` 在 WSL2/dxg 失败**（hipErrorInvalidValue）；默认分配器单次 60 GiB 分配/释放正常。已通过环境预置 `expandable_segments:False` 修正（对数值无影响）。
3. **MIOpen 默认 find 模式在 WSL2 下失败**；`MIOPEN_FIND_MODE=FAST`（历史设置）在精确 conv 形状上可用。
4. **WSL2 开销**：内核启动 ~26 µs、同步 ~180-400 µs（约原生 10×）；冻结 MoE decode 5.7 ms/层 → ~0.27 s/token；pinned H2D 45-72 GB/s，pageable 2-8 GB/s。
5. **host 内存双份**：layered `from_pretrained(device_map)` 把 streamed 层 expert 物化在 CPU（13.5 GiB）+ 冻结 pinned 缓冲 13.5 GiB → WSL guest 换页。已加 `release_redundant_host_copies`（仅释放 hybrid forward 永不读取的冗余副本）。

## 3. 未解决的阻塞（下一步）

**音频编码器（`Qwen3OmniMoeAudioEncoder`）在首次 `generate()` 中运行 >5 分钟并使 host 匿名内存增长 ~30 GB（RssAnon 32→62 GB），直到 WSL guest OOM 杀进程（RC=137）。复现 3 次（`--tokens 1`）。** 尚未定位根因（候选：MIOpen FAST 模式为分块音频卷积选了 host 侧 workspace 的算法；音频编码器的 SDPA 路径）。

下一步：
1. 用隔离的音频塔实验（1.3 GB，12148 帧）在 `MIOPEN_FIND_MODE` 各模式 / `torch.backends.cudnn.enabled=False`（原生 aten conv）下计时并观察 RssAnon。
2. 修复后跑校准 B_p020_c1 ×3（历史参考 3.888888888888889 / prompt 2078 / gen 156）+ 8 样本（含 B_p112_c1 360 s）。
3. 跑 `scripts/q3o_supervisor_v16q.py` 全量 384；`analysis/q3o_cross_device.py`、`analysis/wsb_five_metrics.py`；Blog 数据包；push + PR；干净 clone 复验。

## 4. 恢复方法

见 `MISSION_STATUS.json` → `resume`。WSL 根目录 `/root/yue2-q3o-16q`；激活 `source F_scripts/activate_q3o_8060s.sh`（已含 `expandable_segments:False`、`MIOPEN_FIND_MODE=FAST`、`Q3O_USABLE_POOL_GIB=50`、`Q3O_RESERVE_GIB=4.5`）。WSL VM 可能处于 Stopped，首次 `wsl.exe` 调用会自动启动。运行前把仓库 `F/scripts` 同步到 `/root/yue2-q3o-16q/F_scripts`。
