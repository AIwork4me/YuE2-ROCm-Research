# CHECKPOINT R2 — MISSION YuE2 INT8 1.6-Q（Radeon 8060S WSL2 Q3O）

**状态：BLOCKED_PLATFORM（2026-12-27 ~13:00Z）。** 本文件取代同日 09:40Z 的暂停记录；过时描述已修正：
分支**已 push**，Draft **PR #59 已创建**（https://github.com/AIwork4me/YuE2-ROCm-Research/pull/59 ，
base = PR #57 head `452b5c3`，在 384/384 与干净检出远端复验完成前保持 Draft）。

分支 `validation/yue2-int8-v16q-8060s-q3o`；审阅基准 `0876004`；本次 checkpoint 起点 `823d18d`。未改动
main / PR #57 / v1.5 的 CANCELLED_BY_USER 状态。

## 1. 本轮结论（摘要，详见 `GFX1151_PLATFORM_VERDICT.md`）

* **Q3O 评分仍为 0/384。** 在本机 WSL2 + ROCm 10.1 `whl-next` + torch 2.14.0+rocm10.1.0 这套栈上，
  冻结的 Q3O 评测模型**无法正确运行**：平台对一个完整的标准 PyTorch 内核家族给出错误结果
  （int↔float 转换、大长度归约、词表长度 argmax、MIOpen bf16 卷积、子 4 字节非对齐切片写入、
  pad_sequence(bool)），且与主机侧同步无关——每个进程约 1/6 概率"正确"，其余进程失败的是同一组算子。
* 原"音频编码器停滞"已根因定位：`ceil(feature_lens/100).long()` 返回 1 123 218 688 而非 122 →
  `[100] * chunk_num.sum()` 构造 11 亿元素列表 → 仅加载 1.21 GiB 音频塔时主机内存 2.3→59.5 GiB
  （独立进程看门狗在 MemAvailable 50.7 MiB 时终止）。不是 MIOpen workspace，也不是整模内存压力。
* **已验证正确**：隔离音频塔（525 张量 / 1.207 GiB，经 safetensors index 选择性加载，不加载 30B）
  在 `q3o_gfx1151_castfix.py` 下跑真实歌曲 B_p020_c1（12 148 mel 帧 → `[1579, 2048]`），1.2 s，
  RssAnon 稳定 2.87 GiB，**GPU bf16 vs CPU bf16 rel_l2 = 1.69e-2**。
* **放置**：pinned 专家缓冲在这颗 APU 上计入 GPU 预算（Windows：shared usage 70.8 GiB，committed
  74.7 GiB，超过 ~54 GiB 悬崖）→ hybrid(pinned) 不可行；`hybrid_disk`（mmap）committed 44.5 GiB。
  reserve 4.5/8/12 → 36/12、33/15、30/18（单元测试）。
* 六次整模尝试（`analysis/audio_tower/full_model/run1…run5` + 1 次）均未得到分数：520 token 后停滞
  （GPU 空转，ROCr 在同步拷贝处忙等）、首 token 前停滞、`feature_attention_mask.sum()` 错误导致
  `split_with_sizes` 崩溃、手动终止。

## 2. 已完成并保留（有证据）

| 项 | 结果 | 证据 |
|---|---|---|
| 历史审计 / 音频身份 / 环境 / 模型 | 同上一 checkpoint：384/384 FLAC SHA256、MP3 逐字节重建、119 文件 SHA256、GPU preflight 7/7（仅自洽性） | `AUDIO_HASH_VERIFICATION.json`、`MODEL_IDENTITY.json`、`GPU_PREFLIGHT.json` |
| 四项复算 | All-384 micro PER 17.755349% / SongBench 6.709830 / MuQ-MuLan 0.501164 / AllMusicCaps 0.405755；192 winners 与 E 一致 | `analysis/baseline_recompute/` |
| 音频塔隔离实验 | 选择性加载回执（525/525 字节相等）、真实 shape、逐算子内存与时间、独立进程采样器 | `analysis/audio_tower/fixed/` |
| 平台审计 | 基线（30 次/项）、24 进程屏障抽签、aten 审计、override 尝试 | `analysis/audio_tower/platform/` |
| 验收完整性 | `validate_q3o_receipt()` 单一判定；9 个场景（前 8 类拒绝）；29+4 个 CPU 测试 | `Q3O_COVERAGE_NEGATIVE_TESTS.json`、`CPU_REGRESSION_TESTS.json` |
| supervisor / planner / 统计脚本 | `a.final`→`a.final_dir`、`--manifest` 真实参与身份检查、reserve 单一来源、hybrid_disk 接入、cross_device SyntaxError 与 schema、无 Q3O 时 null/PENDING | `scripts/`、`tests/` |
| evidence guard | 本次新增 +2（UTF-8 BOM）已修复，目录 F 贡献 0；历史 11 059 条单列并给出方案 | `EVIDENCE_GUARD_HISTORY.md` |

## 3. 下一步

1. **原生 Windows 运行时可行性**：llama.cpp / Ollama（Qwen3-Omni GGUF + 音频 projector），绕开
   WSL2 与 PyTorch。需要 BF16/F16 GGUF（量化会改变权重和协议）、冻结的特征提取与 chat template 的
   精确复现，以及与 W7900D 参考的等价性验证。见 `OLLAMA_LLAMACPP_FEASIBILITY.md`。
2. 备选：含 gfx1100 代码对象的多架构 torch wheel + `HSA_OVERRIDE_GFX_VERSION=11.0.0`（本 wheel 仅含
   gfx1151 代码对象，override 直接 `hipErrorInvalidKernelFile`）；原生 Linux；或更换设备。

## 4. 恢复方法

见 `MISSION_STATUS.json` → `resume`。WSL 根目录 `/root/yue2-q3o-16q`；激活
`source F_scripts/activate_q3o_8060s.sh`。平台基线：`wsl --shutdown` 后
`python scripts/q3o_platform_baseline.py --out PLATFORM_BASELINE_nobarrier.json`。
