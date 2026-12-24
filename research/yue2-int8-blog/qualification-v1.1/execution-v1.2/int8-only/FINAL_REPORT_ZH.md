# YuE2 INT8 1.2 — B-only 最终报告（执行中版本，全量未完成）

> **状态声明**：本报告严格只统计 arm **B**（INT8 H128 delta + fused HIP
> activation quantization）。全量 384 槽位生成/完整五指标评分**尚未完成**；
> 已完成并发布的数字是真实部分结果，缺失项全部为 `PENDING/BLOCKED`，不填零，
> 不代表完整验收或 Blog 批准。A/R 新作业为 **0**。

## 1. 范围与冻结清单

- 冻结 768 行清单 `protocol/wsb_slots.csv` SHA-256
  `83c9fc709e5b4b45e7db51b0427efb94f9f0b15374b1e0ec18ce8fa8220d7c37`。
- B 投影 `protocol/wsb_slots_B_384.csv`（前 384 个唯一 B 槽位，保持原相对顺序）SHA-256
  `aa3603050e596f64d2b64d7f7442da44386bee9cae2b814812689b7487567eda`。
- 192 提示（中文 94、英文 98），每提示 candidate 0/1；seed
  `831001+i` / `831019+i`。分母：384 生成、1,536 ASR 重复、1,920 候选指标值、
  192 入选、960 入选指标值。
- 旧 16-bit PCM armB 归档来自旧模型/旧协议，未用于本轮；旧公共 B 四项行
  （p059/p183 各两条）保留在历史投影中，Q3O 为 `PENDING`，未冒充五指标完整。
- 运行时模式 `campaign_mode.json` 在读取 `env.sh` 后强制 B-only；旧
  `YUE2_ARMS=A,B` / 四项默认值被覆盖或拒绝；旧 `resume.sh all` 已禁用。

## 2. 当前实得覆盖（缺失=PENDING，不补数）

| 项目 | 实得 / 计划 |
|---|---:|
| B 公开唯一生成记录 | **9 / 384** |
| 本地有效 B 候选（可解码 PCM24 FLAC，哈希核验） | **5 / 384** |
| B ASR 真实重复（全部 `transformers-rocm-fallback`） | **36 / 1536** |
| B 候选指标值（PER/SongBench/MuQ-MuLan/AllMusicCaps/Q3O） | **41 / 1920** |
| 其中：PER / SongBench / MuQ-MuLan / AllMusicCaps / Q3O | 9 / 9 / 9 / 9 / 5 |
| B 入选记录（可用最佳候选） | **4 / 192** |
| B 入选五指标齐全 | **2 / 192** |
| B 入选指标值 | **18 / 960** |
| 新增 A/R/mechanism 作业 | **0** |

公开数据独立校验（`validate_public_B.py --mode PARTIAL`）与从公开文件重算
（`analysis/recompute_public_B.py --mode PARTIAL`）均通过，错误数 0。报告
`passed=true` 仅表示“当前已存在数据自洽且无 A 混入”，不表示 384/1536/1920/192/960
分母完成。

## 3. 当前实得分数（provisional；缺项 PENDING）

| 切片 | n | PER micro % ↓ | SongBench ↑ | MuQ-MuLan ↑ | AllMusicCaps ↑ | Q3O ↑ |
|---|---:|---:|---:|---:|---:|---:|
| 入选 B（有分行的均值；n=4，Q3O n=2） | 4/192 | **12.466607**（420 edits / 3,369 ref） | **6.801641** | **0.481165** | **0.327413** | **4.741379**（n=2） |
| 全部已评分 B 候选 | 9/384 | **29.277357**（2,127 / 7,265） | **6.725454** | **0.502924** | **0.343848** | **4.800000**（n=5） |
| 中文提示候选 | 7/188 | 18.235631（955/5,237） | 6.789816 | 0.508340 | 0.351598 | 5.0（n=3） |
| 英文提示候选 | 2/196 | 57.790927（1,172/2,028） | 6.500189 | 0.483968 | 0.316722 | 4.5（n=2） |
| 中文提示入选 | 3/94 | 11.125265（262/2,355） | 6.923043 | 0.479861 | 0.342155 | 5.0（n=1） |
| 英文提示入选 | 1/98 | 15.581854（158/1,014） | 6.437434 | 0.485078 | 0.283185 | 4.482759（n=1） |

### 已完成五指标的真实 B 候选

| 候选 | PER | SongBench | MuQ-MuLan | AllMusicCaps | Q3O |
|---|---:|---:|---:|---:|---:|
| B_p187_c0 | 1.000000 (1014 edits/1014 ref; 4/4 空识别，非截断) | 6.562945 | 0.482859 | 0.350259 | 4.517241 |
| B_p187_c1（p187 入选） | 0.155819 | 6.437434 | 0.485078 | 0.283185 | 4.482759 |
| B_p175_c0（p175 入选） | 0.155251 | 6.779373 | 0.525752 | 0.361724 | 5.000000 |
| B_p175_c1 | 0.205479 | 6.662482 | 0.491360 | 0.317167 | 5.000000 |
| B_p004_c0 | 0.650854 (4/4 ASR 触及长度上限；保留) | 6.541126 | 0.680269 | 0.391445 | 5.000000 |

历史公共 B 行 p059_c0/c1、p183_c0/c1 仅有四项分数且无本地音频，Q3O 保持
`PENDING`；p059_c1、p183_c0 的入选行因此不计入“五指标齐全”（当前 2/192
为 p175_c0、p187_c1）。

## 4. 优化与数值审计结论

详细逐项证据见 [`ACCELERATION_AUDIT.md`](ACCELERATION_AUDIT.md) 与
[`runtime_manifest.json`](runtime_manifest.json)。

- **实际 INT8 指令：已验证**。当前容器（ROCm 7.2.4 / PyTorch 2.10.0+rocm7.2.4 /
  gfx1100）提取的 B 代码对象 SHA-256 `62a7b509…`，`gemv_int8_block_kernel`
  含 16 条 `v_dot4_i32_iu8`（`amd_mixed_dot(char4,char4,int32,false)` 的有符号路径，
  编译器带 `neg_lo:[1,1,0]`），0 条 WMMA；真实 rocprofv3 HTTP trace 在 96 步内观测到
  **16,335** 次 INT8 GEMV 和 **10,791** 次 `quantize_act_h128` 启动。
- **融合激活量化 / 165 模块：已验证**。live identity `mode=fused`、
  `patched_modules=165`、165 权重+scale 对；共享一次输入量化缓存与合并投影
  GEMV 分开计数：输入量化缓存存在，合并 INT8 QKV/gate-up GEMV 未实现。
- **旧 B4-Safe：未应用/未移植**。当前 fork 不读取
  `SGLANG_YUE2_JIT_GEMV_ROWS1` / `SGLANG_YUE2_FUSED_GEMV`；BF16 rows=4 固定，
  BF16 `.weight` 拼接会绕过 `_qw/_sw`，且 Q/K 为 INT8、V 保留 BF16，不能当作
  BF16 QKV 融合直接照搬。旧 96 步/8 对一致证据仅属历史 BF16 路径。
- **VAE V1：已验证**。`vae_selection.json` 选择 legacy V1（`MIOPEN_FIND_MODE=FAST`、
  benchmark 0、FP32、core/halo 1024/16）。当前容器对 B_p187_c1 的 NAR latent
  重放输出与候选 FLAC 解码 PCM24 **逐位一致**（PCM24 哈希 `415e7636…`，
  最大差 0 LSB），GPU 稳态解码中位 2.894 s（首调 3.762 s）。
- **当前回退（未修复，明确披露）**：AR attention `flash_sliced`、sampler
  `deepselect` 为 eager 循环；timing 的 `execution=cuda_graph` 字样**不是**
  图回放证据（`eager_decode=auto` 导致 `GraphAR.capture=False`）；NAR 因无
  `sgl_kernel` 使用 Triton/torch 回退。未强开不支持内核。
- **数值结论：未通过（不能声称无损）**。当前 legacy VAE/固定轨迹重算：
  6,164,480 个激活码中 736 个相差 1（一致率 0.999881），最大反量化相对 L2
  **0.0016755 > 0.0001**；同量化输入 GEMV 165/165 精确一致；当前短轨迹 R/B
  forced replay Top-1 **0.96939 < 0.99**、相对 L2 max **0.05745 > 0.01**；
  历史 1,154 步 R/B 同样失败（0.9489 / 0.0735）。阈值未上调。

## 5. 效率（仅本轮 B 实测，n=5；不推断 A/B 加速比）

- 总 client wall **2,005.723 s**；总音频 **1,328.193 s**；总体 RTF
  **1.510114**，实时倍速 **0.6622×**（倒数实时倍速 1.5101）；候选/小时
  **8.974**（仅生成 wall）。
- P50/P95：client wall **377.763 / 502.610 s**；单首 RTF **1.49314 / 1.63947**；
  音频时长 P50/P95 252.999 / 305.975 s。
- 峰值显存最大 **45,894,455,296 B（42.74 GiB）**，中位 41,550,766,080 B（38.70 GiB）。
- 分段时间为外层 wall 内的嵌套项，不重复相加；逐首/均值见
  [`EFFICIENCY_B.md`](EFFICIENCY_B.md)。
- 评分耗时独立：5 候选主四指标一次 `wsb_eval` 于本轮约 40 min 完成；Q3O 单独
  约 10 min；逐指标 receipt 时间（PER 5 候选共用 batch 1,067.25 s；SongBench
  合计 1,313.99 s；MuQ-MuLan 15.26 s；AllMusicCaps 4.83 s；Q3O 349.39 s）见
  `EFFICIENCY_B.json`。生成与评分不混入同一加速比。

## 6. GitHub 与可复算状态

- 已发布到分支 `validation/yue2-int8-blog-w7900`；本轮 B-only 数据/代码提交
  **`d64e377307bef851282a75c6447986dba6e07fae`**（PR #55 顶部已切换为
  B-only 入口并保留历史 Q 内容）。
- 部分数据收据：`PARTIAL_READBACK_RECEIPT.json`（38 个 D 文件逐项从固定
  commit 回读 SHA-256 全部匹配；在固定 commit 的干净目录中运行
  `validate_public_B.py --mode PARTIAL` 与 `recompute_public_B.py --mode
  PARTIAL` 均通过；收据 SHA-256
  `da7e4c0111e39559074ec87cdbd490c6cf9bd1a82a69e63ad22448d28a605274`）。
  **该收据 `passed_final=false`**，不是全量验收。
- `REMOTE_VERIFICATION_B.json` 仅在 384/1536/1920/192/960 全覆盖且 FINAL
  验证通过后生成，当前保持 `PENDING`。
- 本文件与所有 D 表只含可公开数值/哈希/收据，不含音频、歌词、ASR 原文、权重、
  密钥或私有路径；`scan_publish_safety.py` 与 `public_evidence_guard.py` 通过。
- 最终全量验收仍被以下阻断：生成 9/384（本地有效 5/384）、ASR 36/1536、
  候选指标 41/1920、入选 4/192（五指标齐全 2/192）、原生 PER 未恢复
  （当前 GPU ASR 为 Transformers ROCm fallback）、数值阈值失败、最终逐文件
  GitHub 干净目录回读收据未生成。
