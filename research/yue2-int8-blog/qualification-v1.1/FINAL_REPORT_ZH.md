# YuE2 INT8 1.1 — W7900D 科学资格认证报告

数据提交 `2cf3ec818e7e65577d4935260cf17ab9fc7b5192`，结论提交 `self (commit C containing these reports; data parent D=2cf3ec818e7e65577d4935260cf17ab9fc7b5192)`。
硬件：AMD Radeon PRO W7900D (gfx1100, 48 GB)，ROCm 10.1.0 / PyTorch 2.14.0+rocm10.1.0。
仅 ROCm 内部对照，不建立 NVIDIA/CUDA 跨厂商等效声明；人工听评/MOS 仍为 pending。

## R2 三个核心问题（实测摘要）

1. **INT8 硬件指令：** 实际派发的 YuE2 INT8 GEMV 为 **DOT4** (`v_dot4_i32_i8`, signed int8×int8→int32)；真实代码对象静态计数 16 条 DOT4、0 条 WMMA；真实 HTTP graph-replay 窗口 R/B 各 16,500 次 INT8 GEMV 分派（不是指令执行次数），融合量化 B 10,900 次、R 0 次。正式主路径**未使用 WMMA**；独立 WMMA 硬件能力测试 `all_exact=True`，但 M=1 补齐 WMMA 比 DOT4 慢 77%–596%，计算浪费 93.75%。无 PC 级动态指令计数，执行操作码为可达反汇编+真实分派推断（动态执行数 UNVERIFIED）。详见 [`evidence/isa/`](evidence/isa/)。

2. **实际性能收益（A/B 主结论）：** 固定 1024 ODE32 机制主组 A/B=**1.0910×**，服务端耗时下降约 8.3%（10 个同轨迹请求总节省约 23.4 s，平均每请求约 2.3 s），中位 A/B 约 1.094×；R/B=**1.2326×**（融合激活量化的系统收益）；A/R=0.8852×。完整 768 WSB/384 对的端到端加速尚未完成，已生成的完整歌曲配对结果见 `evidence/performance/r2_performance_report.json`。全长自然预算组 A/B 见性能报告（显著小于短轨迹），完整 768 WSB 加速尚未完成，目前仅报告已生成完整歌曲的配对实测。单层受控试验显示单 GEMV 内核 INT8/BF16≈1.31–1.36×，但计入融合量化后单层 A/B 约 0.79–1.08×（不能把单核倍数当作端到端倍数）。

3. **音乐质量：** 当前公开有效候选×指标 40/3840、ASR 重复 40/3072、逐指标两臂同时有效配对 {'per': 2, 'songbench': 2, 'mulan': 2, 'allmusiccaps': 2, 'q3o': 0}；Q3O 因 70.5 GB 冻结权重缺失全部 PENDING；联合非劣性 **INCOMPLETE**，不得宣称无损或全量通过。

## 结论摘要

- 正式 WSB 生成覆盖：10/768（A 6/384，
  B 4/384）；配对完成
  4/384；失败
  0。
- 机制 93 槽：93/93；失败
  0；实际尝试记录 93，
  预热记录 26（预热不计正式）。
- ASR 真实重复：40/3072；候选表 10/768；独立选优 A/B 各
  3/192、2/192；候选×指标有效结果 40/3840；
  选优子集有效结果 20/1920。
- Q3O：0/768；冻结 30B 权重（约 70.5 GB）未下载、未运行，全部保持 PENDING，绝不以短片或替代模型补齐。
- 门槛：`{"GEN_FULL": "PARTIAL", "STANDARD_EVAL": "PARTIAL", "EXTENDED_EVAL": "PARTIAL", "KERNEL_ATTRIBUTION": "PASS", "REMOTE_VERIFIED": "PASS", "BLOG_READY": "BLOCKED", "NUMERICS": "FAIL"}`。
- 数值验收：融合激活量化与作者 Python 路径的激活 code 一致率
  0.999889，最大 code 差 1，
  scale 最大相对差 0.000000106；但 dequant 相对 L2 最大
  0.001674 超过预登记 1e-4（`dequant_rel_l2_ok=false`），
  强制回放 R/B top-1 一致率 0.9489 低于 99% 门槛，
  首次语义分歧在第 143 步。
  这是本轮实测发现，按失败项公开披露，不隐藏、不称为位等价。

## 1. GitHub 实际交付

- 分支 `validation/yue2-int8-blog-w7900`，Draft PR #55；固定数据提交
  [`2cf3ec818e7e65577d4935260cf17ab9fc7b5192`](https://github.com/AIwork4me/YuE2-ROCm-Research/blob/2cf3ec818e7e65577d4935260cf17ab9fc7b5192/research/yue2-int8-blog/qualification-v1.1/)。
- 公开根：`research/yue2-int8-blog/qualification-v1.1/`；逐行证据、分片、逐首评分表、
  复算脚本与声明索引均由公开文件构成。
- 复算入口：`analysis/recompute_from_public.py --mode PARTIAL|FINAL`；
  声明索引 `blog/CLAIMS.csv`；引用索引 `blog/CITATIONS.md`；图表 `blog/FIGURES/`。
- 每次分片推送均含回读 SHA-256/行数核对；最终远端回读收据记录在 PR 正文，避免自引用提交。

## 2. 全量执行

- WSB：A 6/384，
  B 4/384，共 10/768；
  失败 0，成功重试与失败均记录在本地逐尝试账本；
  已完成候选均为 server FLOAT WAV → native FP32 clamp → PCM24 FLAC，48 kHz 立体声。
- 机制：93/93；每臂完成数
  `{"A": 31, "R": 31, "B": 31}`；正式停止分布
  `{"A": {"n": 31, "abc_eos": 8, "abc_cap": 23, "semantic_eos": 11, "semantic_cap": 20, "rtf_gt1": 6, "rtf_denominator": 31}, "R": {"n": 31, "abc_eos": 8, "abc_cap": 23, "semantic_eos": 11, "semantic_cap": 20, "rtf_gt1": 8, "rtf_denominator": 31}, "B": {"n": 31, "abc_eos": 8, "abc_cap": 23, "semantic_eos": 10, "semantic_cap": 21, "rtf_gt1": 4, "rtf_denominator": 31}}`。
- 评分：ASR 40/3072；候选表 10/768；
  PER/SongBench/MuQ-MuLan/AllMusicCaps/Q3O 有效候选数分别为
  `40`（总计 40），Q3O 全为 PENDING；
  选优 A/B 各 3/192、2/192；缺失值保持空/PENDING，
  不补 0、不跨臂复制、不以 768 输出充当独立输入。
- 当前 provisional 选优 A 3/192、B 2/192；逐指标两臂同时有效配对
  {'per': 2, 'songbench': 2, 'mulan': 2, 'allmusiccaps': 2, 'q3o': 0}，不能作最终总体结论：
- A: n=3/192; provisional PER=0.07567567567567568, SongBench=6.81820045198713, MuQ-MuLan=0.5911890864372253, AllMusicCaps=0.4551210105419159, Q3O=PENDING
- B: n=2/192; provisional PER=0.05837837837837838, SongBench=6.824361869267055, MuQ-MuLan=0.580546498298645, AllMusicCaps=0.44962477684020996, Q3O=PENDING
- 阶段上限（cap）与提前 EOS 完整保留并分中英文统计于 `analysis/quality_summary.json`：
  10 个 WSB 候选中 ABC/语义停止原因见 `evidence/generation/runs.jsonl`；本轮样本均为 EOS，
  但只代表已完成候选，不推广到全量 768。

## 3. 质量（provisional；配对 bootstrap 20,000 次，seed 74074，prompt 分层）

| 指标 | A BF16 | B INT8 | B−A | 95% CI | 配对 n | 阈值 | 非劣性 |
|---|---:|---:|---:|---|---:|---:|---|
| PER (micro %, pp change) | 9.6011 | 8.5193 | -1.0818 | [-1.7297, 0] | 2/192 | 3.0 | INCOMPLETE |
| SongBench | 7.0098 | 6.9949 | -0.0150 | [-0.0361, 0.0062] | 2/192 | 0.3 | INCOMPLETE |
| MuQ-MuLan | 0.4765 | 0.4569 | -0.0196 | [-0.0286, -0.0106] | 2/192 | 0.03 | INCOMPLETE |
| AllMusicCaps | 0.3222 | 0.3324 | 0.0101 | [-0.0055, 0.0258] | 2/192 | 0.03 | INCOMPLETE |
| Q3O | PENDING | PENDING | PENDING | PENDING | 0/192 | 0.25 | INCOMPLETE |

- 主表仅使用独立选优结果；当前逐指标两臂同时有效配对数见上表，联合判断为
  **INCOMPLETE**；仅当 192/192 完整且区间不跨界才可判定通过。
- 工程参考界限（PER 增加 ≤3 pp；SongBench 0.30；Q3O 0.25；MuQ-MuLan 0.03；
  AllMusicCaps 0.03）为研究参考值，未获作者或 AMD 认证。
- 扩展（全部已完成候选，不替代标准表）：

| 臂 | 指标 | n / 计划 | 合计/均值 |
|---|---|---:|---|
| A | PER | 6/384 | 27.5973% micro (edits 1376 / ref 4986) |
| A | SongBench | 6/384 | 6.751109 |
| A | MuQ-MuLan | 6/384 | 0.444952 |
| A | AllMusicCaps | 6/384 | 0.293167 |
| A | Q3O | 0/384 | PENDING |
| B | PER | 4/384 | 10.0068% micro (edits 296 / ref 2958) |
| B | SongBench | 4/384 | 6.886432 |
| B | MuQ-MuLan | 4/384 | 0.465250 |
| B | AllMusicCaps | 4/384 | 0.347713 |
| B | Q3O | 0/384 | PENDING |

### 已完成 WSB 候选的音频与停止概况（partial）

| 臂 | n | 音频均值 s | 音频中位 s | 客户端中位 s | 语义 EOS | 语义 cap | <10s 数 |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 6 | 230.0 | 229.6 | 237.2 | 6 | 0 | 0 |
| B | 4 | 203.3 | 210.2 | 215.5 | 4 | 0 | 0 |

- 语言分组、逐 prompt 配对、异常样本 ID 与可复核指标见 `analysis/quality_summary.json`。
- Q3O 因冻结 30B 权重未下载而未运行（不截断、不替代、不填 0）；native vLLM 0.19.1 PER
  主环境未重建，本轮 PER 使用冻结评测器 patch-0007 的 transformers ROCm 回退路径并在
  receipt 中明确标注，未混入历史 vLLM 数据。
- 人工听评/MOS 未做，保持 pending；公开仓库不含歌词/转写/音素全文/音频。

## 4. 性能（真实 HTTP 请求，单卡 batch=1 并发=1）

### 机制 A/R/B 中位服务端耗时

| 分组 | 每臂 n | A (s) | R (s) | B (s) | A/R | R/B | A/B |
|---|---:|---:|---:|---:|---:|---:|---:|
| aux_ode2_1024 | 10 | 21.694 | 24.880 | 19.307 | 0.872× | 1.289× | 1.124× |
| length_ode32_2048 | 3 | 44.275 | 47.419 | 46.653 | 0.934× | 1.016× | 0.949× |
| main_ode32_1024 | 10 | 28.010 | 31.173 | 25.602 | 0.899× | 1.218× | 1.094× |
| natural_ode32_4096 | 8 | 177.170 | 202.861 | 173.534 | 0.873× | 1.169× | 1.021× |

- A=BF16，R=公开 INT8 delta + 作者 Python 激活量化（FUSED_QUANT=0），
  B=同 delta + 融合 HIP 激活量化（FUSED_QUANT=1）；全程独立身份校验。
- 主组 A/R=0.899×，
  R/B=1.218×，
  A/B=1.094×；
  辅助 ODE2 组 A/R=0.872×，
  R/B=1.289×，
  A/B=1.124×；
  自然完整预算组（真实 prompt latent）A/R=0.873×，
  R/B=1.169×，
  A/B=1.021×，
  且该组三臂组合 RTF 均>1（A 1.091、R 1.195、B 1.035），
  说明全长完整生成时融合的端到端收益大幅缩小，不能把短片段加速比推广到整曲。
- 旧的 1.277× 来自历史独立探针/消融，不与本轮冻结矩阵拼接；本轮分组 R/B 与 A/B
  的可复算数值见 `evidence/performance/mechanism_summary.json`，逐对比值与等长音频子集
  也在该文件 `comparisons.*.paired_ratio_median` / `equal_audio_*` 中列出。

### 逐阶段中位耗时（s）与组合 RTF

| 分组 | 臂 | n | server | ABC | semantic | transition | NAR | VAE decode | VAE write | client |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| aux_ode2_1024 | A | 10 | 21.694 | 2.189 | 18.495 | 0.0359 | 0.462 | 0.466 | 0.0403 | 21.703 |
| aux_ode2_1024 | R | 10 | 24.880 | 2.533 | 21.312 | 0.0414 | 0.479 | 0.466 | 0.0378 | 24.889 |
| aux_ode2_1024 | B | 10 | 19.307 | 1.924 | 16.373 | 0.0318 | 0.460 | 0.466 | 0.0449 | 19.315 |
| length_ode32_2048 | A | 3 | 44.275 | 2.188 | 29.743 | 0.0359 | 11.274 | 0.988 | 0.0388 | 44.284 |
| length_ode32_2048 | R | 3 | 47.419 | 2.528 | 32.447 | 0.0414 | 11.350 | 0.941 | 0.0368 | 47.427 |
| length_ode32_2048 | B | 3 | 46.653 | 1.924 | 29.904 | 0.0317 | 13.562 | 0.950 | 0.0440 | 46.661 |
| main_ode32_1024 | A | 10 | 28.010 | 2.191 | 18.515 | 0.0360 | 6.756 | 0.465 | 0.0409 | 28.018 |
| main_ode32_1024 | R | 10 | 31.173 | 2.532 | 21.290 | 0.0414 | 6.793 | 0.466 | 0.0459 | 31.182 |
| main_ode32_1024 | B | 10 | 25.602 | 1.925 | 16.372 | 0.0317 | 6.755 | 0.465 | 0.0463 | 25.611 |
| natural_ode32_4096 | A | 8 | 177.170 | 33.079 | 99.775 | 0.0006 | 41.973 | 2.270 | 0.1033 | 177.187 |
| natural_ode32_4096 | R | 8 | 202.861 | 41.170 | 116.015 | 0.0006 | 43.573 | 2.396 | 0.1054 | 202.880 |
| natural_ode32_4096 | B | 8 | 173.534 | 31.841 | 95.502 | 0.0006 | 43.851 | 2.296 | 0.1079 | 173.554 |

| 分组 | 臂 | n | 组合 RTF (Σ耗时/Σ音频秒) | attempts 均值 | 重试 | 音频均值 s |
|---|---|---:|---:|---:|---:|---:|
| aux_ode2_1024 | A | 10 | 0.5297 | 1.00 | 0 | 40.96 |
| aux_ode2_1024 | R | 10 | 0.6074 | 1.00 | 0 | 40.96 |
| aux_ode2_1024 | B | 10 | 0.4716 | 1.00 | 0 | 40.96 |
| length_ode32_2048 | A | 3 | 0.6920 | 1.00 | 0 | 60.11 |
| length_ode32_2048 | R | 3 | 0.7697 | 1.00 | 0 | 62.04 |
| length_ode32_2048 | B | 3 | 0.6499 | 1.00 | 0 | 71.88 |
| main_ode32_1024 | A | 10 | 0.6839 | 1.00 | 0 | 40.96 |
| main_ode32_1024 | R | 10 | 0.7726 | 1.00 | 0 | 40.96 |
| main_ode32_1024 | B | 10 | 0.6268 | 1.00 | 0 | 40.96 |
| natural_ode32_4096 | A | 8 | 1.0909 | 1.00 | 0 | 172.09 |
| natural_ode32_4096 | R | 8 | 1.1946 | 1.00 | 0 | 175.30 |
| natural_ode32_4096 | B | 8 | 1.0346 | 1.00 | 0 | 180.44 |

- 组合 RTF 与逐阶段时间来自公开逐请求行；RTF>1 计数见 `mechanism_summary.json`；
  单曲 RTF 不代表流式首音频延迟。

### Kernel 真实 HTTP 图回放（rocprofv3 进程级追踪）

| 臂 | INT8 GEMV launches | fused quant launches | BF16 GEMV launches | decode steps | raw CSV rows | GPU events filtered | exported rows |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 0 | 0 | 19701 | 96 | 482139 | 236998 | 236998 |
| R | 16500 | 0 | 3201 | 96 | 726800 | 356898 | 356898 |
| B | 16500 | 10900 | 3201 | 96 | 505532 | 247898 | 247898 |

- 追踪器：`rocprofv3 --runtime-trace --output-format csv` 包裹独立服务进程，
  覆盖 scheduler 子进程与完整 NAR/VAE；按正式 POST 请求的 CLOCK_MONOTONIC 窗口过滤，
  预热窗口不计入。计数对账：raw CSV 行 = 窗口外 + 过滤 = 导出 = 汇总；GPU 忙碌时间用区间并集，
  重叠不重复相加。完整脱敏事件导出（无截断）：A:A_gpu_events.jsonl.gz(da6a45334ffd…), R:R_gpu_events.jsonl.gz(aa4a78a821d1…), B:B_gpu_events.jsonl.gz(8de3c96e1fa1…)。
- 阶段切片窗口按响应阶段时长对 GPU 事件跨度比例划分，仅为归因近似；原始起止时间、
  stream 别名、correlation ID 与 kernel 名均保留在完整 gzip 事件表中。
- A 无 INT8 GEMV/融合量化；R 有 INT8 GEMV 且融合量化=0；B 两者均>0，与身份开关一致。

### VAE 优化（同权重、同 latent 字节、core/halo=1024/16）

| VAE | 候选 | 容差通过 | 真实 latent 稳态解码合计 (s) | 冷启动最大 (s) | 峰值 VRAM |
|---|---|---|---:|---:|---:|
| legacy | V0 | True | 8.217 | 89.087 | 11.58 GiB |
| legacy | V1 | True | 7.026 | 3.723 | 41.00 GiB |
| legacy | V2 | True | 7.033 | 3.248 | 32.59 GiB |
| default | V0 | True | 8.225 | 88.595 | 11.58 GiB |
| default | V1 | True | 7.042 | 3.659 | 41.00 GiB |
| default | V2 | True | 7.029 | 3.207 | 32.11 GiB |

- V0=未设 MIOpen 优化（默认），V1=`MIOPEN_FIND_MODE=FAST` + benchmark off，
  V2=V1 + 分块 tile 调度；选择规则预先冻结：V1/V2 容差一致时仅当 V2 两个 start 均≥1% 更快才选 V2。
  结果默认 VAE 与 legacy VAE 均选 V1（V2 提升在噪声内，平局记录于 `vae_selection.json`）。
- 覆盖说明：V0 default-MIOpen baseline executed on fixed boundary_1024 for two independent starts (both VAEs) because default MIOpen cold-find per shape is ~90s; V1/V2 executed on all 8 real + 3 boundary latents, two starts each. Disclosed limitation vs full-matrix V0.
- 同 latent 误差远小于容差：V1/V2 对 11 个 latent 最大误差约 1.38e-5、SNR>123 dB；
  V0 vs V1 在 boundary_1024 最大 4.31e-6、SNR 120.2 dB。V1 相对 V0 稳态约 17.6×、
  冷启动约 24× 收益；V0 峰值来自单 1024 latent 锚点，不能与 V1 长 latent 峰值直接比较。

### 数值正确性与已知偏差（真实激活 + 强制回放）

- 真实激活捕获：2310 次 linear 调用、165 个模块、
  K=[2048, 6144]；scale 合约 `max(amax, 1e-8) / 127`。
- 激活 code 精确一致率 0.999889（687/6,164,480 差异，最大 code 差 1），
  scale 最大相对差 0.000000106；同量化输入 GEMV 精确一致率
  1.0000（165 模块）。
- 但 dequant 相对 L2 最大 0.001674 > 预登记 1e-4，
  容差检查 `dequant_rel_l2_ok=False`；强制回放（1154 步完整轨迹）：

| 对比 | 步数 | top-1 一致率 | 最大绝对差 | 相对 L2 中位 | 相对 L2 最大 | 首次 top-1 分歧 |
|---|---:|---:|---:|---:|---:|---|
| A BF16 vs R INT8-Python | 1154 | 0.9428 | 0.641 | 0.0072 | 0.0651 | semantic@134 |
| A BF16 vs B INT8-fused | 1154 | 0.9489 | 0.750 | 0.0074 | 0.0700 | semantic@134 |
| R INT8-Python vs B INT8-fused | 1154 | 0.9489 | 0.875 | 0.0070 | 0.0735 | semantic@143 |

- 因此：融合量化相对作者 Python 路径的端到端语义一致率与 BF16 对照均约 94–95%，
  不是 99%、更不是位等价；不宣称“无损”。该偏差与容差超标作为正式发现报告。
- 评分器预检：PER/SongBench/MuQ-MuLan/AllMusicCaps 四项在诊断音频与 VAE V0/V1 配对音频上
  全部 `complete`，V0/V1 配对分数差在 1e-5 量级（`evaluator_precheck.json`）。

### 存储、显存与恢复

- 本地 overlay 保存生成/评测大文件（临时、易失），NFS 仅存公开仓库；公开证据持续回传 GitHub。
- 机制早期显存采样器误选 DRM 卡，故 `peak_vram_bytes` 公开为空、以 `peak_memory_mb`
  （torch 进程峰值）为准并披露；WSB/后续采样器已按 PCI/DRM 动态映射到实际卡，记录板载峰值。
- 恢复入口：`run_all.sh` / `resume.sh` / `status.sh`，独占 GPU 锁、逐槽哈希校验、原子落盘；
  断点重跑不会重复计入正式分母。

## 5. 博客与人工判断

- 已验证可引用：三臂真实分派与 rocprof 计数证据；融合激活量化相对作者 Python 路径的
  实测加速（主/辅/自然组）；VAE MIOpen FAST 冷/稳态收益与误差界；四项评测器 ROCm 回退
  预检通过；评分缓存与部分 WSB 候选真实数值（标注 provisional）。
- 有限范围可引用：已完成 10 个 WSB 候选的四项指标与停止/时长分布（逐指标配对
  {'per': 2, 'songbench': 2, 'mulan': 2, 'allmusiccaps': 2, 'q3o': 0}，非全量结论）；机制 natural 组小样本结果；数值容差超标是应引用的负面发现。
- 不可写：任何基于全量 768 的最终质量结论；未跑 Q3O 的 Q3O 分数；任何“无损”/位等价声明；
  任何 NVIDIA/CUDA 等效声明；未经人工听评的 MOS；历史 1.277× 作为本轮最终加速比。
- 仍需人工判断：盲听音质/人声/MOS、复杂编曲偏好、可接受的质量下降与产品回退阈值。

门槛：`GEN_FULL=PARTIAL`，`STANDARD_EVAL=PARTIAL`，
`EXTENDED_EVAL=PARTIAL`，`KERNEL_ATTRIBUTION=PASS`，
`REMOTE_VERIFIED=PASS`，`BLOG_READY=BLOCKED`。
