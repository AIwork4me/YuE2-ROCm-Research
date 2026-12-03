# YR-PERF-1.0 Windows gfx1151 研究报告

## A. 结论

Radeon 8060S 上的 Windows Native HIP 已运行 BF16 和 Q8_0 完整中英文歌曲。实际执行了 ABC、Semantic、32 步 midpoint NAR 和 VAE，中文两臂独立调度诊断都只有 `ROCm0` split。Q8_0 冷态完整曲为 115.33–125.22 秒，实长 69.80–74.88 秒。BF16 冷态为 158.22–160.12 秒，实长 68.20–69.24 秒。观察到的暖进程最高约 0.60× 实时，G1、G2、G3 均未在这些样本达到。

作者 BF16 GEMV 完成 Windows AOT 数值复现。现阶段缺少与同契约 GGML 的成对收益证据。Q8_0 固定输入 Kernel 优化尚未取得资格。VAE 的固定输入实验复现了 tile 与整窗输出的差异。完整音乐质量、正式评测和产品晋级均待验证。

## B. Git 与环境

研究仓 `AIwork4me/YuE2-ROCm-Research`，ID `1414197760`。基于 main `4276f5c3743458add99cfe6f35f6298899ecdbb5` 开独立分支。Windows 引擎为 `81f3200e8b138b9a20077422d40bcfaaf204b353`，GGML 为其声明 submodule 加两个既有 Windows 补丁，最终 `39927eae359a6a57118c179e63287d699627fb20`。Windows 11 26H2 Build 26300.9974，Windows 枚举 CPU 为 Ryzen AI Max+ 395，GPU 为 8060S，驱动 `32.0.22032.6002`。DXGI LUID、PCI、DLL 路径与哈希、SDK 内目录、二进制和编译清单详见 WP01。147 个 `.cu` 编译单元均显式目标 `gfx1151`，COFF fatbin 同样检出该目标。

## C. Linux 迁移

保留 RC7/RC7.2/RC7.3-A 固定证据和作者署名。复用了现有 Windows FA 量化编译兼容补丁；适配了独立 GEMV AOT 和调度记录；GGML 原已有 Flash Attention、静态 KV、NAR 求解器、GEMM/col2im VAE 和 Q8 矩阵向量实现。MIOpen FIND 模式对应特定 Linux VAE 路径。完整差异和 W7900D 的实验范围见 WP00。

## D. Windows 基线

| 原生精度 | 冷态 CLI P50 | 冷态 CLI P95 | 真实音频范围 | 暖进程英文请求 P50 | 暖进程英文 RTF |
|---|---:|---:|---:|---:|---:|
| BF16 | 159.17 秒 | 160.12 秒 | 68.20–69.24 秒 | 159.25 秒（n=1） | 2.335 |
| Q8_0 | 120.28 秒 | 125.22 秒 | 69.80–74.88 秒 | 124.86 秒（n=2） | 1.667 |

冷态每个精度 n=2。所有有效基线请求均完成。首曲时间、暖机样本、实际 token 和 EOS 见 [逐请求性能](WP01_BASELINE_PERFORMANCE.csv) 与 [首曲报告](WP01_FIRST_SONG_REPORT.md)。自然生成轨迹会改变实际工作量。

## E. 瓶颈

Q8_0 冷态两个样本约 47–48% 宿主机时间落在 Semantic Decode，约 35–36% 在 NAR 求解，VAE 约 3%。目标若为 2× realtime，需要共同优化多个阶段。当前阶段画像包含宿主机计时、真实调度 split 和一段 GPU 进程内存采样，缺少逐 Kernel 设备计时和启动/同步归因。见 WP02 记录。

## F. GEMV 与 Q8

作者 BF16 GEMV 的独立 AOT 在六形状上运行，587955 个逐元素结果与 BF16 舍入 FP64 参考一致。全 LM Head 形状 `184704 × 2048` 的 HIP Event P50 5.085 ms，逻辑带宽约 148.87 GB/s。保留小形状非正 Event 及批量计时控制。GGML 路径的激活/输出数据类型、原生分相 head 以及真实调度尚需成对测试。398 个 Q8_0 张量与 229 个 F32 张量组成独立实验臂。 [AOT 结果](WP03_AUTHOR_AOT_REPORT.md)

## G. Attention 与 Graph

基线保留 Flash Attention 和 HIP Graph 编译配置。同一首 Q8_0 英文曲反转实验顺序并关闭诊断日志后，Graph off 用时 112.28 秒，默认 Graph 115.25 秒，WAV 哈希完全相同。带诊断日志的独立配对为 115.96 对 132.33 秒。KV 生命周期、Attention 后端切换与固定前缀数值仍需独立验证。 [Graph 对照](WP05_Q8_GRAPH_COMPARISON.md)

## H. NAR 与 VAE

回执实际重新核验 32 个步回调和 64 次 midpoint velocity。固定 525 帧 VAE 的默认 tile 与整窗差异从帧 983040 开始，最大绝对差 0.011856，RMSE 0.000263。强制 HIP BLAS FP32 后最大差降到 0.000360。整窗上下文裁剪和 CPU 分段对照均逐字节匹配各自整窗参考。PyTorch 最小 GPU 算子失败，MIOpen 的 VAE 调用未建立。 [固定 Latent 记录](WP07_FIXED_LATENT_VAE.md)

## I. TopK

完成作者 radix 的范围、排序和复用审计。GGML 目前在允许的相位范围做主机 `partial_sort`。Linux 的 `span > 255` 缺陷和完整 wrapper 回归有固定引用。Windows 原始 JIT wrapper 的数值和性能资格未成立。

## J. 消融

BF16 与 Q8_0 是精度臂。AOT GEMV、VAE 整窗/分段和 Graph 试验属于独立诊断。没有测得覆盖全部候选的单因素与交互矩阵，C0/C1 未产生合格配置。

## K. 完整音乐规模

本次自然结束输出仅覆盖约 68–75 秒。30/120/180/300 秒独立合格档位未建立。实际时长由每首 WAV 重新解码得出。

## L. 原创质量

冻结了 6 个中文、6 个英文原创任务，包含 Pop、Rock、Folk、Electronic、Jazz、Ballad 和三种歌词规模，2 个固定种子乘 4 个 Arm 共 96 槽位。正式试验尚未跑，独立盲听 `HUMAN_REVIEW_PENDING`。基线完整性验证与正式质量样本分开管理。

四首冷态基线音频均可完整解码，峰值/RMS、零样本与 int16 端点样本计数见 [PCM 基线检查](WP10_BASELINE_PCM_SANITY.csv)。BF16 英文 51 个、Q8 中文 69 个样本达到 int16 编码端点，分别约占 0.00078% 和 0.00103%。这种计数不判定可听失真或整体质量。

## M. 官方五指标

Windows BF16、Q8_0 均为 `NOT_RUN`。论文和 Linux 的五项历史表作为独立参考。 [五指标表](WP10_OFFICIAL_SCOREBOARD.csv)

## N. 质量 RCA

已阅读历史 RC7.2 的 Q3O 全长修复，以及 PER 单提示词敏感度。Windows 未执行官方评测，当前无可归因的 PER/Q3O 差异。525 帧 VAE 差异按数值和失败门禁保留。

## O. 稳定性与恢复

固定英文请求在每臂冷 CLI、首个服务器请求和暖进程请求保持相同 WAV 哈希。冷、暖均保留有限样本范围。30 次和长曲压力、分阶段取消和恢复尚未完成。

## P. 证据可信度

独立 CPU 审计器重新读取实际日志、EOS、各步回调、WAV 参数、帧数和音频哈希。CRLF、错误架构、CPU/Vulkan 混标、早期 EOS 混用、请求 32 却仅执行 16、缺少 ABC、截断、无效帧和错误音频长度均有测试。预检曾发现英文请求摘要多抄一位，保留失败回执并根据原始文件重算后重新运行。完整证据身份与全量 Mutation 尚未通过资格门禁。

## Q. 工程晋级

现有 Windows 构建修复、作者 AOT 和可选调度回执均有最小补丁与边界。便携运行时还需干净环境、离线、路径和再分发验证。独立验收缺失时，晋级保持 `RESEARCH_ONLY` 或 `NOT_ESTABLISHED`。

## R. 上游贡献

研究分支保存 Windows FA 构建的已有补丁及其来源、原作者 AOT 封装与独立数值复现、GGML 调度回执补丁。Torch/HIP 错误和 VAE 接缝均已记录对照。外部上游 Issue、PR 和库发布均未提交。

## S. 复现

构建、CLI、服务、AOT 以及检查命令见 [Windows 复现记录](REPRODUCTION_WINDOWS.md)。原始请求和音频从本地授权缓存按哈希复核。公开仓包含纯源代码与脱敏证据。

## T. 剩余工作

设备级性能画像、真实 GGML BF16/Q8 算子对照、可验证 Graph/KV/Attention/TopK 资格、合格 C0/C1、96 候选和官方五指标、便携性、独立评审。Windows 版 Torch 首次 Kernel 失败和 VAE 窗口差异仍是具体的技术入口。见 `BLOCKERS.md` 与 `QUALIFICATION_GATE_LEDGER.json`。

## U. 资源与交付状态

截至 2026-12-03 12:14（上海），本任务 GPU 子进程和模型下载已退出，查询未发现遗留的任务引擎或探针。采样仍可见其他 Windows 显示和 copy engine 活动。本地保留已校验模型和原始证据。GitHub 远端 HEAD、Draft PR 与精确 CI 结果以推送后的独立核验为准。
