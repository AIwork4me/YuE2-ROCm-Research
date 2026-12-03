# YR-PERF-1.4 中文科研报告

## A. 执行结论

**当前研究为 PARTIAL。完整歌曲生成已在 Radeon 8060S 两条物理 GPU 路径观察到。固定中文长曲的实际音频为 166.639 秒，Native 冷启动 285.508 秒，WSL2 227.242 秒，RTF 分别约 1.713 和 1.364。** Native 自适应 KV 再生成同一中文长曲，220.148 秒、RTF 1.321，WAV 逐位相同。当前结果未达到实时。双倍实时、78 秒目标、正式重复运行和独立科学接受均未通过。

## B. 环境及历史基线

使用 PR #25 合并后的 GitHub main `667f40725d2692a4c52e9dafaa43aade65e7d475`。PR #28 在预检时仍为开放草稿，RC805 的独立验核与权利处置保留开放。两侧物理探针读回各 32 个正确值。Native 实际 HIP DLL 版本 70051384，WSL2 运行时 71460850。见历史审计和环境锁。

## C. 完整性能瓶颈

固定 A1-en 如下。AR 时间含各自 prefill，NAR 为 32 步回调累计，其他模块没有使用设备时间补齐。

| 阶段 | YR-PERF-1.3 Native / WSL2 | YR-PERF-1.4 Native | YR-PERF-1.4 WSL2 | Native / WSL2 本轮比 | 证据 |
|---|---:|---:|---:|---:|---|
| ABC AR | 见历史原始日志 | 11.700 s | 12.100 s | 0.967× | Phase summary |
| Semantic AR | 49.100 / 26.800 s | 51.100 s | 28.700 s | 1.780× | 同请求同 token |
| Sampling | 见受控 AR | 见逐 token 诊断 | 见逐 token 诊断 | — | 独立实验臂 |
| NAR | 42.375 / 39.857 s | 42.884 s | 38.459 s | 1.115× | 32 步 |
| VAE | 见历史原始日志 | 4.333 s | 4.569 s | 0.948× | 完整分块解码 |
| Other | 见原始阶段边界 | 7.172 s | 8.720 s | 0.823× | Host wall 剩余 |
| End-to-End | 112.082 / 90.701 s | 117.189 s | 92.548 s | 1.266× | T-COLD |
| Actual Audio Duration | 74.879 / 74.879 s | 74.879 s | 74.879 s | — | PCM 帧 |
| Realtime Factor | 0.668× / 0.826× | 0.639× | 0.809× | — | 复算 |

中文长曲 Native 的主要耗时为 NAR 132.019 秒与 Semantic 121.6 秒。三组跨环境差值主要分布在 Semantic AR，结论为测量关联。 [基线分数表](YR14_00_BASELINE_SCOREBOARD.csv)

## D. Semantic AR 源码级根因

自然生成和旧连续回放共享 `qw3lm_forward_batch`。固定同一 Native 合成回放只改变 KV 容量，5632→18944→5632 行使累计前向 29.267→53.872→27.14 秒，图重建均为八次。同一 WSL2 对照为 27.109→27.307→26.682 秒。大预分配在 Native 固定工作量上重现了自然前向的高耗时。底层 physical placement、stride 和 TLB 贡献仍待分离。 [调用链](YR14_02_SOURCE_LEVEL_CALLGRAPH.md)

## E. Semantic AR 优化及收益

自然与 Teacher 对照在两平台分别实跑。Native 路径只调整物理 KV 容量和 GPU 内成长，保留原语义预算，A1-en Semantic 55.4→26.5 秒（约 2.09×），冷进程 121.687→86.733 秒。中文长曲 Semantic 121.6→64.1 秒，冷态 285.508→220.148 秒。两条 WAV 均逐位匹配先前各自的冻结输出。强制扩容固定回归的 153 个 logits、KV 与 prefill 文件全部逐位一致。正式重复运行与端到端晋级仍开放。 [优化回执](YR14_03_ADAPTIVE_KV_CONTROL.json)

## F. 作者 Kernel 迁移

| Kernel | Standalone | Numeric | Subgraph | Integrated | E2E Gain | Verdict |
|---|---|---|---|---|---|---|
| AMD GEMV | 历史 AOT | 历史固定 fixture | 历史 Head 变体退化 | NOT_RUN | — | 拒绝历史变体晋级 |
| Radix TopK | 本轮 WSL2 JIT | guard 84/84 | NOT_RUN | NOT_RUN | — | 原 wrapper 数值失败 |
| Fast NAR | 已核固定源 | 完整作者配对未跑 | NOT_RUN | NOT_RUN | — | 参考栈阻塞 |
| Sliced Attention | 已核固定源 | NOT_RUN | NOT_RUN | NOT_RUN | — | 待资格 |
| MIOpen VAE | 已核固定源 | NOT_RUN | NOT_RUN | NOT_RUN | — | GGML 算子路由不同 |

## G. TopK 正确性

原 wrapper 40/84 组偏离确定性参考，分数裁剪可实际丢失原始排名。回退保护 84/84 组匹配、175/420 次回退。在这 84 组中 guard 总耗时的中位数均较现场 `torch.topk` 高。合成矩阵只支持离散选择和代价结论。 [TopK 对照](YR14_05_TOPK_CORRECTNESS_AND_INTEGRATION.md)

## H. NAR 源码及可扩展性

`nar_build_graph` 在每次求值回绕 arena 并重建图。 `nar_velocity` 再重置 scheduler 并分配，上传状态与时间特征，然后计算和读回。每层 QKV/FFN 权重操作随帧数增长，attention 工作量还受完整 AR KV 长度、latent self-attention 与 padding 支配。自然 Q8 短曲固定语义流 1872 帧，完整 AR KV 从 902 token 的前缀继续扩到 2775 行。历史固定 1872 帧 probe 的 `ar_len=132` 属于不同 attention 负载。32 步 midpoint 保持每步两次已接受 velocity。Windows 的 NAR 回调在 1872、4166、5574 帧的自然曲分别为 42.884、132.019、222.700 秒。不同上下文使这些点不足以独立拟合硬件上限。

## I. Fast NAR 优化及收益

固定同形状、同 KV 的 scheduler allocation 复用在 1,872 帧上三臂数值逐位一致。累计速度求值耗时原 38.197 秒、复用 38.269 秒、恢复 38.526 秒，未观察到收益。六个长度测量见 [NAR 长度模型](YR14_06_NAR_SCALING_MODEL.md)。

## J. gfx1151 Roofline

历史同步读 117.18 GB/s。Q8 全部主要投影近似 1.569 GB/token 的逻辑量。在同口径和该历史带宽下得到约 13.39 ms/token 的权重扫描参照。实际缓存、同源矩阵精度、GPU idle 与 KV 流量仍需设备证据。 [带宽模型](YR14_07_GFX1151_ROOFLINE_AND_LIMITS.md)

## K. VAE 数值与稳定性

Native 三首复跑 WAV 哈希分别等于历史对应曲目。固定整窗与 tiled 历史严格 FAIL 持续有效。OOM 后的稳定性、跨环境固定中间状态和严格精度仍待独立对照。 [VAE 结论](YR14_08_VAE_NUMERICAL_AND_PERFORMANCE_CLOSURE.md)

## L. 集成候选

C0 两平台已物理复跑。C1 Native 自适应 KV 在固定英文和中文长曲观察到端到端收益。C2–C7 尚未完成，C1 的正式重复、组合消融与晋级仍开放。 [集成状态](YR14_09_ABLATION_MATRIX.csv)

## M. 全长歌曲与实时门槛

| 样本 | 实际音频 | Native T-COLD / RTF | WSL2 T-COLD / RTF |
|---|---:|---:|---:|
| 英文 A1-en | 74.879 s | 117.189 s / 1.565 | 92.548 s / 1.236 |
| 中文 C-Q8-zh | 166.639 s | 285.508 s / 1.713 | 227.242 s / 1.364 |
| 英文 C-Q8-en | 222.959 s | 447.815 s / 2.009 | 357.428 s / 1.603 |

英文长曲超出 162–198 秒窗口并保留。三条冻结请求每平台各一条冷启动，暖态及正式重复轮次未执行。Native 优化臂 A1-en 为 86.733 秒、RTF 1.158，中文 C-Q8-zh 为 220.148 秒、RTF 1.321。

| 资格 | Windows Native | WSL2 |
|---|---|---|
| Complete Song | 已观察到，正式 G0 待验核 | 已观察到，正式 G0 待验核 |
| 1.0× Realtime | 未达到，正式重复规则未执行 | 未达到，正式重复规则未执行 |
| 1.5× Realtime | 未达到 | 未达到 |
| 2.0× Realtime | 未达到 | 未达到 |
| 180 s / 78 s Target | 未达到 | 未达到 |
| Official Quality | NOT_RUN | NOT_RUN |
| Independent Scientific Acceptance | PENDING | PENDING |
| Product Release Qualification | PENDING | PENDING |

## N. 官方五项质量评测

沿用原 96-slot 名册。SongBench、PER、MuLan、AllMusicCaps、Q3O 与配对非劣效分析未执行。 [质量状态](YR14_11_QUALITY_EVALUATION_REPORT.md)

## O. 与作者性能差距

已复核公开 PR #53742 的约 40 秒场景，与独立提出的 180 秒/78 秒要求分别记录。作者原始 180 秒请求与对齐计时尚缺。AMD 当前索引未列出作者强制的 Torch 2.14.1。有上游源码发布，但已查到的发布文件为源码压缩包。W7900 历史结果的硬件和工作量单独保留。 [差距归因](YR14_12_AUTHOR_GAP_ATTRIBUTION_REPORT.md)

## P. 独立证据验核

已执行读原始产物的独立审计、25 项独立审计测试和外部于被测实现的代码审阅。失败样本、已声明和实测 token、PCM 帧数、模型身份及已经核实的 GPU 身份按证据规则记录。缺少独立科研接受，状态为 INDEPENDENT_ACCEPTANCE_PENDING。 [独立审计](YR14_13_INDEPENDENT_AUDIT.md)

## Q. GitHub 交付

已建立独立研究分支及开放草稿 PR #29。首个远端研究提交 79d7a0f 的 Windows 与 Ubuntu CI 均通过。 [草稿 PR](https://github.com/AIwork4me/YuE2-ROCm-Research/pull/29)

## R. 剩余问题

后续优先攻坚 NAR。中文优化长曲的 NAR solver 仍用约 122.7 秒，已超出这份音频的双倍实时总预算 83.32 秒。使用固定完整 AR KV 的长序列夹具对 attention、MMQ 与内存流量做逐算子消融，并校准 ROCDXG 和 Native 设备计时。正式候选还需完成长曲重复、组合消融、受控失败恢复和原 96-slot 官方评价。
