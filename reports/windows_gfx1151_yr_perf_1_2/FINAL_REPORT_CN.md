# YR-PERF-1.2 Windows gfx1151 研究报告

## 裁决

**两项布局优化通过了固定输入的逐位对照，均未通过性能门槛。VAE 整窗在本机完成了最长 300 秒级的重复解码，原严格分块门禁继续 FAIL。C0/C1、实时和产品资格均待建立。**

本轮以 Draft PR #25 的 `e8aec77ca7f5f36fc81d8ac367f764ff212bb7f8` 为前驱，在 Windows Build 26300.9974、Radeon 8060S、gfx1151、Wave32 上实际运行。AMD HIP runtime 版本为 70051384，SDK 使用已校验的 TheRock 7.14.0rc3。引擎 `81f3200e8b138b9a20077422d40bcfaaf204b353`，GGML `39927eae359a6a57118c179e63287d699627fb20`。公开证据和原始文件完整性分别按 Git blob 与私有 SHA-256 清单复核。 [环境与来源](../../research/windows_gfx1151/yr_perf_1_2/SOURCE_PROVENANCE.json)

## 设备计时与性能模型

主流和设备完成的同步宿主边界通过已知工作量对照。P3 主流 P50 约 0.10 ms，设备 P50 约 0.42 ms。P0、P4 出现负 Event。WPR 启动因当前环境的系统性能分析策略失败。保留独立的设备时钟、宿主时钟与错误样本，正式 A/B 比较使用同步宿主边界。 [计时资格](W12_00_PROFILING_QUALIFICATION_REPORT.md)

4 GiB 工作集同步壁钟 P50 的逻辑读带宽为 117.18 GB/s，双侧复制为 139.06 GB/s。实际 hipBLAS 的最高形状中位吞吐为 FP32 2.35 TFLOP/s、FP16×FP16→FP32 4.43 TFLOP/s、BF16×BF16→FP32 3.92 TFLOP/s、INT8×INT8→INT32 20.09 TOP/s。实测范围为上述实现和形状。独立 DRAM 流量计数与可达硬件上限尚未确定。历史 74.879 秒样本保持其他阶段耗时，需要 Semantic/NAR 同时提速约 1.71×、5.53×、21.63× 才能分别达到 G1、G2、G3。 [吞吐与实时预算](W12_01_REALTIME_FEASIBILITY_REPORT.md)

## Transformer Block

层 0 隔离基准含真实权重、实际 token embedding、原模型前缀产生的 KV、RMSNorm、QKV、RoPE、Flash Attention、KV 更新、O 投影、FFN 与残差。133 个有效位置、256 padding，40 个图节点。Q8_0 与 BF16 的阻塞图 P50 为 0.423 ms 和 1.049 ms，分别对应其权重精度。跨层与长前缀覆盖待扩充。 [Q8_0](W12_02_BLOCK_Q8_SAMPLES.csv) · [BF16](W12_02_BLOCK_BF16_SAMPLES.csv)

固定源代码将 Q/K/V 和 Gate/Up 权重在加载时拼接。成功匹配后，一个 Q8_0 投影调用生成一次 Q8_1 激活，作为拼接权重的共同输入。Q8_0 每块为 32 个 INT8 和 F16 尺度，激活走 Q8_1，整数点积按块尺度参与累加。单独分派的投影仍各自量化。当前数据支持关闭对现有拼接分支的重复优化假设。

Q8_0 单列 QKV 候选去掉三个投影切片各自的 materialization。28 层图节点 1,125→1,041，`CONT` 168→84。三组配对中 96 个固定 token、初始 prefill logits、每层 K/V 共 153 个捕获产物逐字节相同。相同二进制与 Graph 可用配置的暖样本为每臂 264 个，P50 12.4166→12.5404 ms，P95 13.2775→13.9474 ms。首轮 eager 的 P50 改善约 1.08%，仍低于 5% 门槛。候选判定 **REJECTED**。1.1 中约 1.91 倍耗时的作者 BF16 Semantic Head 变体也保持 REJECTED。 [固定工作量消融](W12_09_FIXED_WORKLOAD_ABLATION.csv)

## NAR Matrix、Flash Attention 与 32 步求解

1.1 的真实诊断显示，Q8_0 NAR 主要走 MMQ，BF16 对应形状走 BLAS。Q8_0 fused QKV、Gate/Up、Down 示例 M/N/K 分别为 4,096/1,874/2,048、12,288/1,874/2,048、2,048/1,874/6,144。该清单保留真实形状及诊断 Dispatch 数。量化激活、packing、workspace 和实际 DRAM 流量未进入基本逻辑字节数。等有效精度的 MMQ/BLAS 切换、Wave 级矩阵调优、Flash Attention backend 选择的独立收益仍待测。 [NAR shape 与 route](W12_01_NAR_OPERATOR_ROOFLINE.csv)

NAR 研究候选使用可处理 stride 的 F32→F16 copy，一次完成 K/V 的 permute materialization 和 cast。固定 1,872 latent 帧、一个 variation、132 token 的真实 AR KV、相同噪声、28 层及 Flash Attention。GPU backend placement 每次验证，32 步 midpoint 实跑 64 次 Velocity，独立验核逐步重算更新并校验 64 个 Velocity 与 32 个状态。两组同条件配对四个进程的 98 个 payload 逐字节相同。图节点 1,303→1,247，P50 562.979→562.552 ms，P95 866.896→856.114 ms。0.076% P50 改善低于 5% 门槛，判定 **REJECTED**。初次 NAR 样本因 Graph 配置异步发现不一致而保留为非受控观察。 [固定工作量消融](W12_09_FIXED_WORKLOAD_ABLATION.csv)

## VAE 根因与工程整窗

525 帧、core 512、halo 16 重现历史严格 RED。输出首处分歧在第 983,040 帧，最大绝对差 0.0118560791；两臂 WAV 复现冻结哈希。rocBLAS 进程 trace 将第一个转置卷积 GEMM 的 525 和 29 列默认路径绑定到 Tensile，计算类型为 F16。将短激活按全局列位置填充到 525 列、保持默认精度后，319,488 个共同上下文值完全匹配。独立的 FP32 控制也完全匹配该算子。已确定 provider、计算类型与该 shape 对照的因果作用，底层具体 solution、累加顺序与后续算子残差未闭环。整图严格分块继续 FAIL。 [GEMM 证据](W12_07_VAE_CANONICAL_GEMM.json)

独立的全 GPU 整窗程序通过 525 帧对照，两次 F32 WAV 匹配已验证 HIP 整窗的历史输出。30、60、120、180、300 秒级的六长度矩阵包含所有测得样本，长输入由冻结数据重复扩展。7,500 帧试验的图计划约 22.32 GiB，GPU 可用内存前后差约 36.45 GiB。7,501 帧由显式准入上限拒绝。CPU 参考的默认结果最大差 0.129777；未取得高精度参考容差和低内存恢复验证。整窗路径可进入研究审阅，安全资格为 PARTIAL。 [工程内存与数值](W12_08_ENGINEERING_SAFE_PATH_REPORT.md)

## 完整歌曲、实时与质量

用原冻结请求与未经候选补丁改动的 Native HIP 二进制复跑两首英语基线。两首均双 EOS、无截断、32 步 midpoint、64 次 Velocity、48 kHz 双声道，WAV 与各自历史基线逐字节一致。

| 指标 | 历史 BF16 A0 | 本轮 BF16 A0 | 历史 Q8_0 A1 | 本轮 Q8_0 A1 |
|---|---:|---:|---:|---:|
| ABC / Semantic tokens | 682 / 1,705 | 682 / 1,705 | 768 / 1,872 | 768 / 1,872 |
| 音频秒数 | 68.199 | 68.199 | 74.879 | 74.879 |
| 冷态 CLI 秒数 | 160.117 | 149.155 | 125.224 | 116.076 |
| RTF | 2.348 | 2.187 | 1.672 | 1.550 |
| 当前实时倍率 | — | 0.457× | — | 0.645× |

这些运行是单首基线复跑。候选 C0/C1、暖态 P50/P95、32 候选有界质量和完整曲目可靠性需要满足前置资格后再做。完整 WSB、公平性、便携运行时及独立产品验收待后续研究。 [完整曲目观察](W12_09_COMPLETE_SONG_BENCHMARK.csv)

## 验核、晋级与资源

独立审阅复算了同步计时、两对布局消融的逐位一致性、跨长度整窗 WAV 与内存数据。实际注入 12 项 Mutation，干净对照通过，12 项均以预期错误退出，原始样本指纹未变。完整 30 项 Mutation 未建立。正安全门禁与研究性能门禁均需继续独立审阅。Windows WSB 恢复测试的设备输入已参数化，覆盖 gfx1100 和 gfx1151，并保持错误架构负对照。 [Mutation 账本](W12_10_MUTATION_ASSURANCE.json) · [资格账本](../../research/windows_gfx1151/yr_perf_1_2/QUALIFICATION_GATE_LEDGER.json)

**晋级建议**。将同步壁钟、真实层与 NAR replay、独立整窗准入获得的工程材料提交独立评审。两项布局补丁保留研究状态并拒绝默认晋级。VAE 下一步优先覆盖独立高精度参考、形状稳定的后续算子及受控内存恢复。NAR 下一步先在真实形状上证明同有效精度的单算子 MMQ 收益，再进入完整 32 步。没有具备证据的上游贡献包发布。

最终重算 203 个历史冻结文件零差异。GPU Worker 已退出，WPR 非录制，独占租约重新打开验证后释放。远端精确 HEAD 与 CI 由 Draft PR #25 记录。 [Windows 复现](REPRODUCTION_WINDOWS.md) · [Draft PR #25](https://github.com/AIwork4me/YuE2-ROCm-Research/pull/25)
