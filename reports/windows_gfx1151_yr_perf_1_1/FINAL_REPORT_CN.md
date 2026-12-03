# YR-PERF-1.1 研究报告

## A. 判决

本次在 Windows Native HIP Radeon 8060S 上完成了原始基线复核、Semantic 与 NAR 真实模型采样、BF16 分相 Head 适配与负结果，以及 VAE 默认数值失败的首个算子定位。**VAE 严格门禁仍失败，C0/C1 和 1×、2×、3× 实时资格均未建立。**

| 目标 | 本次证据 |
|---|---|
| Semantic | Q8_0 的 1,873 次 decode 图调用宿主累计 51.086 秒，概率计算与抽样合计 0.144 秒。完整设备关键路径尚待有效计时。 |
| BF16 GEMV | 保留 F32 激活与输出的实算子适配通过固定 fixture 数值对照。Semantic Head 中位数 1.395 ms，原 MMVF 为 0.731 ms。该变体拒绝晋级。 |
| Q8_0 GEMV | 在真实模型 Head 观测到 MMVQ，已有路径保留。独立新 Kernel 收益未测。 |
| NAR | 两臂均实跑了 32 步和 64 次速度求值。eager 热点在大矩阵与 Flash Attention，图构建和分配占比小。 |
| VAE | 首个转置卷积 GEMM 隔离复现，局部 F32 控制后 PCM 仍不逐位相等。 |
| 工程晋级 | 观测补丁为 RESEARCH_ONLY。无性能候选获批。 |

## B. 精确 Git 和环境

前驱研究为 ec66da413de62142a63d6743cee68f9dccfe850e。实际引擎 81f3200e8b138b9a20077422d40bcfaaf204b353，GGML 39927eae359a6a57118c179e63287d699627fb20。物理设备为 Ryzen AI MAX+ 395 与 Radeon 8060S，驱动 32.0.22032.6002，Windows Build 26300.9974。探针记录 HIP 运行时 70051384，用原生 gfx1151 code object 实际运算并读回 32 个值。SDK 固定 TheRock 7.14.0rc3。构建为 Release。历史四首原始曲重新独立核验了 EOS、32/64 和 WAV，已记录的 203 个文件复哈希均未变化。 [基线与验核](W11_00_BASELINE_INTEGRITY_VERIFICATION.json)

## C. 历史性能

13.0 秒与 23.9 秒的成绩对应 gfx1100 和提交到结果边界，折合 2.31×、2.51×。历史同名 MP3 可独立解码。精确回执连接不足，当前不作同工作量回归推断。 [历史性能核查](W11_00_HISTORICAL_PERFORMANCE_RCA.md)

## D. 设备画像

Graph Event、阻塞宿主阶段和 eager dispatch 均已观测。整图 Event 在大量 Semantic token 上明显低于阻塞调用，观察限制与对照已量化。Graph replay 下的 kernel 启动、并行、同步与 idle 百分比仍未建立。 [W11-01](W11_01_DEVICE_PROFILING_REPORT.md)

## E. Semantic 根因范围

Semantic Head 实际只回传相位的 32,769 个 FP32 logits。Q8_0 该阶段回传调用约 0.782 秒，主机概率和 RNG 累计约 0.144 秒。优化这些项目的可解释空间较小。已观测真实 MMVQ、MMVF、Attention 等 dispatch，区分设备层矩阵执行与宿主同步需要进一步的时间线。 [Operator samples](W11_01_OPERATOR_SAMPLES.csv)

## F. BF16 GEMV

语义 Head 的同算子实测约 1.91 倍耗时。ABC 的合并 P50 5.825 → 4.384 ms，原 GGML 三进程 P50 波动 3.20–6.09 ms，稳定收益未建立。对照使用真实权重及合成 FP32 激活，完整模型适配版 dispatch 和 teacher-forced 仍未取得资格。 [W11-03](W11_03_BF16_HEAD_QUALIFICATION.md)

## G. Q8_0 GEMV

观察到 Q8_0 packed 权重与 F32 激活的实际 MMVQ。两个串行诊断 Head Event 分别为 0.537 ms 与 0.456 ms。当前缺少具有完整量化契约与实测收益的候选。 [W11-01/04](W11_01_DEVICE_PROFILING_REPORT.md)

## H. NAR

Q8_0 宿主计算 38.490 秒，构图加分配约 0.142 秒。单次 eager Velocity 的 114 组 MMQ 与 28 组 Flash Attention 是主要观测热点。BF16 则采到相应的 BF16 BLAS 路径。真实形状不同，无法作为量化或 Kernel-only 性能对照。固定噪声、逐步数值优化和长序列实验待验。 [W11-05](W11_05_NAR_ROOT_CAUSE_AND_CLOSURE_REPORT.md)

## I. VAE

已在固定 525 帧样本复现原始 RED。第一个转置卷积的 GEMM 孤立重放即可复现短窗与整窗输出差异。单算子请求 F32 后共同上下文逐位一致。仅对全 VAE 的转置卷积请求 F32 仍留下 0.008118 最大 PCM 绝对误差，历史 YP-G14 与新严格核验保持 FAIL。底层 BLAS solution 和全部残差仍待确定。 [W11-06](W11_06_VAE_ROOT_CAUSE_CLOSURE_REPORT.md)

## J. Graph、Attention 和 Sampling

Graph 仍按历史配置启用。本次记录了 eager、capture 和 replay，不对所有配置设永久优化默认。完整 KV 生命周期、TopK 改写和独立 Attention 消融未跑。

## K. 固定工作量

BF16 两个真实权重切片的算子对照，以及 VAE 固定 latent 和单 GEMM 控制具有固定工作量身份。未取得 Semantic 或 NAR 全图固定输入加速资格。

## L. 完整歌曲

| 范围 | ABC / Semantic token | NAR | 实长 | 冷 CLI |
|---|---:|---:|---:|---:|
| 历史 A0-en | 682 / 1,705 | 32 / 64 | 68.199 秒 | 160.117 秒 |
| 本次 A0-en host-device | 682 / 1,705 | 32 / 64 | 68.199 秒 | 149.623 秒 |
| 历史 A1-en | 768 / 1,872 | 32 / 64 | 74.879 秒 | 125.224 秒 |
| 本次 A1-en 关闭诊断 | 768 / 1,872 | 32 / 64 | 74.879 秒 | 113.297 秒 |
| C0 / C1 | NOT_ESTABLISHED | NOT_RUN | NOT_RUN | NOT_RUN |

五次本次英文运行均双 EOS、无截断，48 kHz 双声道，并与各自历史 WAV SHA-256 一致。A0-zh 与 A1-zh 历史原始证据保留。新中文候选、暖 P50/P95、候选峰值内存未测。冷态数据受运行环境变化与诊断开关影响，未归因为发布 Kernel 的性能收益。 [全部本次曲目](W11_09_NATIVE_SONG_OBSERVATIONS.csv)

## M. 实时

本次 A1-en 同构建无诊断控制约 0.661× 实时。G1、G2 和 G3 均未建立，其他时长和精度不能外推。

## N. 音乐质量

32 候选 smoke 缺合格 C0/C1，未跑。完整官方五指标及 96/384 候选仍属于后续正式研究。现有证据只支持生成契约与音频身份核验。

## O. 可靠性

本次五个英语样本完成。多 Job、长上下文、取消回归与连续请求压力未建立。旧 Windows WSB 测试在父提交和此工作树同样因实机 gfx1151 识别与测试的 gfx1100 断言冲突而失败。

## P. PyTorch 独立参考 RCA

三个 wheel 控制的 fill_ 均成功，后续 conv1d 均返回 miopenStatusInternalError。显式预加载 System32 HIP 的进程以 0xc0000005 退出。原 hipErrorInvalidImage 在 wheel 对照中未复现，历史根因仍开放。 [W11-08](W11_08_PYTORCH_REFERENCE_RCA.md)

## Q. 证据验核

分别核对全部五个本次 WAV、两臂 32/64、隔离矩阵误差及 BF16 逐样本统计。CPU 测试包含损坏 WAV、NaN、缺失及多余 velocity 和不完整 dispatch 记录。完整 Mutation 清单仍为 PARTIAL。原始模型、歌词、音频、日志及 SDK DLL 继续保存在本地，公开提交保留脱敏指标、哈希及复现源码。

## R. 工程晋级

无 Engineering Promotion Candidate。诊断工具可供单独审阅。BF16 适配变体在 Semantic 算子试验未达到性能门禁。VAE 局部 FP32 未达到严格 PCM 门禁。

## S. 上游贡献

研究补丁按来源拆分。适配附上固定原仓 Apache-2.0 LICENSE。上游社区 Issue、PR 与 Release 暂无实际提交。

## T. 剩余工作

修正或替换完整图计时，开发并验证 Q8_0 和 NAR 真实候选，继续隔离 VAE 稳定算术方案。候选产出后须完成固定输入与自然生成配对、长曲与稳定性、实时资格和正式独立验收。 [任务账本](../../research/windows_gfx1151/yr_perf_1_1/TASK_LEDGER.json)

## U. 复现

见 [Windows 复现](REPRODUCTION_WINDOWS.md)。证据索引含本次公开文件摘要。

## V. 资源与交付

各本次 GPU/Profiler 子进程已结束，记录的 GPU 租约已关闭。模型缓存和原始文件在位。推动 GitHub 的精确 HEAD 与 CI 由 PR 的最新记录核验。 [Draft PR #25](https://github.com/AIwork4me/YuE2-ROCm-Research/pull/25)
