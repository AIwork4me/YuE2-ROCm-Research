# YR-PERF-1.3 中文科研报告

## A. 判决

**WSL2 已在本机 Radeon 8060S 上执行 gfx1151 AOT 和真实 YuE2 BF16 权重子图。作者 180 秒/78 秒、SGLang 完整端点复现、Windows 优化及产品晋级资格仍未成立。** Windows 冻结基线能够生成自然结束的中英文歌曲。中文长曲首轮为 166.639 秒音频，冷启动保存 WAV 耗时 291.718 秒，RTF 1.751。英文首轮为 222.959 秒、446.295 秒，超出 162–198 秒范围并保留在名册。两个样本均高于 G1 的 RTF≤1，尚无 G2、G3 资格。

## B. 主机、驱动和运行时

Ryzen AI MAX+ 395、16 核 32 线程、132,766,306,304 字节宿主可见 RAM，Windows 26300.9974，AMD 驱动 32.0.22032.6002。Windows 探针实际装载 System32 HIP DLL，报告运行时 70051384，gfx1151 AOT 32 个验证值通过。WSL2 采用 Ubuntu 22.04.5、6.18.33.2 WSL2 kernel、ROCDXG 1.2.1、ROCm 7.14.1 与可见 `/dev/dxg`。客户系统约 60 GiB RAM、16 GiB swap。SDK、驱动、软件组合和输入指纹见 [Windows 锁](../../../research/windows_gfx1151/yr_perf_1_3/WINDOWS_ENVIRONMENT_LOCK.json) 与 [WSL 锁](../../../research/windows_gfx1151/yr_perf_1_3/WSL_ENVIRONMENT_LOCK.json)。

WSL PyTorch 2.12.0+rocm7.14.1 首次实际 kernel 报 invalid image，补齐 gfx1151 和 gfx115x device pack 的独立 profile 后，FP32 elementwise、FP16/BF16/INT8 MatMul、Linear、causal SDPA、Conv1D、ConvTranspose1D 和分配/释放通过。真实 YuE2 BF16 `llm2vae.weight` 子图最大绝对误差 0.00390625，参考为 CPU FP32 运算后转 BF16。这个资格覆盖列出的算子和 learned subgraph。 [数值记录](W13_01_WSL_LEARNED_COMPUTE.json)

## C 至 F. 作者源码、契约与性能范围

PR #5 和上游 PR #53742 的 HEAD 同为 `3ec259fc297582d343d5791060aa64b9441e6c51`。PR #5 loader 的 weight/BLAS 策略、sliced attention、AMD GEMV、MIOpen 配置、Fast NAR 选择与 sampler 改动均属于候选机制。其相对贡献尚缺运行消融。PR #5 的 AMD sampler wrapper 调用 PR #38 的 `fast_topk_v3`，公开 4.25× 是 B=1、L=65536、k=512 的 F32 radix selection 对 torch.topk。真实请求 k=30/100，并经过 wrapper 的升桶、映射、收集和排序。PR #3 的既定 diff 属 NVIDIA Hopper 路径。资料中 #3 的另行指定保留 `AUTHOR_KERNEL_REFERENCE_AMBIGUOUS`。 [固定源码核验](W13_00_AUTHOR_ALIGNMENT_REPORT.md) [PR #5](https://github.com/yiakwy-xpu-ml-framework-team/AMD-sglang-benchmark-fork/pull/5) [PR #38](https://github.com/yiakwy-xpu-ml-framework-team/flash-float-jit-kernels/pull/38)

作者上游 PR 标注约 40 秒歌曲，附件在不完整传输中可读取的 WAV 头声明 40.9587 秒。精确 180 秒/78 秒的请求、WAV、日志、模型与计时边界仍缺。固定作者 Base/HEAD 归档已拆分，两个源码 manifest 需要 Torch 2.14.1，实际 AMD 索引在当前 profile 未找到该 wheel。公开仓作者源部署与精确复现分别保留阻塞状态。 [作者证据状态](W13_00_AUTHOR_EVIDENCE_STATUS.json) [上游 PR](https://github.com/sgl-project/sglang/pull/53742)

PR #38 兼容臂仅修改 SDK 发现的默认路径来源，保持设备 kernel 和基准原样。两种 B=1、k=512 公开形状的 8 项输入检查通过，相对现场 torch.topk 的倍率分别为 1.41× 和 3.28×。SGLang 固定 wrapper 在 k=30/100，宽度 32769/184704 的掩码样本完全匹配。构造跨度逾 255 时，四组仅保留排名首项，overlap 为 1/k。把同组分数乘 0.25 保持参考排名和输入结构，再次走同一 wrapper，四组全部完全匹配。该对照把已观测的失配与该路径的 radix 键域裁剪相联系。生产请求发生频率和性能贡献待测。 [TopK 微基准](W13_02_TOPK_MICROBENCHMARK.json) [采样 wrapper 反向对照](W13_02_TOPK_WRAPPER_CONTROL.json)

Windows A1-en 原始请求使用 checkpoint sampling 默认值。生效 ABC/Semantic 预算实测 4096/9000，实际自然结束为 768/1872 token，CFG=1、单分支，NAR 一段 32 步回调，512/16 VAE tile，48 kHz 立体声 PCM16。112.082 秒生成 74.879 秒，WAV SHA256 与冻结 A1-en 一致。长曲的显式采样参数同样按各阶段解析。有效契约审计区分请求、按固定源推导的解析值、日志实测预算及实际工作量。歌曲日志的逐次 velocity 未直接观察到，独立固定 NAR 回放确证 64 次。 [参数映射](W13_00_GENERATION_CONTRACT_MAPPING.csv) [生效观测](W13_00_EFFECTIVE_CONTRACT_OBSERVATIONS.json)

## G. 同源 GGML 跨环境

Windows 与 WSL 同源构建使用 YuE2 `81f3200e` 和 GGML `39927eae`。Q8_0、BF16、VAE 与英文请求 SHA 一致。保留了组合 SDK 内 ROCDXG ABI 不适配和 rocBLAS Tensile 设备数据路径缺失的 6 条失败。切到实际可用的隔离 wheel 运行时并绑定 gfx1151 设备库后，两精度均完成自然生成。 [总表](W13_08_COMPLETE_STAGE_SCOREBOARD.csv)

| 英文历史臂 | Windows T-COLD | WSL2 T-COLD | 音频时长 |
|---|---:|---:|---:|
| Q8_0 A1-en | 112.082 s，现场复跑 | 90.701 s | 74.879 s |
| BF16 A0-en | 186.271 s，现场复跑 | 153.811 s | 68.199 s |

Q8_0 的 21.381 秒端到端差值主要在 Semantic 阶段观察到，Windows 49.1 秒，WSL2 26.8 秒。两种精度的 ABC 和 Semantic token 文件各自逐字节相同，证明配对请求的 AR 工作量和轨迹一致。Q8_0 最终 PCM16 最大绝对差 2613、RMS 80.004 LSB，信号与差值能量比 36.03 dB。差异累积发生在 AR 之后，NAR 与 VAE 的各自贡献尚未独立对照。Windows BF16 旧冻结样本为 149.155 秒，与本轮 186.271 秒均复现同一 WAV 哈希。该波动幅度限制跨环境性能因果结论。 [PCM 复算](W13_03_A1_EN_PCM_COMPARISON.json) [YR-PERF-1.2 基线](../../windows_gfx1151_yr_perf_1_2/W12_09_COMPLETE_SONG_BENCHMARK.csv)

## H. 同 AOT kernel 跨环境

同一 gfx1151 ELF 代码对象 `bc241445…`，三次交替的每轮 host launch + synchronize 中位数，Windows 24.20、25.20、24.55 µs，WSL2 74.765、70.947、78.342 µs。各轮 100 个计时样本和全部 32 个验证值齐全。该提交/同步控制约 3.05× 的环境与软件栈关联差异包含 HIP 版本和宿主语言运行时。 [原始计时样本](W13_03_SAME_AOT_CODE_OBJECT.json)

## I. 固定与自然 AR 差距

Windows Q8_0 单分支固定上下文 p50 从 KV 128 的 10.662 ms 到 KV 4500 的 14.617 ms。双分支同两点为 11.473 与 28.570 ms。BF16 单分支为 40.849 与 46.171 ms。18 个上下文、4 组精度/分支组合、每组 234 次成功，组内相同位置重复 logits 最大差为 0。位置跨越 256 倍数观察到 GGML 索引形状变化。现有计数代表 GGML 形状和直接 backend 路径，HIP capture/replay 与设备时间需要单独追踪。 [固定上下文矩阵](W13_04_AR_CONTEXT_SUMMARY.json)

连续 4500-token 的 Q8_0 固定回放，Windows 总宿主墙钟 65.009 秒，p50 13.654 ms，p95 15.212 ms。WSL2 同一 probe、权重和轨迹为 73.925 秒，p50 15.364 ms，p95 19.956 ms。两边各有 19 次形状不匹配。前 1873 次固定调用累计 Windows 25.972 秒、WSL2 28.799 秒，历史 Windows 自然 decode 图调用累计 51.086 秒。定长连续回放与自然生成的跨环境方向不同，跨桶和上下文增长在该合成对照中不足以复现自然调用差距。真实 prefix、图状态、调用封装及测量时机仍有未隔离项。 [Windows 连续样本](W13_04_AR_Q8_0-stream4500.csv) [WSL2 连续样本](W13_04_WSL_AR_Q8_0-b1-stream4500.csv)

## J 至 L. NAR、原生优化和 VAE

Windows 固定 NAR replay T_lat=1872、prefix=132，完整执行 32 步/64 次 velocity，算子 unsupported 记数为 0，velocity p50 524.360 ms。自然 A1-en 借用的 NAR prefix、状态、条件和墙钟均另行记录。新中文长曲的 32 步累计墙钟 132.474 秒，英文 214.045 秒。只有具备同精度、同输入、同时间边界证据的候选才能进入迁移。 [固定 NAR 回放](W13_05_FIXED_NAR_CONTROL.json)

历史 VAE 整图严格分块 FAIL 保持。新 VAE 整窗用 4500 帧固定 latents，在两个进程各解码两次，每次输出 8,639,936 帧、179.999 秒，四份 WAV SHA 一致。647 节点的规划为 14,376,853,504 字节，观测设备空闲内存差约 23.56 GB，逐次 13.52–14.47 秒。7501 帧由研究上限受控拒绝，后续 NAR 成功运行。高精度全长参考、注入低内存恢复和严格 tiled equality 资格仍未关闭。 [VAE 对照](W13_07_VAE_CONTROL.json)

## M 至 O. 完整歌曲、差距分解和质量

Windows 中文长曲 ABC/Semantic 实际 1169/4166 token，英文 2461/5574。中文 Semantic 125.3 秒，英文 176.4 秒。两者构成单次自然生成的工作量观察，进一步的 180 秒对齐、多次运行、质量盲评和失败恢复均需要独立资格。当前无同工作量的作者栈结果，Workload、Precision、Runtime、Environment、Timing Boundary 与 Interaction 的端到端贡献保持未识别。已报告的分项计时属于各自实验边界。 [完整歌曲逐次回执](W13_08_COMPLETE_SONG_RECEIPTS.jsonl)

## P 至 T. 验核、晋级和交付

203 个冻结文件通过私有哈希复验。历史公开文件从固定 Git HEAD 延续。新合同审计以未经改动的 A1-en 为 pristine control 注入 7 项，配对 AOT 另做 4 项，逐项比对前后 SHA、实际错误码并复核原文件。旧协议已登记 12 项。新结果包含 2 项历史谓词的后继覆盖，历史其余协议和新跨环境全量尚未完成。工具经独立代码审阅并修复 duration budget 与 NAR frame 绑定缺陷。 [合同变异](W13_09_CONTRACT_MUTATIONS.json) [AOT 变异](W13_09_AOT_MUTATIONS.json)

当前交付为受限研究证据，资格逐项标记，默认引擎与 W7900 RC7 证据保留。未安装宿主驱动、改写系统 DLL 或提交第三方 PR。科研收口与产品资格分别留待独立考核。 [资格账本](../../../research/windows_gfx1151/yr_perf_1_3/QUALIFICATION_GATE_LEDGER.json) [Windows 复现](REPRODUCTION_WINDOWS.md) [WSL2 复现](REPRODUCTION_WSL2.md)
