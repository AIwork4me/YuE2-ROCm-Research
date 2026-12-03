# MISSION YR-PERF-1.2 — Transformer Block & NAR Matrix Acceleration, Deterministic VAE Closure

## 0. Executive Mission

你是一名 Principal AMD GPU Software Engineer、RDNA GPU Kernel Architect、GGML Runtime Engineer、Quantized Computing Engineer、Numerical Computing Scientist 和 AI Music Generation Researcher。

请在真实 Windows + AMD Radeon 8060S（gfx1151）平台上，继续完成 YuE2-ROCm-Research 的高性能音乐生成研究。

本次 Mission 的核心技术路线：

**从移植 Linux Kernel，转向针对 gfx1151 实际 Transformer 和 NAR 工作负载进行原生优化。**

不再假设 Linux SGLang 的优化机制能够直接优于现有 GGML Native HIP 实现。

必须深入理解：

- gfx1151 的实际内存带宽和计算能力。
- RDNA 3.5 的 Wavefront、矩阵计算及指令特性。
- GGML 当前的 MMVQ、MMVF、MMQ 和 BLAS 实现。
- YuE2 完整 Transformer Block 的真实计算图。
- Q8_0 权重及 Q8_1 Activation Quantization。
- NAR Flow Matching 的真实大矩阵计算。
- Flash Attention 和 Tensor Layout。
- VAE 跨窗口 Shape-dependent Numerical Behavior。

本次有三个核心目标：

### Objective A — Transformer Block Native Acceleration

从单个 LM Head 优化升级到完整 Transformer Block 优化。

重点研究 Q8_0 MatVec、Activation Quantization Reuse、QKV/FFN Fusion、KV Cache 和实际 Layout Conversion。

### Objective B — NAR Matrix Acceleration

在保持完整32步 Midpoint ODE、每个完整 Chunk 64次 Velocity Evaluation 的前提下，优化真实 NAR GEMM、MMQ、BLAS、Flash Attention 和 Tensor Layout。

### Objective C — Deterministic VAE Closure

继续定位和关闭 VAE Shape-dependent Numerical Divergence，建立确定性分块解码方案。

同时建立独立的 Native HIP Full-context Safe Decode 路径，为未来稳定产品提供经过验收的安全工程选择。

最终希望取得：

- 可信的 gfx1151 Hardware Roofline。
- 完整 Transformer Block 固定输入性能突破。
- NAR 完整32步固定工作量性能突破。
- VAE 数值缺陷根因级关闭。
- 经过验证的安全解码路径。
- 合格的 BF16/Q8_0 候选配置。
- 完整音乐实时生成候选。
- 可维护、可复现、可独立验收的工程资产。

不要只输出计划或技术建议。

立即执行实际源码审阅、构建、固定输入实验、GPU Profiling、Kernel 优化、数值验证、完整歌曲生成、独立证据核验和 GitHub 交付。

---

# PART I — Repository, Hardware & Governance

## 1. 唯一正式交付仓库

https://github.com/AIwork4me/YuE2-ROCm-Research

Repository ID：

1414197760

现有 Draft PR：

https://github.com/AIwork4me/YuE2-ROCm-Research/pull/25

YR-PERF-1.1 已核查 HEAD：

e8aec77ca7f5f36fc81d8ac367f764ff212bb7f8

YR-PERF-1.0 已核查 HEAD：

ec66da413de62142a63d6743cee68f9dccfe850e

现有分支：

mission/yr-perf-1.0-windows-gfx1151-native-hip

执行前重新核查：

- Repository ID。
- PR Base。
- PR Head。
- 远端最新 SHA。
- 本地工作树。
- 未提交修改。
- 当前 GPU Lease。
- 是否存在其他 Agent 并行研发。

优先在现有 PR #25 上进行 forward-only commits。

如果分支已有其他活动研发者，则创建明确依赖于 YR-PERF-1.1 固定 HEAD 的独立后继分支：

mission/yr-perf-1.2-transformer-nar-vae

不得覆盖其他研发者的工作。

禁止：

- Force push。
- 改写 Git 历史。
- 擅自合并或关闭 PR。
- 修改已经冻结的 YR-PERF-1.0/1.1 历史报告及原始证据。
- 修改 Linux RC7.1、RC7.2、RC7.3 科研证据。
- 干扰 W7900 上正在进行的 RC7.3-B 工作。
- 占用其他项目的 GPU。
- 擅自创建或修改未来产品仓。
- 发布未经独立验收的 Release。
- 未经授权向外部社区提交 Issue 或 PR。

第三方源码修改应通过研究仓中的最小 Patch Series、固定上游源码、构建配方及回归测试交付。

不得让科研成果依赖未提交的本地 Fork。

## 2. 目标物理平台

- AMD Ryzen AI MAX+ 395 系列。
- Radeon 8060S。
- gfx1151。
- RDNA 3.5。
- 40 CU。
- 128GB UMA 系统配置。
- Windows Native HIP。

上一轮已验证的历史环境：

- Windows Build 26300.9974。
- AMD Driver 32.0.22032.6002。
- TheRock SDK 7.14.0rc3。
- yue2.cpp：81f3200e8b138b9a20077422d40bcfaaf204b353。
- GGML：39927eae359a6a57118c179e63287d699627fb20。
- Native HIP AOT。
- BF16 GGUF。
- Q8_0 GGUF。
- F32 VAE GGUF。

以本次实际探测为准。

优先使用已经验证过的工具链、模型缓存、驱动和物理环境。

未经机主授权，不得升级驱动、修改 BIOS UMA 配置、替换 System32 DLL、修改系统安全策略或重启主机。

禁止使用以下路径冒充 Native HIP 物理验收：

- CPU learned-compute fallback。
- Vulkan。
- DirectML。
- WSL。
- Linux。
- 远程 GPU。
- 其他 Radeon GPU。
- GFX 架构冒充。

允许 CPU 作为独立数值参考、控制逻辑及文件处理。

所有实际模型计算后端必须具有真实 Dispatch 证据。

---

# PART II — Previous Research Evidence & New Scientific Direction

## 3. 首先完整审阅 YR-PERF-1.1

必须读取固定 HEAD 中：

reports/windows_gfx1151_yr_perf_1_1/FINAL_REPORT_CN.md

reports/windows_gfx1151_yr_perf_1_1/REPRODUCTION_WINDOWS.md

reports/windows_gfx1151_yr_perf_1_1/W11_01_DEVICE_PROFILING_REPORT.md

reports/windows_gfx1151_yr_perf_1_1/W11_01_EVENT_CONTROL.json

reports/windows_gfx1151_yr_perf_1_1/W11_01_OPERATOR_SAMPLES.csv

reports/windows_gfx1151_yr_perf_1_1/W11_01_KERNEL_HOTSPOT_MATRIX.csv

reports/windows_gfx1151_yr_perf_1_1/W11_01_SEMANTIC_TOKEN_BREAKDOWN.csv

reports/windows_gfx1151_yr_perf_1_1/W11_01_NAR_VELOCITY_PROFILE.csv

reports/windows_gfx1151_yr_perf_1_1/W11_03_BF16_HEAD_QUALIFICATION.md

reports/windows_gfx1151_yr_perf_1_1/W11_05_NAR_ROOT_CAUSE_AND_CLOSURE_REPORT.md

reports/windows_gfx1151_yr_perf_1_1/W11_06_VAE_ROOT_CAUSE_CLOSURE_REPORT.md

reports/windows_gfx1151_yr_perf_1_1/W11_06_VAE_MINIMAL_REPRODUCER.json

reports/windows_gfx1151_yr_perf_1_1/W11_06_VAE_NUMERICAL_COMPARISON.json

reports/windows_gfx1151_yr_perf_1_1/W11_06_VAE_SCOPED_F32_CONTROL.json

reports/windows_gfx1151_yr_perf_1_1/W11_09_NATIVE_SONG_OBSERVATIONS.csv

research/windows_gfx1151/yr_perf_1_1/QUALIFICATION_GATE_LEDGER.json

research/windows_gfx1151/yr_perf_1_1/PATCH_MANIFEST.json

research/windows_gfx1151/yr_perf_1_1/ENGINEERING_PROMOTION_MANIFEST.json

同时审阅上一轮六项研究补丁。

不得将诊断补丁、性能回归补丁、精度实验补丁自动全部启用为默认运行配置。

## 4. 已取得的事实

### 4.1 完整音乐性能

最新 Q8_0 英文无诊断观察：

- 实际音频：74.8786667秒。
- 冷态 CLI E2E：113.2971254秒。
- RTF：1.513076。
- Realtime Speed：0.660905×。
- ABC Tokens：768。
- Semantic Tokens：1872。
- 双 EOS。
- 32步 Midpoint。
- 64次 Velocity Evaluation。
- 无截断。
- 48kHz Stereo。
- WAV 与对应历史基线逐字节一致。

无诊断样本的主要阶段：

- Semantic AR（含 Prefill）：51.5秒。
- NAR Solve：41.119秒。
- 其他阶段：约20.678秒。

以上属于实际观察值，不是已经通过因果验收的优化结果。

### 4.2 Semantic 真实热点

Q8_0：

- 1873次 Decode Graph Call。
- 阻塞 Graph Call 累计51.086秒。
- Logits 回传累计0.782秒。
- Probability/Sampling 累计0.144秒。
- 输入准备及上传约0.067秒。

真实 Semantic Head：

32769 × 2048。

真实 ABC Head：

151849 × 2048。

实际 Q8_0 Semantic Head 走 MMVQ。

已确认 Q8_0 权重采用32个 int8 与 F16 Scale 的 Block Format。

当前 MMVQ 使用 Q8_1 Activation Quantization、整数 SIMD Dot 和相应 Scale 处理。

必须根据固定 GGML 源码重新核查这些契约。

### 4.3 BF16 作者 Kernel 负结果

真实 Semantic Head：

- 原 GGML MMVF P50：0.73105ms。
- 作者适配版本 P50：1.3949ms。

该适配变体耗时约增加90.8%。

必须保留 REJECTED 判决。

不允许继续以该变体作为默认性能优化方案。

ABC Head 存在初步收益，但原始基线跨进程波动明显，因此稳定收益尚未建立。

### 4.4 NAR 已知热点

Q8_0：

- 64次阻塞计算累计38.490秒。
- Graph Build：59.948ms。
- Scheduler Reset/Allocation：81.857ms。
- Graph Build + Allocation：约0.142秒。

一次串行 eager Velocity 诊断：

- MMQ：114组，有效 Event 累加300.28152ms。
- Flash Attention：28组，142.10469ms。
- CONT：225组，42.41686ms。
- CONCAT：112组，24.27647ms。

这些是诊断采样中的串行 Event 数据，不是正常执行关键路径。

不得将其直接乘以64推算正式 NAR 耗时。

### 4.5 VAE 已知事实

固定525帧 Latent。

Core 512，Halo 16。

默认 Native HIP：

- PCM 最大绝对误差0.0118560791。
- 首个 PCM 分歧在983040帧。

默认精度的首个分歧算子：

第一个 ConvTranspose GEMM。

实际 Tensor：

- FP16 Weight：[2048, 12288]。
- Full-window FP32 Activation：[2048, 525]。
- Short-window FP32 Activation：[2048, 29]。

共同有效上下文319488个输出中，282176个存在差异。

单算子隔离重放可逐字节复现两种窗口各自的全图算子输出。

该单算子指定 FP32 Compute 后，共同上下文逐位一致。

但：

- 所有转置卷积局部 FP32：最终 PCM 最大差0.0081176758。
- 全局 BLAS FP32：最大差0.0003595920。
- Full-context Crop：该固定样本逐位一致。
- CPU Tiled/Untiled：该固定样本逐位一致。

原始严格门禁 YP-G14 和后继 YP11-G17 仍为 FAIL。

尚未定位具体 BLAS Solution、全部数值残差及可晋级的最终解决方案。

## 5. 本次必须停止或降低优先级的工作

停止：

- 已被证据拒绝的 BF16 Semantic Head 适配版本继续晋级。
- 直接照搬 Linux GEMV Patch。
- Fast TopK 专项攻坚。
- GPU Sampling 大规模重写。
- Logits 回传专项重构。
- NAR Graph Build/Allocation 大规模重构。
- 将 MIOPEN_FIND_MODE=2 直接用于当前 GGML VAE 路径。

除非新的可信测量证明这些方向存在显著、此前未被发现的性能空间，否则不得重新投入大量研发资源。

---

# PART III — Mandatory Scientific Contracts

## 6. 不允许改变完整音乐生成契约

正式同工作量性能比较必须保持：

- 相同模型 Revision。
- 相同 Tokenizer。
- 相同权重身份。
- 相同有效精度。
- 相同 ABC Planning。
- 相同 Semantic Generation 语义。
- 相同采样配置。
- 相同 Context Contract。
- 相同实际 Token Workload。
- 完整32步 Midpoint Solver。
- 每个完整 NAR Chunk 实际64次 Velocity Evaluation。
- 相同 NAR Noise 和 Conditioning。
- 相同 VAE 权重及变体。
- 48kHz Stereo 输出。

禁止：

- 将32步减少至16步。
- 更换低工作量 Solver 后冒充原契约加速。
- 减少模型层数。
- 缩减有效 Attention 范围。
- 改变词表语义。
- 跳过 ABC Planning。
- 提前截断音乐。
- 将异步提交耗时作为完整执行时间。
- 将新的低精度模型收益作为同精度 Kernel-only Speedup。
- 隐藏 Crash、OOM、截断和低质量样本。

自然音乐生成可以产生不同的合法采样轨迹，但必须记录差异。

固定工作量与自然生成的性能结果必须分开报告。

## 7. 研究优先级

建议研发资源分配：

- NAR Matrix & Attention：35%。
- Q8 Transformer Block：30%。
- VAE Numerical Closure：20%。
- Profiling & Hardware Roofline：10%。
- 集成和其他回归：5%。

根据真实测量结果允许调整。

每次调整必须写入 DECISIONS.md。

## 8. Stop-loss Protocol

本次不接受无止境的 Kernel 调参。

每一个优化候选都应按以下顺序执行：

1. 真实热点确认。
2. 原始实现源码审计。
3. 固定输入最小基准。
4. 建立性能上限。
5. 实现最小候选。
6. 数值正确性验收。
7. 算子性能验收。
8. 完整 Block/Graph 性能验收。
9. 完整模型性能验收。
10. 自然音乐生成验证。

建议每个无明确收益的方向，在完成两轮有不同根因假设的受控优化后进行 Stop-loss Review。

如果没有新的有效假设，不继续反复修改参数。

建议候选采用条件：

- 对实际热点具有稳定净收益。
- 不引入不可接受的 P95 回归。
- 不增加未经批准的数值误差。
- 不引入明显的资源生命周期问题。
- 具备可维护的 Dispatch Guard。

可以预登记例如5%的算子净收益作为进入下一层实验的初始筛选阈值，但正式阈值必须结合实际噪声、阶段贡献及独立审阅确定。

不能根据实验结果事后调整阈值使其通过。

证明已有 GGML 实现已经接近硬件上限，同样是有价值的科研结论。

---

# PART IV — W12-00: Evidence Freeze & Trustworthy GPU Profiling

## 9. 冻结历史证据

在任何源码修改前：

- 复核 YR-PERF-1.0 与1.1 原始证据清单。
- 重新校验历史203个冻结文件及其他适用证据。
- 锁定原始音频。
- 锁定原始二进制。
- 锁定模型。
- 锁定原始 Patch Manifest。
- 锁定实际工具链。
- 锁定 Profile。
- 锁定原始日志和历史失败。

本次所有输出写入独立目录。

禁止覆盖历史报告、日志、音频或构建产物。

最终再次验证历史证据完整性。

## 10. 修复 Graph Event 测量契约

审阅：

patches/yr_perf_1_1/0002-hip-graph-events.patch

当前实现主要在：

cuda_ctx->stream(cuda_ctx->device, 0)

记录 HIP Event。

已知：

- Q8_0 Semantic：1425/1873次 Event 小于宿主阻塞调用耗时的一半。
- BF16 Semantic：1363/1706次出现类似情况。

不能将差值直接解释为 GPU Idle、CPU Launch 或 Host Synchronization。

必须定位实际：

- Stream 拓扑。
- Stream 依赖。
- Graph Capture 边界。
- Graph Launch 所在 Stream。
- Graph Replay 完成语义。
- Backend Scheduler Synchronization。
- CPU Call Boundary。
- 数据回传边界。
- 实际 Device Completion。

首先从源码确认正常 Runtime 的完成语义。

不要为了计时而错误改变 Stream 依赖。

## 11. 建立 Profiling Control Suite

至少建立以下控制：

P0：单 Stream、单 Kernel。

P1：单 Stream、多 Kernel 顺序执行。

P2：两个 Stream 串行依赖。

P3：两个 Stream 独立并行执行。

P4：多 Stream 汇合。

P5：Graph Capture。

P6：Graph Replay。

P7：Graph + 数据回传。

P8：真实 GGML Block。

P9：真实 NAR Velocity Graph。

每个控制必须具有已知工作量和真实 GPU 完成证据。

独立对照：

- Host monotonic wall clock。
- HIP Event。
- Stream Completion。
- Device Synchronization Control。
- 实际可用的 ETW 或其他官方 GPU Trace。

WPR GPU.Light.File 曾返回0xc5585011。

先调查该错误的具体原因和适用环境。

未经授权不修改系统级诊断权限。

如果 Windows 无法取得完整 GPU Trace，应建立经过验证的替代测量方案。

允许采用全设备同步对照，但只能用于隔离测量，必须准确披露它改变正常执行边界的事实。

## 12. 测量资格分类

分别签发：

- OPERATOR_TIMING_QUALIFIED。
- BLOCK_WALL_TIMING_QUALIFIED。
- MULTI_STREAM_TIMING_QUALIFIED。
- GRAPH_REPLAY_TIMING_QUALIFIED。
- DEVICE_CRITICAL_PATH_QUALIFIED。

不得要求所有工具一定可用。

如果完整设备关键路径仍无法建立，可以继续依赖已经验证的固定输入阻塞计时开展 A/B Test。

但不得根据不可信 Event 数据进行精确性能归因。

本任务不能成为无限期的 Profiling 基础设施开发。

交付：

W12_00_BASELINE_FREEZE_MANIFEST.json

W12_00_PROFILING_CONTROL_SUITE/

W12_00_MULTI_STREAM_TIMING_CONTRACT.json

W12_00_GRAPH_TIMING_RED_GREEN.json

W12_00_INSTRUMENTATION_OVERHEAD.csv

W12_00_PROFILING_QUALIFICATION_REPORT.md

---

# PART V — W12-01: gfx1151 Hardware Roofline & Performance Feasibility

## 13. 核心问题

在开始新的 Kernel 开发前，必须回答：

**当前 GGML Q8_0 Transformer Decode 距离 gfx1151 的实际硬件性能上限究竟还有多少空间？**

不能继续用理论标称带宽推断实际可实现速度。

## 14. 实际硬件带宽

在当前8060S上测量：

- Device Buffer Read。
- Device Buffer Write。
- Device Buffer Copy。
- Read/Modify/Write。
- Streaming Access。
- Random/Strided Access。
- Cache-resident Workload。
- Large Weight-like Workload。
- CPU/GPU 并发内存访问。
- 不同可用 UMA 内存压力。

测试数据规模需要覆盖：

- Cache 内。
- Cache 外。
- 真实单层权重大小。
- 多层权重。
- 接近完整模型权重访问规模。

记录：

- 工作集大小。
- 实际访问字节数。
- GPU 时钟及功耗状态。
- CPU 背景负载。
- 实际 P50/P95。
- 重复次数。
- 计时边界。
- 是否存在 Cache Reuse。

不要将 Cache-resident Benchmark 的逻辑带宽误称为 DRAM 带宽。

如无法取得真实硬件流量 Counter，分别报告逻辑读写带宽和独立 Streaming Bandwidth。

## 15. 实际矩阵计算能力

构建 gfx1151 Native HIP Compute Microbenchmark。

测量实际支持的：

- FP32。
- FP16。
- BF16。
- INT8。
- 适用的混合精度矩阵计算。

重点调查：

- Wave32/Wave64。
- SIMD Dot。
- WMMA 或实际可用矩阵指令。
- GGML 对应架构 Dispatch。
- 实际 Code Object。
- Register Pressure。
- LDS。
- Occupancy。
- 向量化访存。

不得假设 RDNA 3.5 支持某种特定 CDNA 指令。

所有指令及 Kernel 能力必须来自真实架构资料、编译结果、反汇编或等价物理证据。

## 16. Transformer Weight Traffic Model

从实际 BF16/Q8_0 GGUF 和计算图提取：

- 每层 Q/K/V/O Weight Bytes。
- Gate/Up/Down Weight Bytes。
- Norm Parameters。
- 实际 LM Head Slice。
- Activation Traffic。
- Q8_1 Quantization Traffic。
- KV Cache Traffic。
- 临时 Layout Conversion。
- 实际重复权重读取。

建立：

Bytes per Decode Token。

FLOPs/Operations per Decode Token。

Arithmetic Intensity。

不要直接将整个 GGUF 文件大小当作每 Token 实际读取量。

需要考虑：

- AR 实际激活的权重。
- 分相词表。
- 量化 Block Metadata。
- F32 Tensor。
- Cache Reuse。
- 实际 Fusion。
- Weight View。

## 17. NAR Roofline

对于实际 NAR 热点 GEMM：

记录：

- M/N/K。
- Batch。
- dtype。
- Weight Layout。
- Activation Layout。
- Quantization。
- FLOPs。
- Packed Weight Bytes。
- Activation Bytes。
- Output Bytes。
- Workspace Bytes。
- 实际 GEMM Route。

计算：

- Arithmetic Intensity。
- Effective Compute Throughput。
- Logical Memory Throughput。
- 相对于实测矩阵计算上限的效率。

区分：

- Memory-bound。
- Compute-bound。
- Launch-bound。
- Layout-bound。
- Synchronization-bound。
- Mixed。

## 18. Realtime Feasibility

使用同一实际工作量：

Semantic AR：51.5s。

NAR：41.119s。

其他：20.678s。

目标音乐：74.8787s。

建立：

T = 51.5/S_semantic + 41.119/S_nar + 20.678/S_other。

分别分析：

- 当前实测。
- 现有 Kernel 可达到的效率。
- 合理可优化上限。
- 理想理论上限。
- 可能无法通过同精度 Kernel 优化达到的目标。

必须给出：

- G1：1×实时的可行性。
- G2：2×实时的可行性。
- G3：3×实时的可行性。

如果 G2/G3 需要突破实际硬件上限或改变模型工作量，应明确说明。

新的模型压缩、量化精度、Solver 或模型结构属于独立研究，不得偷偷纳入本次同契约性能结论。

交付：

W12_01_HARDWARE_BANDWIDTH_MATRIX.csv

W12_01_NATIVE_COMPUTE_MICROBENCH.csv

W12_01_TRANSFORMER_WEIGHT_TRAFFIC.json

W12_01_NAR_OPERATOR_ROOFLINE.csv

W12_01_HARDWARE_ROOFLINE.json

W12_01_REALTIME_FEASIBILITY_REPORT.md

---

# PART VI — W12-02: Real Transformer Block Benchmark Foundation

## 19. 建立完整 Transformer Block Benchmark

本次将主要研究单元从 LM Head 提升到完整 Transformer Block。

首先读取 YuE2 实际模型结构及固定 GGML 源码。

提取：

- 实际 Transformer Layer Count。
- Hidden Size。
- Attention Heads。
- KV Heads。
- Head Dimension。
- FFN Dimension。
- 实际 RMSNorm。
- Q/K/V Projection。
- RoPE。
- KV Cache Update。
- Flash Attention。
- O Projection。
- Residual。
- Gate/Up Projection。
- GLU/SwiGLU。
- Down Projection。

以实际执行图为准，不使用未经核查的模型结构假设。

## 20. 真实 Activation Fixture

从已验证的 A0/A1 完整模型中捕获代表性输入：

- Layer Input。
- Normalized Activation。
- Q/K/V Input。
- FFN Input。
- Quantized Activation。
- KV State。
- Position。
- Attention Mask。
- Residual。
- 实际 Tensor Layout。

至少覆盖：

- 前部 Layer。
- 中部 Layer。
- 后部 Layer。
- 短 Context。
- 中 Context。
- 长 Context。
- ABC Decode。
- Semantic Decode。

真实权重和大型 Activation 保存在授权本地证据目录。

公开仓仅提交：

- 合成 Fixture 生成方法。
- Hash。
- Shape。
- 数据类型。
- 数值统计。
- 复现脚本。

不得将模型权重或受限用户输入直接提交公共仓。

## 21. Benchmark 层次

建立五层基准：

L0：单个 Projection。

L1：QKV 或 FFN 子图。

L2：完整 Transformer Block。

L3：固定 Prefix 的完整模型 Decode。

L4：自然结束完整歌曲。

每层都需要固定输入、相同工作量和实际 GPU 执行证据。

禁止仅凭 L0 加速推断 L4 加速。

## 22. 数值参考

建立：

- 独立 CPU FP64/FP32 数值参考。
- 原生 GGML BF16 Reference。
- 原生 GGML Q8_0 Reference。
- 独立 Q8_0/Q8_1 Block Arithmetic Reference。

区分：

1. 同一量化权重的 Kernel 正确性。
2. 量化模型相对于 BF16 的差异。

冻结以下容差及统计方法：

- Absolute Error。
- Relative Error。
- RMSE。
- Max ULP，适用时。
- Logit Difference。
- TopK/Tie Contract。
- Probability Distribution。
- KV State Consistency。

所有门禁需在正式候选验证前冻结。

## 23. GGML Fusion Source Audit

逐项识别当前 GGML 已经实现的 Fusion。

特别审阅：

- Norm Fusion。
- QKV 相关 Fusion。
- MatVec Fusion。
- Activation Quantization。
- Gate/Up/GLU。
- Residual Fusion。
- CONT 的实际复制或 View 语义。
- SET_ROWS/KV。
- Attention 相关 Layout。

必须区分：

- 已有实现。
- 实际命中实现。
- 适用但未命中。
- 根本不适用。
- 可以改进。

避免重新实现已经存在的功能。

交付：

W12_02_TRANSFORMER_EXECUTION_GRAPH.json

W12_02_REAL_ACTIVATION_FIXTURE_MANIFEST.json

W12_02_BLOCK_BENCHMARK/

W12_02_BLOCK_BASELINE.csv

W12_02_EXISTING_FUSION_AUDIT.md

W12_02_NUMERICAL_CONTRACT.json

---

# PART VII — W12-03: gfx1151 Q8 Native Transformer Optimization

## 24. Q8_0 为主要性能突破路线

在保持原始 Q8_0 权重语义的前提下，优化真实 Transformer Block。

BF16 作为独立高精度路线及参考继续保留。

不要求 BF16 和 Q8_0 取得相同加速倍数。

## 25. Q8_1 Activation Quantization Reuse

首先分析同一 Activation 是否被多个 Projection 重复量化。

例如：

- Q/K/V 是否共享同一输入。
- Gate/Up 是否共享同一输入。
- 量化后的 Q8_1 Buffer 是否可以安全复用。

必须核查：

- 原 GGML 是否已经共享。
- 输入 Tensor 是否真实相同。
- Quantization Block Layout。
- Scale。
- Block Sum，如实际契约需要。
- Rounding。
- Saturation。
- Stride。
- Device。
- Stream。
- Buffer Lifetime。

如果确实存在重复量化：

实现可控的 Activation Quantization Reuse。

缓存键必须包含足以证明 Activation 身份及生命周期的必要信息。

禁止仅用 Tensor Pointer 作为跨请求缓存身份。

需要防止：

- Pointer Reuse。
- Stale Quantized Activation。
- 跨 Layer 污染。
- 跨 Job 污染。
- 动态 Shape。
- Cancellation。
- Graph Replay 复用错误。

本优化优先要求同输入产生相同 Q8_1 表示。

不能改变实际量化舍入语义换取性能。

## 26. QKV Projection Fusion

研究实际 Q/K/V 计算图。

如果当前多个 Projection 使用同一输入，且存在明确访存或调度开销，研究：

- Shared Quantized Activation。
- Fused Multi-output MatVec。
- 合理的权重 Packing。
- Multi-projection Dispatch。

不要改变：

- Q/K/V Tensor 顺序。
- GQA 语义。
- Attention Head Layout。
- RoPE。
- KV Cache 写入。

Packing 需要记录：

- 启动成本。
- 额外内存。
- 长期驻留成本。
- 新权重布局身份。
- 与原模型的映射关系。

不得隐瞒权重重排产生的内存和首次启动开销。

## 27. Gate/Up/FFN Fusion

针对实际 FFN 工作负载，研究：

- Gate/Up Shared Activation。
- Quantized Input Reuse。
- 合法的 Gate/Up Fusion。
- GLU/SwiGLU 融合。
- 减少中间 Activation Buffer。
- 减少不必要的写回和读取。

必须保留实际激活函数语义及浮点计算契约。

如果现有 GGML 已经实现相同 Fusion，则优先寻找：

- 未命中的 Guard。
- gfx1151 特定配置问题。
- Shape-specific Dispatch。
- 权重布局问题。

不要重复造轮子。

## 28. Q8 MatVec Native Tuning

审阅实际 MMVQ Kernel。

重点分析：

- Warp/Wave Mapping。
- 每 Wave 处理的 Row 数。
- Packed Weight Load。
- 向量化程度。
- Scale Reuse。
- Q8_1 Activation Layout。
- 整数 Dot。
- LDS。
- Register Usage。
- Occupancy。
- Global Memory Read。
- Tail Handling。
- 实际 Cache 行为。

根据 W12-01 Roofline 优先调优真实热点 Shape。

不需要对所有理论矩阵形状做穷举。

选取实际高频：

- Q Projection。
- K/V Projection。
- O Projection。
- Gate/Up Projection。
- Down Projection。

真实 Semantic Head 仅在有证据表明仍有显著空间时继续研究。

不得将已表现较好的原生 MMVQ 无条件替换为新的通用 Kernel。

## 29. CONT/Layout 优化

分析上一轮一次 Semantic Decode 观测到的168个 CONT Group。

必须确认哪些 CONT：

- 实际发生完整数据复制。
- 只创建连续视图。
- 属于 Fusion Group。
- 属于算子必需的 Layout。
- 可以通过生产者直接生成目标 Layout 消除。

只对真实有成本的 Layout Conversion 进行优化。

建立每个候选：

- Input Stride。
- Output Stride。
- Aliasing。
- Lifetime。
- Alignment。
- Semantic Equivalence。

不得通过错误使用 View 或修改 Stride 获得表面速度。

## 30. KV Cache & Attention

研究：

- 实际 KV Cache Layout。
- SET_ROWS 的真实成本。
- RoPE 后的 Layout。
- Flash Attention 的真实 Decode Shape。
- Context Length 增长。
- KV Cache Read Traffic。
- GQA。

优先寻找可安全消除的实际复制、布局转换或错误 Dispatch。

不改变 Attention 的有效上下文。

不采用未经质量验证的 KV 低精度压缩。

## 31. Transformer Ablation

| Arm | 配置 |
|---|---|
| T0 | 原生 GGML Q8 Transformer |
| T1 | Activation Quantization Reuse |
| T2 | QKV Optimization |
| T3 | Gate/Up/FFN Optimization |
| T4 | Native Q8 MatVec Tuning |
| T5 | Layout Optimization |
| T6 | KV/Attention Optimization |
| T7 | 最优合格组合 |

每个 Arm 应保持独立开关及可回退路径。

只有对应优化假设确实成立，才实施候选。

不要求所有 Arm 都有新 Patch。

允许：

ALREADY_OPTIMAL

ALREADY_IMPLEMENTED

NOT_APPLICABLE

NO_MEASURABLE_BENEFIT

REJECTED_BY_CORRECTNESS

REJECTED_BY_PERFORMANCE

BLOCKED

## 32. Transformer Promotion Gate

每个候选必须通过：

- 固定输入算子正确性。
- 实际量化格式正确性。
- Guard Negative Control。
- 完整 Block 数值。
- 完整 Block 性能。
- 固定 Prefix。
- Teacher-forced Logits。
- KV Integrity。
- 长 Context。
- 多请求隔离。
- 实际 GPU Dispatch。

必须记录：

- Baseline P50/P95。
- Candidate P50/P95。
- Speedup。
- 配对不确定性。
- 有效带宽。
- Kernel/Dispatch 数量。
- 实际内存。
- Numerical Difference。

建议主要微基准：

20次 Warmup、100次有效计时、至少3个独立进程。

正式比较使用随机或平衡执行顺序。

不要把同一进程中的数百次重复当作数百个独立物理实验。

置信区间应考虑进程内相关性。

若候选只在单算子获得加速，但完整 Block 无收益，不得晋级为默认配置。

交付：

W12_03_Q8_QUANTIZATION_REUSE_PATCHES/

W12_03_TRANSFORMER_NATIVE_KERNEL_PATCHES/

W12_03_FUSION_GUARD_MATRIX.json

W12_03_OPERATOR_NUMERICAL_PARITY.json

W12_03_BLOCK_NUMERICAL_PARITY.json

W12_03_TRANSFORMER_ABLATION.csv

W12_03_TEACHER_FORCED_PREFIX_RESULTS.json

W12_03_KV_LIFECYCLE_REGRESSION.json

W12_03_TRANSFORMER_OPTIMIZATION_REPORT.md

---

# PART VIII — W12-04: NAR MMQ / BLAS Matrix Backend Acceleration

## 33. NAR 独立研究基础

上一轮已经确认：

Q8_0 NAR 主要使用 MMQ。

BF16 NAR 主要使用 BLAS。

自然生成样本长度分别为1872和1705，因此不能将两者耗时直接用于量化 Kernel 性能比较。

本次必须建立相同固定工作量的 NAR Benchmark。

## 34. 固定 NAR Fixture

从真实完整歌曲保存：

- Semantic Tokens。
- Conditioning。
- Noise。
- Initial State。
- Time Schedule。
- Midpoint Solver 参数。
- Weight Identity。
- Tensor Layout。
- Runtime Precision。
- Actual Model Graph。

优先以 A1-en 1872对应的真实 NAR 工作量为锚点。

同时建立 BF16 对应固定输入。

同一精度内部使用完全相同的 Fixture 比较。

跨精度比较只能作为独立研究，不计入 Kernel-only Speedup。

## 35. NAR GEMM Shape Inventory

提取所有实际热点矩阵计算的：

- M。
- N。
- K。
- Batch。
- Weight Type。
- Activation Type。
- Output Type。
- Accumulation Type。
- Stride。
- Transpose。
- Actual Route。
- Fusion。
- Workspace。
- 调用频次。

按每次 Velocity Evaluation 的真实调用频次及测量成本排序。

优先优化能够覆盖主要矩阵计算时间的高频 Shape。

## 36. MMQ vs BLAS Backend Selection

研究当前 GGML 量化大矩阵路径。

重点回答：

- 当前 MMQ 是如何选择的？
- Shape-specific Threshold 是什么？
- gfx1151 是否采用最合适的 Tile？
- 是否命中矩阵计算专用指令？
- 当前 Batch/Sequence Length 是否适合 MMQ？
- BLAS 是否存在更优候选？
- 切换 BLAS 是否需要 Dequantization？
- 权重转换成本和额外内存是否抵消收益？

建立适用实验臂：

M0：原始 GGML MMQ。

M1：Native gfx1151 MMQ Tuning。

M2：合法的其他 GGML Matrix Kernel。

M3：适用的 BLAS Reference。

M4：经过验证的 Prepacked Weight Route。

M5：Shape-aware Matrix Backend Selection。

M6：最优合格组合。

BLAS 候选只有在真实 Windows Runtime 中可用，并具有实际函数 Dispatch 证据时才执行。

不得根据 DLL 已加载推断 BLAS 已参与计算。

## 37. Matrix Kernel Tuning

基于实际架构支持研究：

- Tile M/N/K。
- Wave Mapping。
- Vectorized Load。
- LDS Reuse。
- Register Pressure。
- Split-K。
- 合法的矩阵专用指令。
- Activation Layout。
- Weight Layout。
- Epilogue Fusion。

必须检查：

- 实际 Code Object。
- 数值累积。
- Edge Tile。
- Non-aligned Dimension。
- Workspace。
- Tail。
- 不同 Sequence Length。

不允许默认所有 gfx1151 Shape 使用同一最优 Kernel。

## 38. Prepacked Weight Research

如果 NAR 64次 Velocity Evaluation 反复使用同一权重，允许探索经过验证的 Prepacked Weight Representation。

必须保持：

- 原始权重语义。
- 明确精度。
- 权重映射正确。
- 生命周期正确。
- Job Isolation。
- 实际峰值内存。

分别报告：

- Packing Time。
- Cold Start。
- Warm Execution。
- Additional Resident Bytes。
- 每次 Velocity Evaluation 节省。
- 盈亏平衡请求数量。

如果将完整 Q8 权重预展开为 BF16：

必须作为独立的权重表示实验。

不得称为原生 Q8 Kernel 加速。

必须计入额外内存及带宽。

## 39. Matrix Qualification

针对实际权重及 Activation：

- 独立高精度参考。
- 原始 GGML Reference。
- 候选数值结果。
- 实际 GPU Dispatch。
- 固定 Shape 计时。
- 真实 Workspace。
- 峰值内存。
- 跨长度稳定性。

不得使用合成小矩阵的加速结果替代真实 NAR Shape 结果。

交付：

W12_04_NAR_MATRIX_SHAPE_INVENTORY.json

W12_04_MMQ_BLAS_SOURCE_AUDIT.md

W12_04_MATRIX_BACKEND_ABLATION.csv

W12_04_MATRIX_NATIVE_TUNING_PATCHES/

W12_04_MATRIX_NUMERICAL_PARITY.json

W12_04_PREPACK_COST_MODEL.json

W12_04_MATRIX_BACKEND_SELECTION.md

---

# PART IX — W12-05: NAR Flash Attention & Tensor Layout Optimization

## 40. 实际 NAR Attention

上一轮单次串行 Velocity 诊断中：

Q8_0 的28组 Flash Attention 有效 Event 累计约142.1ms。

这是值得进一步研究的实际热点。

首先提取真实：

- Sequence Length。
- Attention Heads。
- KV Heads。
- Head Dimension。
- Mask Type。
- Causal/Non-causal。
- Padding。
- Tensor Layout。
- Precision。
- 当前 Kernel。
- 当前 Tile。
- Workspace。

不要将 AR Decode Attention 的最佳策略直接套用于 NAR。

## 41. Attention Backend Ablation

比较实际可用的：

F0：原生 GGML Flash Attention。

F1：针对 gfx1151 调整的 Flash Attention。

F2：可用的原生非 Flash Attention。

F3：适用的其他矩阵计算路径。

F4：最优合格方案。

每个候选保持：

- 相同 Q/K/V。
- 相同 Mask。
- 相同有效 Context。
- 相同 Attention Scale。
- 相同数学语义。

不允许通过减少 Attention 计算范围换取同工作量速度。

数值验证：

- 独立 Attention Reference。
- Max/RMS Error。
- Mask Correctness。
- Padding Correctness。
- NaN/Inf。
- Tail Sequence。
- 非整齐长度。

## 42. Layout Conversion

针对真实 NAR 图中的：

- CONT。
- CONCAT。
- CPY。
- Transpose。
- Reshape。
- Layout Materialization。

确定：

- 哪些发生真实数据移动。
- 哪些仅涉及 Metadata。
- 哪些由当前 Kernel Layout 限制导致。
- 哪些可由 Producer 或 Consumer Fusion 消除。

优先研究：

- Producer-native Layout。
- Consumer-native Layout。
- 直接生成目标格式。
- 减少中间大 Tensor。
- 保持权重和 Activation 驻留。

不允许破坏 Tensor Aliasing 或 Buffer Lifetime。

## 43. NAR 子图级优化

建立：

- Matrix-only Benchmark。
- Attention-only Benchmark。
- Projection + Attention Subgraph。
- FFN Subgraph。
- 完整 Velocity Graph。

证明单个算子优化在真实 Velocity Graph 中仍有净收益。

如果优化仅减少算子计时，却导致更多 Layout 转换、Workspace 或同步，则拒绝晋级。

交付：

W12_05_NAR_ATTENTION_SHAPES.json

W12_05_ATTENTION_ABLATION.csv

W12_05_ATTENTION_NUMERICAL_PARITY.json

W12_05_LAYOUT_TRAFFIC_ANALYSIS.csv

W12_05_NATIVE_ATTENTION_LAYOUT_PATCHES/

W12_05_VELOCITY_SUBGRAPH_REPORT.md

---

# PART X — W12-06: Full 32-step NAR Numerical & Performance Qualification

## 44. 单 Velocity 不代表完整 Solver

对所有已经合格的 Matrix/Attention 候选，必须进一步执行完整32步 Midpoint Solver。

每个完整 Chunk 必须真实完成：

32 Midpoint Steps。

64 Velocity Evaluations。

不允许通过仅执行一次 Velocity 来推断整个 NAR 的数值稳定性及最终质量。

## 45. 逐步 Numerical Replay

冻结原始：

- Initial Noise。
- Conditioning。
- Semantic Tokens。
- Step Schedule。

保存原始 Solver 的逐步 Reference：

- x_t。
- First Velocity。
- Midpoint State。
- Second Velocity。
- Updated State。
- Final Latent。

候选与原始路径逐步对照：

- Actual Evaluation Count。
- Max Abs Error。
- RMSE。
- Relative Error。
- State Norm。
- Error Growth。
- First Divergence。
- NaN/Inf。
- 最终 Latent Difference。

需要区分：

- 单算子合法舍入误差。
- 跨64次计算的误差累积。
- Solver State 污染。
- 不正确的缓存复用。
- 精度改变。
- 实际数值缺陷。

## 46. NAR Full-workload Ablation

| Arm | 配置 |
|---|---|
| N0 | 原生 NAR |
| N1 | 合格 Matrix Optimization |
| N2 | 合格 Attention Optimization |
| N3 | 合格 Layout Optimization |
| N4 | Matrix + Attention |
| N5 | Matrix + Layout |
| N6 | 最优合格组合 |

优先测量真实固定输入。

全部执行32步。

保留所有64次求值记录。

对于多 Chunk 工作负载，记录每个 Chunk 的工作量和完整累计。

## 47. 长工作量覆盖

至少覆盖对应：

- 30秒级。
- 60秒级。
- 120秒级。
- 180秒级。
- 300秒级。

以实际模型 frame rate、Shape 和 Chunking 机制构造。

这些是固定工作量测试，不代表已经建立精确时长控制能力。

必须记录：

- Chunk Count。
- Actual Velocity Evaluations。
- NAR Time。
- Peak Memory。
- Matrix Backend。
- Attention Backend。
- Graph Rebuild。
- 数值误差。
- OOM。
- 资源释放。

## 48. NAR 性能目标

历史参考：

41.119秒或已锁定的新同环境基线。

期望：

- 首要争取约1.5×以上的固定工作量收益。
- 进一步争取2×收益。
- 只有实际 Roofline 支持时探索更高目标。

这些是研发目标，不是强行通过的门禁。

真实收益以重新建立的同环境、同工作量配对基准为准。

Deliverables：

W12_06_NAR_FROZEN_FIXTURE_MANIFEST.json

W12_06_NAR_STEPWISE_PARITY.json

W12_06_64_VELOCITY_RECEIPTS.jsonl

W12_06_NAR_FULL_WORKLOAD_ABLATION.csv

W12_06_NAR_LONG_CONTEXT_MATRIX.csv

W12_06_NAR_OPTIMIZATION_VERDICT.md

---

# PART XI — W12-07: Deterministic VAE Root-cause Closure

## 49. VAE 是强制正确性 P0

不能因为 VAE 仅占少量端到端耗时，就忽略其数值缺陷。

本任务需要区分三个独立资格：

1. 原始跨窗口严格逐位等价。
2. 新的确定性分块解码方案。
3. 独立的 Full-context Safe Decode。

三者不允许互相替代门禁。

## 50. 原始 RED 复验

使用历史固定525帧 Latent。

核查实际：

- Latent SHA256。
- VAE Weight SHA256。
- Runtime F16 Weight Conversion。
- Tile Core 512。
- Halo 16。
- 原始整窗和分窗输出。
- 原始 Compute Policy。
- 实际 BLAS Route。

必须保留历史严格 FAIL。

先复验：

V0：原始默认路径。

V1：历史全局 FP32。

V2：历史局部转置卷积 FP32。

V3：Full-context Crop Control。

禁止覆盖历史 RED 或重新定义其比较对象。

## 51. Iterative First-divergence Closure

上一轮已经定位第一个 ConvTranspose GEMM。

本次必须继续完整执行迭代根因分析：

1. 对齐共同有效上下文。
2. 定位当前首个分歧算子。
3. 捕获真实输入和权重。
4. 独立重放原始 Full/Short Shape。
5. 确认实际 Kernel/BLAS Route。
6. 验证 Compute Precision。
7. 验证是否由上下文差异导致。
8. 实施最小修复。
9. 重新运行完整 VAE。
10. 定位修复后的下一处分歧。
11. 重复直到获得严格结果或充分解释剩余差异。

不允许只修复第一个算子后就宣布 VAE Root Cause Closed。

必须建立 Divergence Ledger：

- Layer。
- Operator。
- Tensor Shape。
- First Different Element。
- Input Parity。
- Context Parity。
- Actual Backend。
- Actual Compute Precision。
- Candidate Fix。
- Residual Error。
- Status。

## 52. BLAS Shape-dependent Arithmetic RCA

针对真实首个 ConvTranspose GEMM：

FP16 Weight：[2048, 12288]。

FP32 Activation：

[2048, 525]。

[2048, 29]。

研究实际：

- hipBLAS/rocBLAS Route。
- GEMM Algorithm。
- Solution Selection，如实际可获取。
- Compute Type。
- FP16/FP32 转换。
- Tensor Layout。
- Accumulation Order。
- K Reduction。
- Workspace。
- Shape-dependent Kernel Selection。

建立独立 FP64/FP32 Reference。

必须区分：

- 两个窗口之间逐位不相同。
- 某个窗口偏离独立高精度 Reference。
- 合法浮点计算顺序差异。
- 不符合底层算子计算契约的真实缺陷。

不能仅因为浮点输出不逐位相等，就认定 rocBLAS 存在 Bug。

如果确认为库实现问题：

需要可独立复现的输入、明确计算契约、最小 Reproducer 和实际误差证据。

## 53. 研究三条确定性分块路线

### D1 — Shape-stable Arithmetic

尝试让相同有效上下文的算子采用一致的计算路径。

研究：

- 固定 MatMul Tile。
- Shape-independent Reduction。
- 一致的 Accumulation Order。
- 可确定的 Backend Dispatch。
- 必要时使用局部稳定 Kernel。

必须验证实际计算路径相同，而非仅设置相同 dtype。

### D2 — Canonical Tile Shape

研究将最后一个短窗口转换为预先定义的 Canonical Shape。

重点：

- Shape Padding。
- 对齐后的实际有效区。
- Context Halo。
- Crop。
- Boundary Mask。
- 每层卷积 Padding。
- Bias。
- 非线性激活。
- 感受野。

特别注意：

不能假设在输入末尾添加零 Padding 就一定与原始模型语义等价。

Bias、激活和多层卷积可能使填充区域变成非零并影响有效输出。

必须通过逐层有效区域对照证明语义等价。

如果需要在层间重新施加边界约束，必须证明这一行为符合原始卷积数学语义。

Canonical Tile 自身可重复性与其相对于原始 Untiled Reference 的等价性必须分别验证。

禁止通过修改两边参考使它们使用同一个新实现，然后宣称原严格门禁已经通过。

### D3 — VAE-local Precision Policy

研究覆盖全部实际分歧算子的局部精度策略。

不能只限定于转置卷积。

根据实际 Divergence Ledger 选择：

- 普通 Conv1D GEMM。
- ConvTranspose GEMM。
- Snake。
- Layout。
- col2im_1d。
- 其他确认相关的算子。

优先使用作用域明确的 VAE-local Policy。

不得未经验证使用全局 BLAS FP32 作为最终默认设置。

必须证明该策略不会影响 AR/NAR 的计算精度及性能。

## 54. Deterministic col2im & Other Reductions

如果后续首个分歧出现在 col2im_1d 或其他 Reduction：

检查：

- 并行 Scatter/Add。
- 原子操作，如实际存在。
- Reduction Order。
- Write Overlap。
- Kernel Determinism。
- 不同 Shape 的线程映射。

不要预设当前实现一定使用不确定的 Atomic Add。

以实际源码及执行证据为准。

同 Shape 重复运行和跨 Shape 等价必须分别验证。

## 55. 严格门禁处理

定义三个比较对象：

S1：原始同实现 Tiled vs Untiled 严格逐位等价。

S2：新确定性实现重复运行的逐位一致。

S3：新实现相对于独立高精度参考的音频数值正确性。

必须分别报告。

若 S2 通过而 S1 未通过：

原始严格门禁仍为 FAIL。

若新算法改变了算术执行顺序，但实际误差更小：

可以提出经过独立审阅的新数值契约。

必须：

- 有独立参考。
- 有源码级原因。
- 预先登记阈值。
- 独立批准。
- 覆盖局部接缝。
- 覆盖完整音频。
- 覆盖真实音乐。
- 包含适用的听感验证。

禁止在看到残差后，选择刚好能够覆盖残差的阈值并自审通过。

## 56. VAE Regression Matrix

至少覆盖以下 Latent Frame 数：

25。

511。

512。

513。

525。

1023。

1024。

1025。

以及多 Tile 长工作量。

必须覆盖：

- 单 Tile。
- Tile Boundary。
- 极短最后 Tile。
- 接近完整最后 Tile。
- 多 Tile。
- 真实音乐 Latent。
- 固定合成 Latent。
- 不同幅度和能量范围。

记录：

- Exact PCM Equality。
- Max Abs Error。
- RMSE。
- Local Seam Error。
- SNR。
- Spectral Difference。
- Sample Count。
- Channel Order。
- NaN/Inf。
- Clipping。
- Unexpected Silence。
- Runtime。
- Peak Memory。

局部误差必须单独报告。

不得使用全局平均误差掩盖局部 Tile Seam。

交付：

W12_07_VAE_DIVERGENCE_LEDGER.jsonl

W12_07_VAE_ITERATIVE_RCA.md

W12_07_BLAS_SHAPE_MINIMAL_REPRODUCERS/

W12_07_DETERMINISTIC_TILE_PATCHES/

W12_07_VAE_PRECISION_POLICY_PATCHES/

W12_07_VAE_NUMERICAL_REGRESSION.csv

W12_07_VAE_STRICT_GATE_ADJUDICATION.json

W12_07_VAE_ROOT_CAUSE_CLOSURE_REPORT.md

---

# PART XII — W12-08: Native HIP Full-context Safe Decode Qualification

## 57. 科学研究与稳定工程分离

本次必须建立一条与确定性 Tiling 研究相互独立的安全工程路线。

原因：

8060S 主机具有较大的 UMA 内存，而当前 VAE 在完整歌曲中的耗时贡献相对较小。

如果 Full-context Native HIP 解码具有可靠数值行为，并能满足长音乐的实际内存约束，可以成为未来产品的安全候选路径。

不必等待全部跨 Shape 严格等价问题解决后，才研究稳定工程解码方案。

但：

**Full-context Safe Decode PASS 不等于 Tiled/Untiled Strict Equality PASS。**

## 58. Full-context 实现审阅

必须确认实际路径：

- 不进行分块。
- 实际完整 Latent 输入。
- 实际 VAE Model。
- Native HIP。
- 无 learned-compute CPU fallback。
- 明确 Tensor Layout。
- 明确输出长度。
- 明确内存生命周期。

不能把 Full-context Crop Control 直接作为生产实现。

必须建立真正一次完整解码的安全路径。

## 59. 独立正确性

Full-context 路径必须与：

- 独立高精度参考。
- 现有经过验证的整窗实现。
- 适用的 CPU Independent Reference。

进行独立比较。

不能只将 Full-context 与同一个 Full-context 的自身输出比较后签发正确性 GO。

如果 CPU 与 GPU 之间存在预期浮点误差，使用预登记的独立数值契约。

## 60. Long Audio Qualification

至少覆盖：

- 30秒级。
- 60秒级。
- 120秒级。
- 180秒级。
- 300秒级。

使用实际对应 Latent Shape。

每个长度记录：

- Actual Output Duration。
- VAE E2E。
- GPU Allocation。
- UMA Working Set。
- Peak Memory。
- System Available Memory。
- OOM。
- Repeated Decode。
- PCM Validity。
- Numerical Evidence。
- Output Hash。

不得仅根据128GB系统内存就假设任意长度都可完整解码。

必须实际确认 GPU 可分配内存及应用安全余量。

## 61. Memory Admission Policy

建立清晰的解码策略：

- FULL_CONTEXT。
- QUALIFIED_TILED。
- UNSUPPORTED_WORKLOAD。

根据实际资源需求和已验收范围做预先准入。

如果 Full-context 无法安全处理某一长度，并且 Tiled 尚未取得相应资格：

应明确拒绝或提示超出当前支持范围。

禁止静默切换到未验证的 Tiled、CPU 或其他后端。

Full-context 路径必须证明：

- 连续请求稳定。
- 失败后资源释放。
- 不损坏其他任务。
- 不污染后续输出。

## 62. Safe Decode Qualification

允许独立判决：

VAE_FULL_CONTEXT_SAFE_DECODE_GO

VAE_FULL_CONTEXT_LONG_AUDIO_PARTIAL

VAE_TILED_STRICT_EQUALITY_FAIL

VAE_DETERMINISTIC_TILE_CANDIDATE

VAE_TOLERANCED_AUDIO_EQUIVALENCE_REVIEW_PENDING

如果 Full-context 路径通过，允许其作为后续完整歌曲性能研究的明确候选解码器。

但对应 Profile 必须披露与原历史 Tiled 基线的差异，并建立同 VAE Policy 对照。

禁止将不同解码策略造成的工作量差异归因于 Transformer 或 NAR Kernel 优化。

交付：

W12_08_FULL_CONTEXT_IMPLEMENTATION_PATCHES/

W12_08_FULL_CONTEXT_NUMERICAL_REFERENCE.json

W12_08_LONG_AUDIO_MEMORY_MATRIX.csv

W12_08_MEMORY_ADMISSION_POLICY.json

W12_08_SAFE_DECODE_QUALIFICATION.json

W12_08_ENGINEERING_SAFE_PATH_REPORT.md

---

# PART XIII — W12-09: Candidate Integration & Realtime Qualification

## 63. Candidate Integration

只有经过数值及实际性能验收的优化可以进入候选配置。

C0：

BF16 Quality Candidate。

C1：

Q8_0 Performance Candidate。

允许两类解码策略候选：

- C0/C1-T：经正式验收的确定性 Tiled Decode。
- C0/C1-F：经正式验收的 Full-context Safe Decode。

实际候选数量必须受控。

优先选择具备完整证据的配置。

如果 Tiled 仍然 FAIL，而 Full-context 已独立通过：

可以继续进行明确限定于 Full-context 的工程候选性能研究。

但是：

- 不得关闭原 YP-G14。
- 不得关闭原 YP11-G17。
- 不得宣称完整 VAE Tiling 问题已解决。
- 不得将尚未完成正式音乐质量验收的候选称为生产产品。

## 64. 完整消融矩阵

| Arm | 配置 |
|---|---|
| A0 | 原 BF16 Baseline |
| A1 | 原 Q8_0 Baseline |
| T-BF | BF16 合格 Transformer Optimization |
| T-Q8 | Q8 合格 Transformer Optimization |
| N-BF | BF16 合格 NAR Optimization |
| N-Q8 | Q8 合格 NAR Optimization |
| TN-BF | Transformer + NAR |
| TN-Q8 | Transformer + NAR |
| C0 | 最优 BF16 Candidate |
| C1 | 最优 Q8 Candidate |

对于不同 VAE Policy：

另设同策略匹配对照。

严禁用不同解码策略掩盖实际 Transformer 或 NAR 性能差异。

不要求没有合格优化的 Arm 强行执行。

保留预分配槽位及其 NOT_RUN/BLOCKED 原因。

## 65. 两类独立性能证明

### Fixed-workload

相同：

- ABC Prefix。
- Semantic Prefix。
- Token 数量。
- Context。
- Noise。
- Conditioning。
- NAR Steps。
- VAE Policy。
- 输出工作量。

证明真实优化。

### Natural-generation

相同：

- 用户请求。
- Seed。
- 模型。
- 有效采样配置。
- 完整生成契约。

记录：

- 实际生成 Token。
- 实际音频时长。
- 自然 EOS。
- 截断。
- 音频哈希。
- Actual E2E。

如果优化造成采样轨迹变化，必须分别说明：

- 数值轨迹变化。
- 实际工作量变化。
- 固定工作量收益。
- 自然生成端到端收益。

## 66. 完整歌曲 Benchmark

优先使用历史：

A0-en。

A0-zh。

A1-en。

A1-zh。

建立同环境、同精度、同配置边界的原始与优化配对。

建议主要候选：

- 至少3次独立冷进程。
- 至少10次暖进程请求。
- 中英文。
- 不同歌曲规模。
- 真实自然结束。

使用平衡或随机化的执行顺序。

正式性能实验使用低诊断开销的 Release Runtime。

必须同时记录：

- ABC Time。
- Semantic Prefill。
- Semantic Decode。
- Semantic tok/s。
- NAR Time。
- VAE Time。
- Actual Token Count。
- Actual ODE Steps。
- Velocity Evaluations。
- Cold E2E。
- Warm E2E。
- P50/P95。
- Actual Audio Duration。
- RTF。
- Realtime Speed。
- Peak Memory。
- Failure Count。

失败样本必须计入完整分母。

不得只报告成功样本的最佳 RTF。

## 67. RTF Qualification

统一：

RTF = Client End-to-End Seconds / Actual Audio Seconds

Realtime Speed = 1 / RTF

| Level | RTF | 含义 |
|---|---:|---|
| G1 | ≤1 | 实时 |
| G2 | ≤0.5 | 2×实时 |
| G3 | ≤1/3 | 3×实时 |

优先争取 G1。

G2/G3 根据 W12-01 真实硬件 Roofline 判定继续研究的价值。

必须区分：

- SINGLE_CASE_REALTIME_OBSERVED。
- FIXED_WORKLOAD_SPEEDUP_ESTABLISHED。
- MULTI_PROMPT_REALTIME_CANDIDATE。
- QUALIFIED_REALTIME_PROFILE。

单个样本达到实时，只能支持该样本的真实观察。

正式 Profile 资格必须具备预先冻结的：

- 支持语言。
- 歌曲规模。
- 样本名册。
- 实际完成率。
- RTF P50。
- RTF P95 门禁。
- 失败率。
- 数值正确性。
- 音乐质量范围。

小样本 P95 不得外推成总体用户体验保证。

## 68. Bounded Music Quality Smoke

只有在实际建立合格的数值及性能候选后，才启动有界质量实验。

复用 YR-PERF-1.1 已规划的：

4 prompts × 2 seeds × 4 arms = 32候选。

如果旧名册未正式冻结，应先冻结再执行。

保持：

- 中文2组。
- 英文2组。
- 两个固定 Seed。
- 原始 BF16/Q8。
- 优化 BF16/Q8。

已有原始音频必须通过身份及生成契约核验后才能复用。

新的候选如果不存在，不强行运行对应槽位。

本次32候选用于：

- 音频有效性。
- 完整歌曲。
- 明显质量回归。
- 歌词匹配。
- 风格一致性。
- 音频伪影。
- 自然结束。
- 适用的盲听风险筛查。

没有真实独立听评人员时，标记 HUMAN_REVIEW_PENDING。

不得让 Agent 冒充人工听评。

本次不启动：

- 全部96候选正式质量实验。
- WildSongBench 384候选全量生成。
- 官方五指标正式非劣效性评价。

这些属于候选建立后的 YR-QUAL-1.0。

## 69. Runtime Reliability

对最终候选至少执行有界连续生成回归。

优先10次。

资源允许时扩展至原计划30次。

重点：

- 不同 Seed。
- 不同歌词。
- 中文和英文。
- 长 Context。
- 多 Chunk NAR。
- 不同 VAE 长度。
- 连续请求。
- 冷进程。
- 暖进程。
- Graph Cache。
- Activation Cache。
- Buffer Reuse。
- Cancellation。
- 未完成任务重新执行。

如仅支持 Job Restart，不得宣称真正的 Token/KV State Resume。

30请求正式稳定性门禁未完成时，保留实际范围。

## 70. Windows WSB Platform Regression

上一轮扩展 Windows 测试存在历史 gfx1100 固定断言失败，并在原始提交上复现。

建立独立修复：

- 明确测试原始意图。
- 区分设备探测正确性和特定设备资格。
- 适当参数化实际设备能力。
- 保留 gfx1100 原有测试覆盖。
- 增加 gfx1151 正确输入测试。
- 增加 Unsupported Device Negative Control。

禁止简单删除断言、无条件 Skip 或将任何 GPU 都判为支持。

交付：

W12_09_RUNTIME_PROFILE_MANIFESTS/

W12_09_FIXED_WORKLOAD_ABLATION.csv

W12_09_COMPLETE_SONG_BENCHMARK.csv

W12_09_REALTIME_QUALIFICATION.json

W12_09_BOUNDED_QUALITY_RECEIPTS.jsonl

W12_09_RELIABILITY_RECEIPTS.jsonl

W12_09_WINDOWS_PLATFORM_REGRESSION_REPORT.md

W12_09_CANDIDATE_SELECTION_REPORT.md

---

# PART XIV — W12-10: Evidence Assurance & Research Delivery

## 71. Independent Evidence Auditor

沿用前两轮证据审计思想，建立独立于 Benchmark Runner 的验核工具。

必须能够从原始 Receipt、日志、音频、模型身份及实验名册重新计算：

- 实际实验槽位。
- Attempt/Success/Failure。
- 实际设备。
- 实际 Native HIP Dispatch。
- 完整 Transformer Block 工作量。
- Token 数量。
- 32步 Midpoint。
- 64次 Velocity Evaluation/Chunk。
- VAE Policy。
- 音频长度。
- RTF。
- 固定工作量加速。
- 数值门禁。
- 性能门禁。
- 工程晋级资格。

不能仅根据 Runner 自己写出的 PASS 字符串判决。

## 72. Mandatory Mutation Assurance

至少覆盖：

M01：错误 gfx 架构。

M02：CPU fallback 冒充 HIP。

M03：BF16/Q8 Precision Label 互换。

M04：将 Q8 Activation 重量化语义变化伪装成同契约。

M05：错误 Activation Cache Identity。

M06：Stale KV。

M07：跨 Job Buffer 污染。

M08：缩减实际 Transformer Layer。

M09：减少固定 Decode Token。

M10：减少有效 Attention Context。

M11：32个请求步数实际仅执行16步。

M12：删除部分 Velocity Evaluation。

M13：修改初始 NAR Noise。

M14：改变 Solver 后冒充原契约。

M15：将 Kernel-only Latency 冒充 E2E。

M16：未同步 Event 被用于正式性能判断。

M17：将串行诊断 Event 累加当作正常关键路径。

M18：将独立 Bandwidth Microbenchmark 冒充实际 DRAM Traffic。

M19：将全模型 GGUF 大小无条件当作每 Token 真实流量。

M20：将 Full-context Safe Decode PASS 冒充 Tiled Strict PASS。

M21：将新 Canonical Tile 自身可重复性冒充原 Untiled Reference 等价。

M22：篡改 VAE PCM Max Error。

M23：隐藏局部 Tile Seam。

M24：将 PROPOSED 容差标为独立批准。

M25：删除失败样本。

M26：将截断标为自然 EOS。

M27：修改实际音频时长改善 RTF。

M28：将单样本实时结果冒充 Profile 资格。

M29：将旧 Commit CI 冒充最新 HEAD CI。

M30：将历史 Linux/W7900 成绩冒充 gfx1151 Windows 结果。

每个 Mutation 必须：

- 实际注入。
- 隔离副本。
- Expected Violation Code。
- Actual Violation Code。
- 注入前后 Fingerprint。
- Auditor Exit Status。
- 原始证据完整性证明。

Pristine Control 必须通过。

Harness Exception 不能计为 KILLED。

不能以人工构造的预期 PASS/FAIL 表替代实际 Mutation 执行。

## 73. Engineering Promotion Manifest

为每项优化记录：

- Asset ID。
- Source Repository。
- Exact Source Commit。
- Patch SHA256。
- Original Author。
- License。
- Target Architecture。
- Actual Operator Contract。
- Weight Precision。
- Activation Precision。
- Actual Matrix Shape。
- Numerical Evidence。
- Fixed-workload Performance。
- Complete-song Performance。
- Resource Cost。
- Supported Range。
- Known Limitations。
- Dispatch Guard。
- Rollback。
- Independent Review。
- Promotion Status。

允许：

PROMOTION_CANDIDATE

RESEARCH_ONLY

REJECTED

BLOCKED

NOT_ESTABLISHED

不得自审自批。

## 74. 上游贡献候选

优先为真实发现准备维护者友好的贡献包：

- GGML gfx1151 Quantized MatVec。
- GGML Activation Reuse/Fusion。
- GGML NAR Matrix Dispatch。
- GGML Flash Attention。
- yue2.cpp VAE Deterministic Tiling。
- GGML VAE-specific Precision Policy。
- rocBLAS/hipBLAS 数值问题，如真正建立。
- Windows Profiling 问题，如有独立最小复现。

每个贡献包包含：

- Exact Problem。
- Affected Source。
- Minimal Reproducer。
- Confirmed Root Cause。
- Minimal Patch。
- Regression Test。
- Actual gfx1151 Evidence。
- Performance Scope。
- Numerical Contract。
- Known Limitations。

不得错误归责给 ROCm。

没有明确授权，不向外部项目实际提交 Issue 或 PR。

## 75. Security & License

遵守：

docs/RESEARCH_CLOSURE_RC800_803.md

不提交：

- 模型权重。
- 受限 Benchmark 歌词。
- 原始转写。
- 未确认分发权利的音频。
- 大型真实 Activation Tensor。
- 私有用户信息。
- SDK Binary。
- 未确认分发权利的 HIP DLL。
- Credentials。

作者已有 Kernel 贡献必须保留原作者署名及适用许可证。

所有新 Patch 需要明确来源和许可证。

原始证据存放于适当的授权本地存储中。

公共研究仓只提交可公开的源码、合成复现、脱敏指标、Hash、证据索引及技术报告。

## 76. PyTorch Reference Scope

上一轮最新结论：

三个新进程 fill_ 成功。

conv1d 返回 miopenStatusInternalError。

原 hipErrorInvalidImage 未复现。

显式 System32 HIP DLL Preload 仍出现 Access Violation。

本次不将该问题纳入主要性能攻坚关键路径。

仅在对 VAE 独立数值参考确有必要、且存在明确新根因假设时执行有界复验。

禁止重复进行已知不安全的 DLL 混用。

未解决时保留独立 RCA 任务包。

不能因此阻塞已经合格的 Native GGML HIP 路线。

## 77. GitHub Delivery

所有正式成果提交至：

AIwork4me/YuE2-ROCm-Research。

优先继续 Draft PR #25。

建议标题：

[YR-PERF-1.2] gfx1151 Native Transformer & NAR Matrix Acceleration, Deterministic VAE and Safe Decode Qualification

提交必须包括：

- 源码。
- Patch Series。
- 构建脚本。
- 微基准。
- 数值测试。
- 实际 GPU 实验。
- 负面结果。
- Performance Roofline。
- VAE Root-cause Evidence。
- Safe Decode Evidence。
- Engineering Promotion Manifest。
- 英文技术摘要。
- 中文完整研究报告。

执行适用的：

- Windows CPU CI。
- Ubuntu CPU CI。
- Existing Repository Regression。
- Public Evidence Security Scan。
- Physical gfx1151 Tests。

不得通过删除测试或降低门禁换取 CI 通过。

最终核验：

- Local HEAD。
- Remote HEAD。
- 二者一致。
- PR Base/Head。
- Exact-head CI。
- 实际新增文件。
- 实际修改文件。
- 原始证据完整性。
- 其他研究分支未被本次修改。
- 工作树状态。

其他 Agent 正常推进 RC7.3-B 时，不要求远端其他分支 SHA 全局保持不变。

必须通过实际 Git 操作记录证明本次没有修改其他研究分支。

CI 状态应绑定被验收的实际源码提交。

如需记录最终 CI 回执，采用不会形成自引用问题的独立记录或 PR 评论。

不得把上一提交的绿色 CI 直接继承给新 HEAD。

## 78. GPU Release

完成本次授权任务后：

- 停止本任务的 GPU Worker。
- 停止 Profiler。
- 确认所有文件写入结束。
- 确认无本任务残留模型分配。
- 封存所有新旧证据。
- 保留已校验模型缓存。
- 释放 GPU Lease。
- 记录最终资源状态。

不终止其他项目、系统显示或其他研发者的进程。

---

# PART XV — Execution Waves

## Wave 0 — Measurement Foundation

执行：

W12-00。

W12-01。

输出：

- 可信测量契约。
- 原始证据封存。
- 实测 Hardware Roofline。
- G1/G2/G3 可行性分析。
- 新的实际优化预算。

退出条件：

至少具备可支撑固定输入 A/B Test 的可信计时边界。

不要求等待所有高级 Profiler 功能完成后才开展独立算子实验。

## Wave 1 — Transformer Block Acceleration

执行：

W12-02。

W12-03。

优先：

- 真实 Transformer Block。
- Q8 Activation Reuse。
- QKV/FFN。
- Q8 Native MatVec。
- Layout。
- KV Cache。

每个候选先证明同工作量数值和性能。

## Wave 2 — NAR Matrix Acceleration

执行：

W12-04。

W12-05。

W12-06。

优先：

- 实际 MMQ/BLAS Shape。
- Matrix Backend Selection。
- NAR Flash Attention。
- Layout。
- 完整32步固定输入。

不要投入大量资源优化已确认只占约0.142秒的构图和分配。

## Wave 3 — VAE Scientific & Engineering Closure

执行：

W12-07。

W12-08。

本 Wave 应在 Wave 0 完成基线冻结后尽早启动。

不必等待全部 Transformer/NAR 优化结束。

VAE Scientific Track：

迭代首分歧、确定性算术、严格门禁。

VAE Engineering Track：

Full-context Native HIP、长音频、内存准入和稳定性。

单 GPU 资源使用必须协调，正式性能实验期间不运行其他竞争性 GPU 工作负载。

## Wave 4 — Candidate Integration

执行：

W12-09。

前置：

- 实际数值资格。
- 真实固定工作量收益。
- 明确合格 VAE Policy。
- Runtime Manifest。

形成可用候选。

完成自然结束完整歌曲、实时性能及有界质量回归。

## Wave 5 — Research Delivery

执行：

W12-10。

完成独立验核、Mutation、源码交付、GitHub CI 核查及 GPU 释放。

不要仅因为未实现 G2/G3，就无限延长科研任务。

如果达到实际硬件上限，应有充分证据地关闭对应研究假设，并提出下一阶段明确方向。

---

# PART XVI — Qualification Gates

建立新的版本化资格账本。

不得覆盖 YR-PERF-1.0/1.1 原始 Gate Ledger。

| Gate | Mandatory Predicate |
|---|---|
| YP12-G01 | 原始证据完整性 |
| YP12-G02 | 固定源码及环境身份 |
| YP12-G03 | 可信 Operator/Block Timing |
| YP12-G04 | 多 Stream/Graph Timing Qualification |
| YP12-G05 | gfx1151 实测内存带宽 |
| YP12-G06 | gfx1151 实测矩阵计算上限 |
| YP12-G07 | Hardware Roofline 与性能可行性 |
| YP12-G08 | 真实 Transformer Block Benchmark |
| YP12-G09 | Q8_0/Q8_1 算术契约 |
| YP12-G10 | Activation Reuse 正确性及收益 |
| YP12-G11 | QKV/FFN Fusion 正确性及收益 |
| YP12-G12 | Native Q8 MatVec 正确性及收益 |
| YP12-G13 | Transformer Block 固定工作量收益 |
| YP12-G14 | Full-model Prefix/KV 正确性 |
| YP12-G15 | NAR 真实 Matrix Shape 与 Route |
| YP12-G16 | NAR MMQ/BLAS Backend Qualification |
| YP12-G17 | NAR Flash Attention Qualification |
| YP12-G18 | NAR Layout Optimization |
| YP12-G19 | 实际32步/64次 Velocity 契约 |
| YP12-G20 | NAR 逐步数值正确性 |
| YP12-G21 | 完整 NAR 固定工作量收益 |
| YP12-G22 | VAE 原始 RED 复现 |
| YP12-G23 | VAE 完整首分歧迭代 RCA |
| YP12-G24 | VAE 原严格逐位等价 |
| YP12-G25 | 新确定性 VAE 实现 |
| YP12-G26 | Full-context 独立数值资格 |
| YP12-G27 | Full-context 长音频及内存准入 |
| YP12-G28 | C0 BF16 Candidate |
| YP12-G29 | C1 Q8 Candidate |
| YP12-G30 | 自然结束完整音乐 |
| YP12-G31 | G1 Realtime |
| YP12-G32 | G2 Realtime |
| YP12-G33 | G3 Realtime |
| YP12-G34 | Bounded Music Quality |
| YP12-G35 | Runtime Reliability |
| YP12-G36 | Independent Evidence Audit |
| YP12-G37 | Mutation Assurance |
| YP12-G38 | Security & License |
| YP12-G39 | Exact-head CI |
| YP12-G40 | Independent Engineering Promotion Review |

允许状态：

PASS

FAIL

PARTIAL

NOT_RUN

NOT_APPLICABLE

NOT_ESTABLISHED

BLOCKED

REVIEW_PENDING

必须额外区分：

- Research Task Completed。
- Hypothesis Confirmed。
- Hypothesis Rejected。
- Candidate Correctness。
- Candidate Performance。
- Engineering Promotion。
- Product Qualification。

例如：

Activation Reuse 经源码及实验确认已经由 GGML 完成，可以关闭重复优化研究任务，但不能授予新的优化收益。

Full-context 独立安全资格可以通过，同时原始 Tiled Strict Gate 继续 FAIL。

不得用其中一个 Gate 覆盖另一个。

---

# PART XVII — Repository Layout & Reproducibility

新增独立研究空间：

research/windows_gfx1151/yr_perf_1_2/

reports/windows_gfx1151_yr_perf_1_2/

patches/yr_perf_1_2/

scripts/yr_perf_1_2/

tests/yr_perf_1_2/

至少交付：

MISSION_SPEC.md

MISSION_STATE.json

TASK_LEDGER.json

DECISIONS.md

BLOCKERS.md

BASELINE_FREEZE_MANIFEST.json

SOURCE_PROVENANCE.json

ENVIRONMENT_LOCK.json

EXPERIMENT_PROTOCOL.json

HARDWARE_ROOFLINE.json

PATCH_MANIFEST.json

EVIDENCE_INDEX.json

QUALIFICATION_GATE_LEDGER.json

ENGINEERING_PROMOTION_MANIFEST.json

REPRODUCTION_WINDOWS.md

SUMMARY_EN.md

FINAL_REPORT_CN.md

## Attempt Ledger

每次实际实验必须绑定：

mission_id

experiment_id

run_id

attempt_id

roster_slot_id

source_sha

binary_sha256

runtime_manifest_hash

model_hash

device_identity

input_hash

output_hash

actual_workload

actual_metrics

status

previous_attempt

evidence_refs

所有失败重试使用新的 Attempt ID。

不覆盖历史失败。

原始数据保存在授权本地存储。

公开数据只提交经过脱敏的必要证据。

---

# PART XVIII — Final Research Report

最终报告：

reports/windows_gfx1151_yr_perf_1_2/FINAL_REPORT_CN.md

必须包含：

## A. Executive Verdict

- Transformer Block。
- Q8 Native Optimization。
- NAR Matrix。
- NAR Attention。
- NAR Full 32-step。
- Deterministic VAE。
- Full-context Safe Decode。
- Realtime Qualification。
- Engineering Promotion。

## B. Git, Source & Physical Environment

精确 HEAD、设备、驱动、工具链、模型、构建和 CI。

## C. Profiling Trust

修复了什么测量问题。

哪些时间边界已经可信。

哪些设备关键路径仍然无法观察。

## D. Hardware Roofline

真实内存带宽、真实矩阵计算能力、当前效率、理论上限和可实现目标。

## E. Transformer Block

完整真实执行图、Activation Reuse、QKV/FFN、MatVec、Layout、KV。

## F. Transformer Optimization Results

逐算子、逐 Block、固定 Prefix 和完整模型性能及数值结果。

## G. NAR Matrix Backend Selection

实际 Shape、MMQ/BLAS、Tile、Packing 和实际最佳策略。

## H. NAR Attention & Layout

真实热点、候选、负结果及最佳实现。

## I. Full 32-step NAR

64次 Velocity Evaluation、逐步数值、完整固定工作量加速。

## J. VAE Iterative Root Cause

每个实际首分歧算子、因果实验、算术机制和修复。

## K. Deterministic VAE Qualification

原严格门禁。

新实现可重复性。

独立参考正确性。

残差及限制。

## L. Full-context Engineering Qualification

实际长音频、内存、安全准入、数值及性能。

## M. Complete-song Performance

| Metric | Historical A0 | New A0 | C0 | Historical A1 | New A1 | C1 |
|---|---:|---:|---:|---:|---:|---:|
| ABC Tokens | 实测 | 实测 | 实测 | 实测 | 实测 | 实测 |
| Semantic Tokens | 实测 | 实测 | 实测 | 实测 | 实测 | 实测 |
| ABC Time | 实测 | 实测 | 实测 | 实测 | 实测 | 实测 |
| Semantic Time | 实测 | 实测 | 实测 | 实测 | 实测 | 实测 |
| Semantic tok/s | 实测 | 实测 | 实测 | 实测 | 实测 | 实测 |
| NAR Time | 实测 | 实测 | 实测 | 实测 | 实测 | 实测 |
| NAR Steps | 实测 | 实测 | 实测 | 实测 | 实测 | 实测 |
| Velocity Count | 实测 | 实测 | 实测 | 实测 | 实测 | 实测 |
| VAE Policy | 实际 | 实际 | 实际 | 实际 | 实际 | 实际 |
| VAE Time | 实测 | 实测 | 实测 | 实测 | 实测 | 实测 |
| Audio Duration | 实测 | 实测 | 实测 | 实测 | 实测 | 实测 |
| Cold E2E | 实测 | 实测 | 实测 | 实测 | 实测 | 实测 |
| Warm P50/P95 | 实测 | 实测 | 实测 | 实测 | 实测 | 实测 |
| RTF | 实测 | 实测 | 实测 | 实测 | 实测 | 实测 |
| Realtime Speed | 实测 | 实测 | 实测 | 实测 | 实测 | 实测 |
| Peak Memory | 实测 | 实测 | 实测 | 实测 | 实测 | 实测 |
| EOS/Truncation | 实际 | 实际 | 实际 | 实际 | 实际 | 实际 |

历史数据缺失项不得补写估算值。

## N. Realtime Feasibility & Remaining Gap

实际达到哪个等级。

距离下一等级还有多少。

剩余瓶颈。

硬件上限。

是否值得继续同精度 Kernel 优化。

## O. Quality & Reliability

有界32候选及实际可靠性测试。

不得超出验证范围进行宣传。

## P. Rejected Optimization Registry

包括：

- 作者 BF16 Semantic Head。
- 无收益的 Q8 Kernel。
- 无收益 Fusion。
- 无收益 NAR Matrix Route。
- 无收益 Attention。
- 不合格 VAE 算术策略。

负面实验必须保留。

## Q. Evidence Assurance

原始证据。

独立复算。

Mutation。

失败分母。

数值门禁。

## R. Engineering Promotion

明确哪些工程资产可以进入未来产品仓的独立晋级审阅。

哪些只能保留在研究仓。

## S. Upstream Contribution Packages

真实可独立复现的上游贡献。

## T. Remaining Work

包括：

- 正式96候选音乐质量实验。
- WildSongBench。
- 官方五指标。
- 便携运行时。
- 独立产品验收。
- 仍未关闭的 VAE 或其他技术问题。

## U. Exact Reproduction

实际验证过的 Windows 命令：

- Source Checkout。
- Patch Apply。
- Build。
- Hardware Doctor。
- Benchmark。
- Generate。
- Numerical Verify。
- Evidence Audit。

不得给出未经执行的伪复现命令。

## V. Final Resource State

本地及远端 HEAD。

CI。

GPU Lease。

进程。

原始证据完整性。

---

# PART XIX — Definition of Done

本 Mission 最希望取得以下有明确证据范围的判决：

YR_PERF12_TRUSTED_PROFILING_GO

YR_PERF12_GFX1151_HARDWARE_ROOFLINE_GO

YR_PERF12_TRANSFORMER_BLOCK_BENCHMARK_GO

YR_PERF12_Q8_NATIVE_TRANSFORMER_SPEEDUP_GO

YR_PERF12_NAR_MATRIX_BACKEND_GO

YR_PERF12_NAR_ATTENTION_GO

YR_PERF12_NAR_32_STEP_NUMERICAL_GO

YR_PERF12_NAR_FIXED_WORKLOAD_SPEEDUP_GO

YR_PERF12_VAE_ROOT_CAUSE_CLOSED

YR_PERF12_VAE_TILED_STRICT_EQUALITY_GO

YR_PERF12_VAE_DETERMINISTIC_CANDIDATE

YR_PERF12_VAE_FULL_CONTEXT_SAFE_DECODE_GO

YR_PERF12_GFX1151_REALTIME_CANDIDATE

YR_PERF12_GFX1151_2X_REALTIME_CANDIDATE

YR_PERF12_GFX1151_3X_REALTIME_CANDIDATE

YR_PERF12_EVIDENCE_ASSURANCE_GO

YR_PERF12_ENGINEERING_PROMOTION_CANDIDATE

以上均为目标判决，不是预先授予的资格。

尤其必须严格区分：

VAE Root Cause Closed。

VAE Strict Numerical GO。

VAE Safe Decode GO。

Realtime Performance Candidate。

Product Qualification。

本 Mission 最终必须回答三个问题：

1. 当前 GGML Native HIP Transformer 在 gfx1151 上究竟还有多少实际性能优化空间？
2. NAR Matrix/Attention 能否在完整32步计算下取得具有产品价值的加速？
3. VAE 能否建立经过独立验证的确定性分块实现，或具备明确适用范围的安全整窗工程路径？

即使某些性能目标未达到，也必须提交充分的硬件上限、因果实验和负面结果。

不能因为未达到预期结果而隐藏实验。

不能因为某个 Kernel 有较高微基准速度就宣布完整歌曲加速。

不能因为 Full-context 安全路径通过就关闭 Tiled Strict FAIL。

不能因为 CI 绿色就签发物理 GPU 性能资格。

立即从 W12-00 开始。

先建立可信测量体系和 gfx1151 Hardware Roofline。

随后集中资源优化实际 Transformer Block 和 NAR Matrix/Attention。

同时开展 VAE 确定性数值根因研究及安全整窗工程验证。

完成所有可执行任务后，将完整成果提交至 AIwork4me/YuE2-ROCm-Research，优先更新 Draft PR #25，核验精确 HEAD、CI、原始证据完整性和 GPU 释放状态。

最后向我提供完整中文科研报告及下一阶段 Engineering Promotion 建议。