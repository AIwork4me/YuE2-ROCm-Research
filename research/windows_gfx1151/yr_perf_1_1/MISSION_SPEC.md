# MISSION YR-PERF-1.1 — Semantic & NAR Bottleneck Closure, Native Kernel Integration and Realtime Performance Qualification

## 0. Executive Mission

你是一名 Principal AMD GPU Software Engineer、ROCm Kernel Optimization Engineer、GGML Runtime Architect、GPU Performance Scientist、Numerical Computing Engineer 和 AI Music Generation Researcher。

请在真实 Windows + AMD Radeon 8060S（gfx1151）平台上，继续完成 YR-PERF-1.0 尚未关闭的底层技术问题。

本次任务的核心研发目标：

**集中力量优化 Semantic Decode 和 NAR Flow Matching，同时关闭 VAE 数值正确性缺陷。在保持完整 ABC Planning、实际32步 Midpoint ODE、64次 Velocity Evaluation、自然结束和音乐质量契约的前提下，实现具有真实证据支持的实时音乐生成性能突破。**

本次不再进行广泛、无明确收益目标的技术探索。

必须围绕真实端到端瓶颈开展源码级研究、Kernel 优化、固定工作量对照、因果消融、数值正确性验证和真机验收。

核心科学问题：

1. Semantic Decode 的59秒耗时，究竟有多少来自 GEMV、Attention、Logits 回传、CPU Sampling、同步和 Kernel Launch？
2. 作者已经在 Windows 独立 AOT 复现成功的 BF16 GEMV，能否适配 GGML 的真实算子契约并产生净性能收益？
3. Q8_0 GEMV 能否进一步发挥 gfx1151 的 UMA 内存带宽效率？
4. NAR 的64次 Velocity Evaluation 为什么需要约44秒，主要瓶颈究竟是矩阵运算、Attention、内存访问还是 Runtime 调度？
5. VAE 短窗口与整窗口的 PCM 差异，究竟由什么底层算子和数值计算机制导致？
6. 通过多阶段协同优化，能否在8060S上实现完整歌曲的1×、2×甚至3×实时生成？
7. 为什么此前 Windows Native HIP 历史实验报告了更快的音乐生成速度，而当前完整生成基线明显较慢？

不要仅输出分析或实施计划。

立即执行实际源码审阅、性能测量、根因分析、代码修复、构建、测试、真机实验、证据验核和 GitHub 交付。

研究结论必须由实际证据决定，不得由期望性能目标决定。

---

# PART I — Repository, Physical Platform & Governance

## 1. 唯一正式交付仓库

https://github.com/AIwork4me/YuE2-ROCm-Research

Repository ID：

1414197760

现有研究 PR：

https://github.com/AIwork4me/YuE2-ROCm-Research/pull/25

现有分支：

mission/yr-perf-1.0-windows-gfx1151-native-hip

已经核查的 YR-PERF-1.0 HEAD：

ec66da413de62142a63d6743cee68f9dccfe850e

该 HEAD 的三项 Windows/Ubuntu CPU CI 已成功完成。

执行前重新检查实际 GitHub 状态，不假定远端始终保持该版本。

推荐继续在 PR #25 的现有研究分支进行 forward-only commits。

如果已有并发研发或当前分支不适合继续修改，则建立明确依赖于上述固定 HEAD 的后续分支：

mission/yr-perf-1.1-semantic-nar-vae-closure

不得建立相互重复且无法审计依赖关系的多个 PR。

必须独立保存 YR-PERF-1.0 的原始基线与报告，新增 YR-PERF-1.1 后继证据。

禁止：

- 改写 Git 历史。
- Force push。
- 擅自合并或关闭 PR。
- 修改 Linux RC7.1、RC7.2、RC7.3 冻结实验。
- 干扰 W7900 正在开展的科研任务。
- 修改 Inclusive-JobBot、MinerU 等其他项目。
- 将本次成果直接提交至未来产品仓。
- 未经授权向外部社区提交 Issue 或 PR。
- 擅自发布正式 Release。

科学研究与稳定工程分离交付。

本次所有优化首先进入研究仓，经过独立资格验收后才能成为未来产品仓的 Engineering Promotion Candidate。

## 2. 目标物理平台

- AMD Ryzen AI MAX+ 395 系列。
- AMD Radeon 8060S。
- gfx1151。
- RDNA 3.5。
- Windows Native。
- 128GB UMA 系统配置。

以实际主机探测结果为准。

YR-PERF-1.0 历史环境：

- Windows 11 26H2 Build 26300.9974。
- AMD Driver 32.0.22032.6002。
- yue2.cpp：81f3200e8b138b9a20077422d40bcfaaf204b353。
- GGML：39927eae359a6a57118c179e63287d699627fb20。
- Native HIP AOT。
- 已验证 gfx1151 Code Object。
- BF16 GGUF。
- Q8_0 GGUF。
- F32 VAE GGUF。

这些是历史实验身份，不得未经核查直接继承。

优先复用已验证的软件环境和模型缓存。

未经机主授权，不得升级驱动、修改系统 DLL、安装系统级 SDK、修改 BIOS UMA 设置、修改 Windows 安全策略或重启主机。

允许在授权范围内构建独立工具链和隔离虚拟环境。

## 3. 不可妥协的后端要求

正式候选必须是 Windows Native HIP。

禁止使用 WSL、Linux、Vulkan、DirectML、CPU fallback 或远程 GPU 来替代 gfx1151 Native HIP 物理验收。

CPU 可作为：

- 独立数值参考。
- Tokenizer。
- 用户请求处理。
- 文件读写。
- 明确记录的采样和控制逻辑。
- 独立诊断路径。

所有 learned-compute fallback 必须显式记录并按资格契约判决。

不得仅凭 GPU 利用率、HIP DLL 加载或 hipGetDeviceCount 成功宣称模型完整运行在 GPU 上。

必须取得实际模型算子 Dispatch、Scheduler Split 和必要的 Kernel 执行证据。

---

# PART II — Frozen Baseline & Scientific Contract

## 4. 首先阅读已有研究成果

必须阅读 PR #25 固定 HEAD 对应的以下文件：

reports/windows_gfx1151_yr_perf_1_0/FINAL_REPORT_CN.md

reports/windows_gfx1151_yr_perf_1_0/REPRODUCTION_WINDOWS.md

reports/windows_gfx1151_yr_perf_1_0/WP01_BASELINE_PERFORMANCE.csv

reports/windows_gfx1151_yr_perf_1_0/WP01_NATIVE_HIP_BASELINE_RECEIPTS.jsonl

reports/windows_gfx1151_yr_perf_1_0/WP01_BUILD_AND_RUNTIME_RCA.md

reports/windows_gfx1151_yr_perf_1_0/WP01_BUILD_MANIFEST.json

reports/windows_gfx1151_yr_perf_1_0/WP01_MODEL_MANIFEST.json

reports/windows_gfx1151_yr_perf_1_0/WP02_STAGE_PROFILE.csv

reports/windows_gfx1151_yr_perf_1_0/WP02_KERNEL_HOTSPOT_MATRIX.csv

reports/windows_gfx1151_yr_perf_1_0/WP02_OPTIMIZATION_PRIORITY.md

reports/windows_gfx1151_yr_perf_1_0/WP03_AUTHOR_AOT_REPORT.md

reports/windows_gfx1151_yr_perf_1_0/WP03_AUTHOR_AOT_SAMPLES.csv

reports/windows_gfx1151_yr_perf_1_0/WP05_Q8_GRAPH_COMPARISON.md

reports/windows_gfx1151_yr_perf_1_0/WP07_FIXED_LATENT_VAE.md

research/windows_gfx1151/yr_perf_1_0/QUALIFICATION_GATE_LEDGER.json

research/windows_gfx1151/yr_perf_1_0/ORIGINAL_PILOT_ROSTER.json

research/windows_gfx1151/yr_perf_1_0/BLOCKERS.md

research/windows_gfx1151/yr_perf_1_0/ENGINEERING_PROMOTION_MANIFEST.json

核查本地原始音频、日志、模型、构建产物及实验输入是否与上述证据一致。

不要重新生成历史音频来替代无法找到的原始证据。

## 5. 历史基线

### 5.1 完整歌曲

| 配置 | 冷态端到端 | 实际音频 | 暖进程英文速度 |
|---|---:|---:|---:|
| BF16 | 158.22–160.12秒 | 68.20–69.24秒 | 约0.43×实时 |
| Q8_0 | 115.33–125.22秒 | 69.80–74.88秒 | 约0.60×实时 |

四首冷态基线音乐均：

- 具有真实 ABC EOS。
- 具有真实 Semantic EOS。
- 执行32个 Midpoint NAR 积分步。
- 每个完整 NAR Chunk 执行64次 Velocity Evaluation。
- 生成可完整解码的48kHz立体声音频。

以上为历史观察结果，不是新实验的强制预期值。

### 5.2 主要性能参考样本

A1-en，Q8_0 英文完整歌曲：

- Attempt：81e43768120b49b28f066e7cd778be73。
- Client E2E：125.22438809997402秒。
- Actual Audio：74.87866666666666秒。
- ABC Tokens：768。
- Semantic Tokens：1872。
- Semantic Decode：59.297秒。
- ABC Decode：11.211秒。
- NAR：44.279秒。
- VAE：3.639秒。
- 其他：约6.798秒。
- RTF：1.672364。
- 实时速度：约0.598×。

以该样本为主要历史性能预算参考。

必须保留 A1-zh 以及 BF16 的 A0-en、A0-zh 原始基线。

不要仅使用最容易优化的英文样本作为最终资格证据。

### 5.3 Graph 历史结果

同一 Q8_0 英文请求，实际生成74.878667秒音乐。

无诊断日志对照：

- Graph On：115.251774秒。
- Graph Off：112.280842秒。
- WAV SHA256 完全一致。
- 时间下降约2.58%。

带诊断日志的另一对实验：

- Graph On：132.330秒。
- Graph Off：115.961秒。
- 14次 Graph Warmup Complete。
- 12次 Warmup Reset。

现有结果支持进一步研究 Graph Reset 和重建开销。

不支持直接将 Graph Off 设置为所有配置的永久默认值。

### 5.4 作者 BF16 GEMV

已经完成：

- 六种固定输入形状。
- 三个独立进程。
- 587,955个逐元素输出。
- 全部匹配 BF16-rounded FP64 参考。
- 完整 LM Head 184704×2048 的 Device P50：5.0845ms。
- 逻辑有效带宽约148.87GB/s。

尚未完成：

- GGML 实际算子契约适配。
- 同工作量 GGML 对照。
- 实际模型 Dispatch。
- Teacher-forced Prefix 对照。
- 端到端性能收益。

必须严格区分独立 AOT 数值成功和实际模型集成成功。

### 5.5 VAE 历史缺陷

固定525帧 Latent。

默认 Tile Core 512，Halo 16。

- Tiled vs Untiled 最大绝对 PCM 差：0.0118560791。
- RMSE：0.0002627010。
- 首983040帧完全相同。
- 后续短窗口出现差异。
- CPU Tiled vs Untiled：逐位一致。
- Graph Off：差异仍存在。
- Full-context Crop：与整窗结果一致。
- GGML_CUDA_CUBLAS_COMPUTE_TYPE=f32 后：
  - 最大差：0.0003595920。
  - RMSE：0.00000955038。
  - 仍有残差。

YP-G14 当前为真实 FAIL。

必须保存该历史失败。

不允许因误差缩小而直接改判 PASS。

---

# PART III — Non-negotiable Music Generation Contract

## 6. 不得通过改变生成工作量制造性能收益

冻结：

- 完整 ABC Planning。
- 完整 Semantic Generation。
- 实际32步 Midpoint NAR。
- 每个完整 NAR Chunk 实际64次 Velocity Evaluation。
- 相同 Model Revision。
- 相同 Tokenizer。
- 相同 VAE 变体。
- 相同 Seed。
- 相同有效 Sampling Configuration。
- 相同 Token Budget。
- 相同 Context Contract。
- 真实 ABC EOS。
- 真实 Semantic EOS。
- 完整可解码48kHz Stereo Audio。

如果 NAR 发生多 Chunk 执行，必须记录每个 Chunk 的实际工作量及总 Velocity Evaluation 数量。

禁止：

- 将32步改为16步或更少。
- 将 Midpoint 改成更低工作量 Solver 后冒充同契约加速。
- 跳过 ABC Planning。
- 减少实际词表范围而改变生成语义。
- 提前截断 Semantic Tokens。
- 隐藏未达到 EOS 的歌曲。
- 缩短实际音乐时长以提高速度。
- 降低采样率、声道或输出质量。
- 以 BF16/Q8_0 模型差异冒充 Kernel-only Speedup。
- 通过取消同步而只测得异步提交耗时。
- 删除低质量、慢速或失败样本。
- 重试后覆盖原始失败记录。

新的模型精度、量化方式、Solver 或生成策略可以作为明确独立的后续研究，但不计入本 Mission 的同工作量性能提升。

## 7. 两种性能验证必须同时存在

### 7.1 Fixed-workload Performance

固定：

- ABC Token Prefix。
- Semantic Token Prefix。
- 权重。
- KV Cache。
- Decode Steps。
- NAR Conditioning。
- Initial Noise。
- NAR Tensor Shape。
- Velocity Evaluation 数量。
- VAE Latent。

目标：

证明真正的 Kernel、算子及 Runtime 性能改进。

### 7.2 Natural-generation Performance

使用相同用户请求、相同 Seed 和相同有效生成配置进行自然结束的完整音乐生成。

记录：

- 实际 Token 数。
- 实际音频时长。
- EOS。
- Truncation。
- 全阶段工作量。
- 音频哈希。
- RTF。
- 端到端延迟。
- 音频有效性。
- 生成轨迹变化。

当优化改变生成轨迹时，分别报告：

1. 固定工作量下的真实加速。
2. 生成轨迹及工作量变化。
3. 用户实际获得的端到端收益。

不能将三项混为一个性能结论。

---

# PART IV — W11-00：Baseline Freeze & Historical Windows Performance Reconciliation

## 8. 冻结 YR-PERF-1.0 基线

在修改源代码之前：

- 冻结源码及 Patch 身份。
- 冻结原始 BF16/Q8_0 二进制。
- 冻结 Model Manifest。
- 冻结原始输入和音频身份。
- 冻结全部 Attempt Ledger。
- 冻结运行时 DLL。
- 冻结历史报告及门禁。
- 确认当前 GPU Lease 和其他任务状态。

原始失败记录必须保留。

在新的工作树、构建目录和输出目录开展优化。

不覆盖原始二进制及原始音频。

执行完整证据清单的前置完整性验证，并在最终任务结束后再次验证。

## 9. 历史 Windows 性能差距专项调查

之前 YuE2-Studio 等 Windows Native HIP 实验曾报告：

- 约30秒音乐在13秒左右完成。
- 60秒中文音乐约3×实时。

这些属于历史待核查结果，不能直接视为当前完整生成基线。

审阅：

https://github.com/AIwork4me/YuE2-Studio

https://github.com/AIwork4me/yue2.cpp

https://github.com/AIwork4me/ggml

找到对应原始 Commit、构建产物、请求、日志和音频。

建立 Historical Performance Reconciliation Matrix：

| Dimension | Historical Fast Path | Current Baseline |
|---|---|---|
| GPU Identity | 实际 | 实际 |
| Engine Commit | 实际 | 实际 |
| GGML Commit | 实际 | 实际 |
| Driver/HIP | 实际 | 实际 |
| Model/Quantization | 实际 | 实际 |
| ABC Planning | 实际 | 实际 |
| ABC Tokens | 实际 | 实际 |
| Semantic Tokens | 实际 | 实际 |
| NAR Steps | 实际 | 实际 |
| Velocity Evaluations | 实际 | 实际 |
| Solver | 实际 | 实际 |
| NAR Precision | 实际 | 实际 |
| VAE Variant | 实际 | 实际 |
| Graph/Attention | 实际 | 实际 |
| Audio Duration | 实际 | 实际 |
| EOS/Truncation | 实际 | 实际 |
| Timing Boundary | 实际 | 实际 |
| Audio Verification | 实际 | 实际 |

如果历史工作量与当前工作量一致：

优先定位真实性能回归，并通过受控 Commit Bisect、配置消融或固定算子对照关闭。

如果不一致：

定量解释不同阶段及不同工作量造成的差距。

如果历史原始证据不足：

标记 HISTORICAL_COMPARABILITY_NOT_ESTABLISHED。

不要猜测历史实验采用了更少 ODE Steps 或跳过 ABC；必须由源码和原始证据证明。

将此任务设为最高优先级，因为修复真实回归可能比开发新 Kernel 获得更大收益。

Deliverables：

W11_00_BASELINE_FREEZE_MANIFEST.json

W11_00_BASELINE_INTEGRITY_VERIFICATION.json

W11_00_HISTORICAL_PERFORMANCE_RECONCILIATION.csv

W11_00_HISTORICAL_PERFORMANCE_RCA.md

---

# PART V — W11-01：Device-level Profiling & Performance Budget

## 10. 建立完整设备级性能画像

YR-PERF-1.0 仅建立了主要阶段的宿主机计时。

本次必须进一步获得足以支持优化因果归因的 GPU 设备级数据。

首先定位实际执行代码：

- src/generate.h：yue2_generate。
- src/qwen3-lm.h：模型计算图及 KV。
- src/sampling.h：yue2_distribution。
- src/nar.h：nar_solve。
- src/vae.h：vae_ggml_decode_tiled。
- GGML HIP Backend 的实际 MatVec、MatMul、Attention、Graph 和 BLAS Dispatch。

以固定源码中的实际路径及函数名称为准。

## 11. Semantic Decode Profiling

对真实 Q8_0 和 BF16 Decode 逐层拆分：

- LM Head。
- Q Projection。
- K Projection。
- V Projection。
- O Projection。
- Gate Projection。
- Up Projection。
- Down Projection。
- Norm。
- RoPE。
- Attention。
- KV Read/Write。
- Logits Materialization。
- GPU-to-host Transfer。
- Host Sampling。
- Philox RNG。
- Kernel Launch。
- Event Synchronization。
- Stream Synchronization。
- Graph Capture。
- Graph Replay。
- Graph Reset。
- GPU Idle Gap。

采集：

- 每 Token Device Critical-path Time。
- 每 Token Host Wall Time。
- 每 Token Dispatch Count。
- 每 Token Synchronization Count。
- 每 Token Logits Transfer Bytes。
- 每 Token Sampling Time。
- 每阶段实际读取的权重。
- Kernel Shape。
- Tensor Layout。
- Kernel Backend。
- 实际计算精度。

不要把所有 Kernel Duration 直接相加当作端到端时间；异步、重叠和并行执行必须通过时间线或等价证据处理。

## 12. NAR Profiling

记录32个 Midpoint Step 以及64次 Velocity Evaluation 的逐次耗时。

对每个实际 Velocity Graph 分解：

- MatMul/GEMM。
- Attention。
- Norm。
- Activation。
- Conditioning。
- Time Embedding。
- Tensor Layout Conversion。
- Buffer Allocation。
- Graph Build。
- Graph Capture。
- Graph Replay。
- Weight Transfer。
- Host-device Synchronization。
- Solver Update。

回答：

1. 64次 Velocity Evaluation 是否使用相同拓扑？
2. 哪些 Tensor 在每次求值中不变？
3. 哪些时间步相关数据必须重新计算？
4. 是否重复分配工作区？
5. 是否重复上传权重或 Conditioning？
6. 是否重复执行 Layout Conversion？
7. 当前实际 GEMM 路径是否最适合 gfx1151？
8. NAR 是否真正受到量化 Profile 影响？

重点核查 BF16/Q8_0 的 NAR 权重、运行时 Tensor Type 和实际计算精度。

不得依据 Profile 名称假设 NAR 全部使用 Q8_0。

## 13. Profiling 工具与正确计时

优先使用当前 Windows ROCm 栈实际支持的官方 GPU Profiling 工具。

如 Linux ROCm Profiler 不适用，使用：

- HIP Event。
- 经审阅的 GGML Backend Instrumentation。
- Windows ETW/GPU Trace。
- Runtime 内部 Dispatch Receipt。
- 适用的 GPU Performance Counter。
- 其他真实可用的设备诊断工具。

首先验证工具本身。

必须解决或披露：

- Event 非正耗时。
- 未正确同步的计时。
- 多 Stream 归因错误。
- Profiling 开销。
- 日志对 Graph 行为的影响。
- Debug Build 与 Release Build 差异。

正式性能成绩必须使用最小诊断开销的 Release 配置。

用无诊断 A/B 对照量化 Instrumentation Overhead。

如果设备 Counter 不可获得，允许使用有充分控制的 HIP Event 和源码级 Instrumentation，但必须准确描述观测范围。

不得制造不存在的 Profiler 数据。

## 14. Amdahl Performance Budget

对同一历史 Q8 英文工作量：

T ≈ 59.297/S_semantic + 44.279/S_nar + 11.211/S_abc + 3.639/S_vae + 6.798/S_other

其中 S 表示对应阶段相对固定基线的加速倍数。

主要目标：

G1：74.8787秒以内。

G2：37.4393秒以内。

G3：24.9596秒以内。

建议阶段目标：

| Stage | G1 Budget | G2 Budget | G3 Budget |
|---|---:|---:|---:|
| Semantic Decode | 30s | 14s | 9s |
| NAR | 22s | 12s | 8s |
| ABC Decode | 10s | 5s | 3s |
| VAE | 4s | 3.5s | 3s |
| Other | 8s | 2.9s | 1.9s |

以上为目标预算，不是各算子必须达到的验收阈值。

Cold CLI 与 Warm Server 必须分别建立预算，不能将暖机开销直接套用于冷态基线。

根据实测更新优先级。

特别注意：

- 单独优化 Semantic 无法保证达到 G2。
- 单独优化 NAR 无法保证达到 G1。
- VAE 当前仅占约3%时间，不能作为主要性能攻坚方向。
- VAE 正确性仍是 P0。

Deliverables：

W11_01_DEVICE_TIMELINE/

W11_01_SEMANTIC_TOKEN_BREAKDOWN.csv

W11_01_NAR_VELOCITY_PROFILE.csv

W11_01_KERNEL_HOTSPOT_MATRIX.csv

W11_01_INSTRUMENTATION_OVERHEAD.json

W11_01_AMDAHL_PERFORMANCE_BUDGET.json

W11_01_DEVICE_PROFILING_REPORT.md

---

# PART VI — W11-02：Semantic Decode Bottleneck Closure

## 15. Semantic Decode 的五项核心调查

### 15.1 真实 GEMV Shape

从实际执行图和模型权重中提取：

- 每层权重 Shape。
- Batch Size。
- 实际 LM Head Row Range。
- ABC Vocabulary Range。
- Semantic Vocabulary Range。
- EOS Token 范围。
- Weight Type。
- Activation Type。
- Output Type。
- Accumulation Type。
- Tensor Stride。
- Alignment。
- Buffer Location。

特别注意：

184704×2048 是完整 LM Head 历史微基准形状。

YuE2 实际 ABC 和 Semantic 阶段可能只计算特定词表子区间。

必须测量真实分相 LM Head。

不能在完整矩阵上取得较高加速后，直接外推实际模型收益。

### 15.2 Logits Transfer

研究实际 GPU-to-host Logits 回传路径。

确认：

- 是否每 Token 回传整个 LM Head。
- 是否只回传当前相位词表。
- 是否存在多次 Tensor Readback。
- 是否存在隐式 Device Synchronization。
- 是否重复复制到临时主机 Buffer。
- UMA 路径是否仍发生不必要的数据拷贝。
- Transfer 与其他计算是否存在可安全重叠空间。

优化方向必须建立在真实观测之上。

不要因为是 UMA 就假设 CPU/GPU 共享同一个虚拟地址或不存在同步成本。

### 15.3 CPU Sampling

实际审阅 sampling.h 中的 partial_sort、候选筛选、Temperature、TopK、TopP 和 Philox RNG。

确认当前实现究竟启用了哪些采样步骤。

对固定真实 Logits 实施独立采样微基准。

记录：

- Candidate Count。
- Sort Time。
- Softmax Time。
- Distribution Construction。
- RNG Time。
- Transfer Time。
- Synchronization Time。
- Total Sampling Time。

仅当完整 Sampling 路径存在可观收益空间时，开展 GPU Sampling 或融合优化。

### 15.4 GPU Sampling 优化候选

按实际瓶颈选择：

S0：当前 CPU Sampling。

S1：优化 CPU Candidate Selection。

S2：GPU TopK，主机完成剩余采样。

S3：GPU Candidate Filtering + Normalization。

S4：符合原始 RNG 契约的设备端 Sampling。

S5：经过验证的融合方案。

不要求全部实现。

优先选择改动最小、收益明确且数值风险可控的实现。

必须保持：

- 当前有效词表。
- Temperature。
- TopK。
- TopP。
- 采样概率分布。
- EOS 可达性。
- Tie Contract。
- Philox Counter 或实际随机数状态。
- Seed 语义。

如果设备端实现改变随机数消费顺序，不得宣称固定 Seed 的采样轨迹保持一致。

将其作为独立采样实现，单独进行质量与可重复性验收。

### 15.5 Teacher-forced Prefix

建立固定 Prefix 逐 Token 对照。

对每个主要优化记录：

- 输入 Token。
- 实际 Logits。
- TopK Indices。
- TopK Values。
- Argmax。
- Probability Distribution。
- KL/JS divergence，适用时。
- Near-tie 样本。
- First Divergence。
- KV Cache 内容或验证摘要。

需要明确区分：

- 合法浮点误差。
- 近似并列导致的不同选择。
- 错误词表。
- 错误采样概率。
- Stale KV。
- 实际越界或数据损坏。

任何非法 Token 或未经解释的明显分布错误均不得晋级。

Deliverables：

W11_02_SEMANTIC_SOURCE_RCA.md

W11_02_REAL_OPERATOR_SHAPES.json

W11_02_LOGITS_TRANSFER_PROFILE.csv

W11_02_SAMPLING_ABLATION.csv

W11_02_TEACHER_FORCED_PREFIX_PARITY.json

W11_02_SEMANTIC_OPTIMIZATION_PATCHES/

---

# PART VII — W11-03：Author BF16 GEMV Native GGML Integration

## 16. 作者 GEMV 来源与迁移边界

必须使用固定源码：

https://github.com/yiakwy-xpu-ml-framework-team/AMD-sglang-benchmark-fork/pull/5

历史核查 HEAD：

3ec259fc297582d343d5791060aa64b9441e6c51

作者原始 BF16 GEMV 使用：

- 每 Block 128线程。
- 四个 Wave32。
- LDS 输入复用。
- 向量化权重读取。
- FP32 Accumulation。
- BF16 输出。

实际实现以源码为准。

作者 Kernel 在 Windows AOT 独立环境已完成六形状数值复现。

本次重点是实际 GGML 集成，不再无意义地重复同一个独立 AOT 实验。

## 17. GGML Operator Contract Adapter

查明 GGML BF16 MatVec 实际契约。

尤其注意：

作者 Kernel 是 BF16 × BF16 → BF16。

GGML 真实路径可能采用：

BF16 Weight × FP32 Activation → FP32 Output。

必须以实际 Tensor Type 为准。

禁止直接将 FP32 Activation 降为 BF16，并在未验证情况下宣称数值等价。

研究候选：

B0：原始 GGML BF16 GEMV。

B1：作者原始 AOT Kernel，独立参考。

B2：保持 GGML Activation/Output Contract 的适配版本。

B3：针对 gfx1151 实际 Shape 的进一步优化版本。

如 B2 需要新的输入读取、类型转换或累加策略，必须将其视为新 Kernel 版本并重新验证。

## 18. Dispatch Guard

新 Kernel 必须具有明确适用范围。

检查：

- gfx1151。
- BF16 Weight。
- 实际 Activation Type。
- 实际 Output Type。
- Batch Size。
- K Alignment。
- 指针对齐。
- Tensor 连续性。
- Stride。
- Bias。
- Row Offset。
- 分相 LM Head 的 Slice Offset。
- Device Identity。
- HIP Stream。
- Buffer Ownership。
- Address Arithmetic。

特别检查 Windows LLP64 下 long 的宽度。

禁止使用可能溢出的32位地址计算。

对非连续 Tensor、非对齐 Row、特殊 Shape 或不支持的输入，走经过验证的原始 HIP Kernel 或明确拒绝。

不允许静默回退 CPU。

## 19. Numerical Qualification

使用独立参考进行：

- Deterministic Synthetic Input。
- 真实模型权重。
- 真实 Activation Snapshot。
- 极端值。
- 对齐与非对齐。
- Tail Shape。
- 多个真实词表 Slice。
- 非有限值处理。
- Row Offset。
- Guard 负控制。

冻结精度阈值后执行正式测试。

如当前算子契约要求 FP32 输出，必须直接验证 FP32 结果，不得通过 BF16 舍入掩盖错误。

## 20. Performance Qualification

真实形状至少覆盖：

- 实际 ABC LM Head。
- 实际 Semantic LM Head。
- Q/K/V/O Projections。
- Gate/Up。
- Down Projection。

建议重要微基准：

- 20次 Warmup。
- 100次有效计时。
- 3个独立进程。
- 平衡或随机化 Arm 顺序。
- 正确 HIP Event 同步。

分别测量：

- Kernel-only。
- Dispatch-inclusive。
- Conversion-inclusive。
- Full Operator。
- Actual Model Decode。

最终必须提供以下对照：

1. 同输入原始 GGML BF16 与优化 BF16。
2. 固定 Prefix Decode。
3. 自然结束完整歌曲。
4. 实际优化 Kernel 的模型 Dispatch Count。

若作者机制无法超越已有 GGML 实现：

记录 REJECTED_BY_EVIDENCE 或 ALREADY_EQUIVALENT。

不要为了完成任务强行集成较慢 Kernel。

Deliverables：

W11_03_BF16_GEMV_CONTRACT.json

W11_03_BF16_NATIVE_INTEGRATION_PATCHES/

W11_03_BF16_NUMERICAL_PARITY.json

W11_03_BF16_GEMV_ABLATION.csv

W11_03_ACTUAL_MODEL_DISPATCH.json

W11_03_BF16_INTEGRATION_REPORT.md

---

# PART VIII — W11-04：Q8_0 Native GEMV & UMA Bandwidth Optimization

## 21. Q8_0 为主要性能攻坚对象

目前 Q8_0 暖态速度约0.60×实时，高于 BF16 的约0.43×。

因此本次优先争取：

**在 Q8_0 配置上建立 G1 Realtime Candidate，同时推进 BF16 高精度路径优化。**

不能因为 Q8_0 更快就放弃 BF16 质量参考。

## 22. Q8_0 当前实际执行路径

审阅：

- GGML Q8_0 Block Format。
- Scale。
- Packed Quantized Weight。
- Activation Type。
- Dequantization。
- Dot Product。
- FP32 Accumulation。
- Kernel Dispatch。
- Wave-level Reduction。
- Memory Load Pattern。
- Vectorized Access。
- LDS。
- Register Pressure。
- Occupancy。

确认是否使用量化 Activation，以及实际量化语义。

特别注意：

原始研究记录表明 Q8_0 模型仍含有大量 F32 Tensor。

必须按真实算子和 Tensor Type 统计，不允许假设整个模型都是 INT8。

## 23. Roofline 与带宽上限

建立真实主机的：

- GPU Device Memory Copy/Read Bandwidth。
- UMA 共享内存访问带宽。
- CPU 背景负载影响。
- 长短工作量的缓存行为。
- Q8_0 每 Token 实际权重访问量。
- BF16 每 Token 实际权重访问量。
- Kernel 逻辑有效带宽。
- 适用的真实硬件流量 Counter。

256GB/s 仅作为平台标称带宽参考。

不可直接使用它作为实际可用 GPU 带宽。

如果测不到真实 DRAM Traffic，只能报告逻辑有效带宽及独立带宽基准，不得称为真实 DRAM 利用率。

## 24. 优化候选

根据 WP02/W11-01 证据选择：

- 更高效的 Fused Dequantization + MatVec。
- 向量化 Packed Weight Load。
- Scale Reuse。
- Wave32 Reduction。
- gfx1151 实际支持的 Dot Product 指令。
- Q8 Activation Handling。
- 减少重复读取。
- 减少临时 Buffer。
- 真实 Q/K/V Fusion。
- 合理的 Kernel Specialization。
- 对真实 LM Head Slice 的优化。

不允许将完整 Q8 权重长期展开成 BF16 来实现表面加速。

如果探索临时转换，必须把转换、额外内存和实际带宽全部计入总成本。

## 25. 量化数值契约

区分：

A. 同一 Q8_0 权重的原始与优化 Kernel。

B. Q8_0 模型相对 BF16 模型的量化误差。

本任务的 Kernel Correctness 主要验证 A。

B 属于模型质量差异，不允许用于掩盖新 Kernel 的数值缺陷。

建立独立的 Q8 解量化和点积参考。

冻结测试阈值。

覆盖：

- Block Boundary。
- Row Boundary。
- Scale 极值。
- Negative Scale/Value 的实际合法性。
- Tail Shape。
- Pointer Offset。
- Stride。
- 不同真实矩阵形状。
- 长序列 Decode。
- Stale Buffer。
- 不支持条件的 Guard。

## 26. Q8 端到端验收

建立：

Q0：原始 GGML Q8_0。

Q1：优化 Q8_0 MatVec。

Q2：Q1 + 合格 Sampling Optimization。

Q3：Q2 + 合格 Graph/Attention Configuration。

必须分别测量每项增量收益。

主要结果：

- ABC tok/s。
- Semantic tok/s。
- Decode ms/token。
- Per-token Transfer。
- Per-token Sync。
- Kernel Effective Bandwidth。
- Fixed-workload Speedup。
- Natural-generation E2E。
- Actual Audio Duration。
- 数值及质量资格。

Deliverables：

W11_04_Q8_OPERATOR_CONTRACT.json

W11_04_Q8_NATIVE_KERNEL_PATCHES/

W11_04_Q8_NUMERICAL_PARITY.json

W11_04_UMA_ROOFLINE.json

W11_04_Q8_GEMV_ABLATION.csv

W11_04_Q8_MODEL_DECODE_COMPARISON.csv

W11_04_Q8_OPTIMIZATION_REPORT.md

---

# PART IX — W11-05：NAR Flow Matching Bottleneck Closure

## 27. NAR 是本次第二个核心攻坚方向

历史 Q8_0 英文样本：

NAR Solve = 44.279秒。

32 Midpoint Steps。

64 Velocity Evaluation。

平均每次 Velocity Evaluation 对应约691.86ms 的求解器宿主机耗时。

该均值包含求解器更新、Host Work 和实际 GPU 计算，不等同单个纯设备 Kernel 的耗时。

本次首要预算：

NAR ≤22秒，对应同一固定工作量约2×加速。

重点突破预算：

NAR ≤12秒。

上述为研究目标，必须通过真实执行确定能否达到。

## 28. 固定 NAR Reference

冻结实际：

- Semantic Tokens。
- Conditioning。
- Initial Noise。
- Noise Seed。
- Latent Shape。
- Solver Type。
- Step Schedule。
- Time Embedding。
- Weight Revision。
- Runtime Precision。
- 32 Midpoint Steps。
- 64 Velocity Evaluations。

保存原始完整 NAR 输出 Latent。

建立逐 Step Reference：

- State before step。
- First Velocity。
- Midpoint State。
- Second Velocity。
- Updated State。
- Actual Time。
- Actual Device/backend。
- Tensor finite check。

大型中间 Tensor 可保存在本地授权证据目录，公开仓仅提交摘要和必要的脱敏结果。

## 29. NAR 实际性能 RCA

逐项验证以下假设：

H1：GEMM 计算效率不足。

H2：Attention 路径效率不足。

H3：每次 Velocity Evaluation 重复构建计算图。

H4：重复申请和释放临时 Buffer。

H5：重复计算可安全缓存的 Conditioning。

H6：重复搬运权重。

H7：重复进行 Tensor Layout Conversion。

H8：多个不必要的 Host/Device Synchronization。

H9：Graph Capture 频繁失效。

H10：实际 Compute Precision 与 gfx1151 的高效计算路径不匹配。

H11：当前 Shape 未命中合适的 BLAS/MatMul Dispatch。

每个假设必须包含：

- Actual Observation。
- Source Location。
- Controlled Experiment。
- Counterfactual Control。
- Measured Impact。
- Numerical Impact。
- Conclusion。

禁止把猜测写成已确认根因。

## 30. NAR GEMM 优化

提取真实 MatMul/GEMM Shape。

研究当前：

- GGML Native MatMul。
- hipBLAS。
- rocBLAS。
- hipBLASLt。
- 实际其他可用实现。

不得因 DLL 已加载就声称该实现实际参与 NAR。

需要实际函数 Dispatch 或等价证据。

对真实 Shape 比较可用的候选 Kernel。

保留：

- 相同 Weight。
- 相同 Activation。
- 相同 Output Shape。
- 相同有效精度。
- 相同计算工作量。
- 正确同步。

如果需要改变 Accumulation Precision：

将其作为独立精度实验，并先完成数值资格。

不能默认为更低精度必然可接受。

## 31. NAR Graph & Buffer Reuse

研究64次 Velocity Evaluation 中不变的资源。

候选优化：

- Weight Residency。
- Persistent Scratch Buffer。
- Arena Reuse。
- Graph Topology Reuse。
- 合法的 HIP Graph Replay。
- Conditioning Cache。
- Static Tensor Reuse。
- 减少 Shape Rebuild。
- 避免重复 Layout Conversion。
- 合并可安全合并的内存操作。
- 减少不必要同步。

严格防止缓存污染。

必须验证：

- 不同 Noise。
- 不同 Time Step。
- 不同 Conditioning。
- 不同 Semantic Token。
- 不同歌曲长度。
- 不同 Job。
- 同一进程连续请求。
- 请求取消和重启。

缓存仅允许复用语义上确实不变的数据。

不得将 Time-dependent Activation 错误当作常量。

## 32. NAR Operator Fusion

对真实热点选择最小融合方案，例如：

- Norm + 后续可安全融合的操作。
- Elementwise Activation。
- Residual Add。
- Solver State Update。
- Time Embedding 相关重复操作。

不预设某种 Fusion 必然有收益。

必须计入：

- Register Pressure。
- Occupancy。
- Additional Workspace。
- Kernel Launch Reduction。
- Memory Traffic Reduction。
- Numerical Difference。

对融合前后使用固定输入进行独立数值验证。

## 33. NAR Ablation

| Arm | 配置 |
|---|---|
| N0 | 原始 NAR |
| N1 | GEMM Optimization |
| N2 | Attention Optimization |
| N3 | Buffer/Allocation Reuse |
| N4 | Graph Reuse |
| N5 | Conditioning/Static Tensor Reuse |
| N6 | Operator Fusion |
| N7 | 合格优化的最佳组合 |

每个 Arm 只允许引入已声明的单一因素。

实际无收益或不适用的 Arm 可以关闭，但必须保留证据。

对存在交互的因素再进行必要组合实验。

## 34. NAR Numerical Closure

逐 Step 比较：

- First Velocity。
- Midpoint State。
- Second Velocity。
- Final State。
- Final Latent。

记录：

- Max Absolute Error。
- Relative Error。
- RMSE。
- Cosine Similarity，适用时。
- NaN/Inf。
- State Norm。
- Error Accumulation across Steps。
- First Divergence。

最终将基线与优化 Latent 分别送入同一经过验证的 VAE。

比较完整 PCM。

必须证明性能优化没有产生未经接受的累积数值误差。

## 35. NAR 长度覆盖

至少使用固定输入覆盖对应：

- 30秒级。
- 60秒级。
- 120秒级。
- 180秒级。
- 300秒级。

以实际模型 frame rate 和 Latent Shape 构建输入。

这些是固定输入工作量测试，不代表已经具备精确歌曲时长控制。

记录不同长度下：

- NAR Chunk Count。
- 实际积分步数。
- 实际 Velocity Evaluation 数量。
- Per-step Cost。
- Total NAR Cost。
- Memory。
- Graph Rebuild。
- OOM。
- Long-shape Stability。

Deliverables：

W11_05_NAR_FROZEN_REFERENCE.json

W11_05_NAR_VELOCITY_OPERATOR_PROFILE.csv

W11_05_NAR_ROOT_CAUSE_HYPOTHESIS_MATRIX.json

W11_05_NAR_OPTIMIZATION_PATCHES/

W11_05_NAR_STEP_NUMERICAL_PARITY.json

W11_05_NAR_FIXED_WORKLOAD_ABLATION.csv

W11_05_NAR_LONG_SHAPE_BENCHMARK.csv

W11_05_NAR_ROOT_CAUSE_AND_CLOSURE_REPORT.md

---

# PART X — W11-06：VAE Numerical Defect Root-cause Closure

## 36. 本项是强制正确性 P0

当前 YP-G14 为 FAIL。

不得因为 VAE 仅占端到端耗时约3%，而降低其数值缺陷处理优先级。

本任务目标：

**完整解释短窗口与整窗口 PCM 差异的根因，实施源码级修复，并通过冻结的数值契约重新验核。**

## 37. 复现原始 RED

使用 YR-PERF-1.0 固定525帧 Latent。

输入生成公式：

((((i × 73 + 11) mod 251) − 125) / 512)

以原始实际 Tensor Layout 和数据序列为准。

历史输入 SHA256：

7b51d527d01df4265de23306a588b61a0751cddc8be4c3589b43e3f3934324c4

确认：

- 相同 VAE 权重。
- 相同模型变体。
- 相同 Latent。
- 相同 Runtime Weight Conversion。
- 相同 Tile Core。
- 相同 Halo。
- 相同输出格式。
- 相同 BLAS 配置。

先复现历史缺陷。

如果当前版本无法复现，必须解释实际环境或源码差异。

不能仅因为一次未复现就声称问题已经修复。

## 38. 首个数值分歧定位

从 vae.h 的实际加载和执行逻辑开始。

重点研究：

- GGUF F32 Weight。
- Runtime F16 Weight Conversion。
- Activation F32。
- ConvTranspose Lowering。
- GEMM。
- col2im_1d。
- Padding。
- Receptive Field。
- Tile Crop。
- Tile Core。
- Halo。
- Last Window Shape。
- BLAS Dispatch。
- GEMM Compute Type。
- Accumulation Order。

实现可选逐层 Activation Capture。

对比：

Tiled Short-window。

Untiled Full-window。

Full-context Crop。

对齐对应有效区域。

必须定位：

- First Divergent Layer。
- First Divergent Operator。
- First Divergent Element。
- 对应 Tensor Shape。
- 实际 GEMM 参数。
- 实际 Compute Type。
- 输入输出 Layout。
- 后续误差放大路径。

禁止只比较最终 WAV 文件后便猜测底层根因。

## 39. 正交控制实验

建立至少以下实验轴：

### Axis A — Context

- Full context。
- Short context。
- 增大 Halo。
- 相同有效 Receptive Field。
- Full-context Crop。

目标：

分离上下文边界与真正算术差异。

### Axis B — Shape

- 原始 Full-window Shape。
- 原始 Short-window Shape。
- 固定 Shape 的 Padding。
- 等语义有效区域对齐。

目标：

判断是否由 Shape-dependent Dispatch 导致。

Padding 必须首先证明语义等价，不能默认零填充始终不影响模型。

### Axis C — Weight Precision

- 原始运行时 F16 Weight。
- 可执行的 F32 Weight Reference。
- 相同权重数值在不同存储格式下的明确对照。

目标：

分离加载时精度转换与 BLAS 计算误差。

### Axis D — Compute Precision

- Default HIP BLAS。
- 显式 FP32 Compute。
- 实际可用的其他严格参考实现。

必须记录底层实际采用的 Compute Type，不能仅记录环境变量。

### Axis E — Backend

- Native HIP。
- CPU Independent Reference。
- 适用时的独立单算子高精度参考。

### Axis F — Graph

- Graph On。
- Graph Off。

在其他条件相同的情况下验证 Graph 是否真正相关。

## 40. 单算子 Minimal Reproducer

一旦定位首个异常算子：

抽取可复现的最小实际输入。

要求：

- Exact Tensor Inputs。
- Actual Operator。
- Full Shape。
- Short Shape。
- Stride。
- Compute Type。
- Runtime。
- HIP Device Identity。
- Reference Output。
- Actual Output。
- Expected Contract。

独立复现实际差异。

判断缺陷归属：

- yue2.cpp 图构建。
- GGML Tile/Crop。
- GGML MatMul Dispatch。
- HIP BLAS 精度选择。
- rocBLAS/hipBLAS 实现。
- 合法但影响既定契约的浮点计算顺序。

如果最终属于预期的浮点非结合性，而非底层库实现缺陷：

必须提供充分因果证据。

不能为了提交上游 Issue 而错误归责给 ROCm。

## 41. 修复候选

根据根因选择：

V1：修复 Tile Context 或 Crop。

V2：修复 Shape-dependent GEMM Dispatch。

V3：对特定 VAE 算子绑定经过验证的 Compute Precision。

V4：修复 Weight Conversion。

V5：引入数值稳定的替代 Kernel。

V6：必要时采用经过验证且具有可接受资源成本的安全解码路径。

尽量局部修复。

不允许将全局 GGML_CUDA_CUBLAS_COMPUTE_TYPE=f32 作为未经评测的最终解决方案，因为它可能影响 Semantic、NAR 和全局性能。

如果需要强制 FP32，应优先研究作用域明确的 VAE-specific Precision Policy。

必须验证该策略不会泄露到其他任务或其他计算阶段。

## 42. VAE 严格门禁

保留历史严格逐位 Tiled/Untiled Equality Gate。

原始 FAIL 不能被覆盖。

若修复实现严格逐位一致：

建立新版本 RED → GREEN 证据。

若经源码级 RCA 证明跨 Shape 浮点计算无法合理保证逐位一致：

保留原始 Strict Gate 的实际结果。

可以提出独立的 Toleranced Audio-equivalence Gate，但必须：

1. 由独立审阅者批准新契约。
2. 在正式验证前冻结阈值。
3. 使用独立 FP32/FP64 或其他适当参考。
4. 覆盖局部和全局数值误差。
5. 覆盖可听接缝及声音失真。
6. 包含真实人工盲听或适用的独立听感验证。
7. 不允许事后根据已观察误差制定恰好能够通过的阈值。

未取得批准时：

继续保留 YP-G14 FAIL，并将替代门禁标为 PROPOSED 或 REVIEW_PENDING。

## 43. VAE Regression Matrix

至少覆盖：

- 25帧。
- 511帧。
- 512帧。
- 513帧。
- 525帧。
- 1023帧。
- 1024帧。
- 1025帧。
- 多 Tile 长音频。
- 不同最后 Tile 长度。
- 真实音乐 Latent。
- 随机但可复现的 Latent。
- 边界幅值和不同能量范围。

验证：

- PCM Max Abs Error。
- RMSE。
- SNR。
- Segment-local Error。
- Tile Seam。
- Sample Count。
- Stereo Channel Order。
- Finite Values。
- Clipping。
- Unexpected Silence。
- Frequency-domain Difference。
- Actual Decode Time。
- Peak Memory。

保留真实反例。

禁止通过全局平均误差掩盖局部接缝错误。

Deliverables：

W11_06_VAE_ORIGINAL_RED_REPRODUCTION.json

W11_06_VAE_LAYERWISE_DIVERGENCE.json

W11_06_VAE_CAUSAL_CONTROL_MATRIX.csv

W11_06_VAE_MINIMAL_REPRODUCER/

W11_06_VAE_FIX_PATCHES/

W11_06_VAE_RED_GREEN_REGRESSION.json

W11_06_VAE_NUMERICAL_GATE_ADJUDICATION.json

W11_06_VAE_ROOT_CAUSE_CLOSURE_REPORT.md

---

# PART XI — W11-07：Graph, Attention & Sampling Configuration Qualification

## 44. Graph 不再作为默认必然加速项

根据已有无日志配对实验：

Graph Off 取得约2.58%端到端收益。

但目前只有单对无诊断实验，不能直接推广。

建立：

G0：原始 Graph On。

G1：Graph Off。

G2：按生成阶段分别配置 Graph。

G3：优化 Capture/Replay/Rebuild。

针对：

- ABC。
- Semantic。
- NAR。
- VAE。

分别确认 Graph 是否实际有收益。

重点调查12次历史 Warmup Reset 的原因。

记录：

- Graph Signature。
- Dynamic Shape。
- Capture Count。
- Replay Count。
- Reset Count。
- Rebuild Reason。
- Capture Cost。
- Replay Cost。
- Cache Size。
- Memory。
- KV Integrity。
- Runtime Stability。

采用平衡顺序进行重复实验。

如某一阶段 Graph Off 更快且正确性更好，可以形成阶段级配置，不必追求全局 Graph On。

如当前 Runtime 仅支持全局 Graph 开关：

先验证全局策略，再研究可维护的阶段级控制。

## 45. Attention

对实际热点选择：

- GGML Native Attention。
- GGML Flash Attention。
- gfx1151 Optimized Attention。
- 当前真实可用的其他 HIP 实现。

必须对照：

- 相同 Query/Key/Value。
- 相同 KV Cache。
- 相同 Mask。
- 相同 Precision。
- 相同 Context Length。
- 相同 Workload。

覆盖：

- ABC Prefill。
- Semantic Decode。
- NAR Attention。
- 长 Context。
- GQA。
- 非整齐长度。
- Causal Mask。
- 适用的非 Causal Attention。

重点防止：

- Future-token Leakage。
- Stale KV。
- 错误 Mask。
- 不正确的 KV Rollover。
- 动态长度缓存污染。

## 46. Fast TopK

阅读作者：

https://github.com/yiakwy-xpu-ml-framework-team/flash-float-jit-kernels/pull/38

固定历史 HEAD：

f475f82c27c120d11f1f58e0123a5bce030246e7

注意 PR #38 的 gfx1151 TopK 贡献与 PR #5 的 BF16 GEMV 贡献应分别归因。

只有 W11-02 证明 Sampling 是重要瓶颈时，才投入较大精力移植 Fast TopK。

必须覆盖历史 span > 255 的静默排序错误。

验证：

- 实际词表区间。
- Logit Span。
- Tie。
- Negative Values。
- NaN/Inf。
- 非连续输入。
- Guard。
- Workspace 生命周期。
- 多 Stream。
- 完整 Wrapper 性能。

不允许只测 Kernel-only 而忽略转换、Guard、排序和同步开销。

没有端到端净收益的优化保持 Research-only 或 Reject。

Deliverables：

W11_07_GRAPH_RESET_RCA.md

W11_07_STAGE_GRAPH_ABLATION.csv

W11_07_ATTENTION_BACKEND_PARITY.json

W11_07_KV_LIFECYCLE_REGRESSION.json

W11_07_TOPK_WRAPPER_QUALIFICATION.json

W11_07_RUNTIME_CONFIGURATION_DECISION.md

---

# PART XII — W11-08：PyTorch hipErrorInvalidImage Bounded RCA

## 47. 独立参考后端故障

历史证据：

- PyTorch Tensor Allocation：成功。
- 首次 fill_()：hipErrorInvalidImage。
- 显式 System32 HIP DLL Preload：hipLaunchKernel，0xc0000005。
- Standalone AOT Probe：PASS。
- GGML Native HIP：PASS。

目前只能确认：

PyTorch 在该主机和软件组合上的设备 Kernel 执行失败。

不能直接确认驱动、编译器或 PyTorch 哪一方是最终根因。

## 48. 有界 RCA

核查：

- PyTorch Wheel Revision。
- 实际 ATen Kernel。
- Wheel 内 Code Object。
- gfx1151 Target。
- AMDGPU ELF Flags。
- Code Object Version。
- HIP Runtime ABI。
- DLL Load Order。
- Wheel Runtime 与 System32 Runtime。
- Driver Compatibility。
- 实际 Kernel Launch Parameters。

获取当前适用 AMD 官方支持矩阵和对应 Wheel 构建信息。

建立最小：

- Tensor Allocation。
- fill_。
- Elementwise Add。
- MatMul。
- 独立 AOT 对照。

仅在合法隔离环境中尝试已知兼容的软件组合。

禁止：

- 替换 System32 DLL。
- 无条件强制加载不同版本 HIP Runtime。
- HSA_OVERRIDE_GFX_VERSION。
- 非受控 Driver Downgrade/Upgrade。
- 修改 Windows 安全策略。

如果存在实际源码级修复：

建立 RED → GREEN。

如果需要机主安装驱动、升级 SDK 或重启：

提交准确阻塞及官方依据。

本项是独立参考后端工作，不得无限消耗 Semantic/NAR 的主要研发预算。

在缺少进一步授权或证据时及时封存，状态为 BLOCKED 或 ROOT_CAUSE_NOT_ESTABLISHED。

Deliverables：

W11_08_TORCH_MINIMAL_REPRODUCER.py

W11_08_TORCH_CODE_OBJECT_AUDIT.json

W11_08_TORCH_DLL_COMPATIBILITY_MATRIX.json

W11_08_TORCH_ROOT_CAUSE_REPORT.md

---

# PART XIII — W11-09：C0/C1 Integration & Controlled End-to-End Ablation

## 49. 形成实际优化组合

只有已经通过对应正确性门禁的优化，才可进入候选组合。

C0：BF16 Quality Candidate。

C1：Q8_0 Performance Candidate。

不强制要求每个优化都被采用。

最终 C0/C1 可以包含：

- 已合格的 GEMV。
- 已合格的 Sampling。
- 已合格的 NAR 优化。
- 已合格的 Graph Strategy。
- 已合格的 Attention。
- 已合格的 VAE 修复。

未通过正确性门禁的模块不得默认开启。

如果 VAE 严格正确性尚未关闭，只能建立明确标识的性能实验配置或独立合格的安全解码路径，不能签发完整产品候选 GO。

## 50. 消融实验

| Arm | 配置 | Purpose |
|---|---|---|
| A0 | 原始 BF16 | 高精度基线 |
| A1 | 原始 Q8_0 | 量化基线 |
| S-BF | A0 + 合格 Semantic Optimization | BF16 Decode 收益 |
| S-Q8 | A1 + 合格 Semantic Optimization | Q8 Decode 收益 |
| N-BF | A0 + 合格 NAR Optimization | BF16 NAR 收益 |
| N-Q8 | A1 + 合格 NAR Optimization | Q8 NAR 收益 |
| SN-BF | A0 + Semantic + NAR | 组合交互 |
| SN-Q8 | A1 + Semantic + NAR | 组合交互 |
| C0 | BF16 最优合格组合 | Quality Candidate |
| C1 | Q8 最优合格组合 | Performance Candidate |

对 VAE 修复和其他 Runtime 配置分别做单因素增量测量。

不能把所有优化同时打开后，将最终总收益归因给某个 Kernel。

## 51. 不同层次的实验规模

### Level 1 — Operator Microbenchmark

主要热点：

- 20次 Warmup。
- 100次有效计时。
- 3个独立进程。

较重算子可提前冻结合理的不同重复次数。

### Level 2 — Fixed-workload Stage Benchmark

Semantic：

- 固定 Token Prefix。
- 固定 Decode Step。
- 多个实际 Context。

NAR：

- 固定真实 Latent/Noise/Conditioning。
- 32 Steps。
- 64 Velocity Evaluation。
- 代表性长度。

建议主要候选至少3个独立进程、每进程至少3次有效重复。

### Level 3 — Complete-song Performance

使用原 A0-en、A0-zh、A1-en、A1-zh 输入。

每个最终候选建立同精度配对对照。

建议主要配置：

- 每个适用场景至少3次独立进程冷态。
- 至少10次暖态请求。

在性能合理后增加样本，以支持更稳定的 P95 估计。

小样本 P95 必须披露不确定性。

不能只选择最佳一次结果。

### Level 4 — Bounded Music Quality Smoke

暂不执行完整96候选实验。

在原先冻结的12组原创任务中，提前选择：

- 中文2组。
- 英文2组。
- 至少覆盖两种歌词规模。
- 多种风格。
- 每组2个固定 Seed。

形成：

4 prompts × 2 seeds × 4 arms = 32个候选。

四个 Arm：

A0、A1、C0、C1。

在实际生成前冻结名单和评价契约。

优先复用身份完全匹配且原始证据有效的基线音频。

不得复用其他配置、其他 Seed 或未经验证的历史结果。

该32候选只用于早期质量风险筛查，不足以证明正式音乐质量非劣效性。

若 C0/C1 尚未通过前置正确性门禁：

相应槽位记录 NOT_RUN 或 BLOCKED。

不为完成数量而运行已知不合格配置。

### Level 5 — Official WildSongBench

本次不启动192×2的全量384候选音乐生成及五指标正式实验。

保留原先冻结的96候选质量实验名册。

待本 Mission 建立合格性能候选并关闭 VAE 正确性问题后，再启动独立质量 Qualification。

不允许使用 Linux 历史五指标代替 Windows 成绩。

## 52. 完整歌曲约束

正式性能候选必须验证：

- 完整 ABC。
- 完整 Semantic。
- 双 EOS。
- 实际32个 NAR Step。
- 实际64次 Velocity Evaluation/Chunk。
- 完整 VAE。
- 可解码音频。
- 实际音频时长。
- 音频有效性。
- 实际模型、精度及 GPU 身份。

所有失败、截断和异常样本保留。

无法自然结束的样本不能用于证明完整歌曲达到实时目标。

Deliverables：

W11_09_CANDIDATE_RUNTIME_MANIFESTS/

W11_09_FROZEN_ABLATION_PROTOCOL.json

W11_09_FIXED_WORKLOAD_ABLATION.csv

W11_09_NATURAL_GENERATION_ABLATION.csv

W11_09_COMBINED_OPTIMIZATION_ATTRIBUTION.json

W11_09_BOUNDED_QUALITY_ROSTER.json

W11_09_BOUNDED_QUALITY_RECEIPTS.jsonl

W11_09_CANDIDATE_SELECTION_REPORT.md

---

# PART XIV — W11-10：Realtime Qualification, Reliability & Evidence Assurance

## 53. 统一 RTF

RTF = Client End-to-End Generation Seconds / Actual Audio Seconds

Realtime Speed = Actual Audio Seconds / Client End-to-End Generation Seconds

必须分别报告：

- Cold CLI RTF。
- Warm Server RTF。
- Model Loading Time。
- First Request Time。
- Warm P50/P95。
- Fixed-workload Speedup。
- Actual Audio Duration。
- Natural Completion。
- Actual Decode Token Count。

不能将 Server-only latency 冒充用户端到端耗时。

不能将固定预算截断音频的 RTF 冒充完整歌曲性能。

## 54. 性能等级

| Level | 暖机端到端 RTF | 实时速度 |
|---|---:|---:|
| G1 | ≤1.0 | ≥1× |
| G2 | ≤0.5 | ≥2× |
| G3 | ≤1/3 | ≥3× |

主要性能目标：

优先使 Q8_0 Candidate 达到 G1。

在确认真实优化收益后冲击 G2。

G3 为探索目标。

不得因预期目标没有达到而修改样本、计时边界或质量契约。

### 54.1 Scoped Performance Evidence

必须区分：

- SINGLE_CASE_REALTIME_OBSERVED。
- FIXED_WORKLOAD_SPEEDUP_ESTABLISHED。
- MULTI_PROMPT_REALTIME_CANDIDATE。
- QUALIFIED_REALTIME_PROFILE。

单个样本达到 RTF ≤1.0，只能证明该样本取得实时结果。

正式多样本资格必须建立预先冻结的：

- 语言及歌曲规模范围。
- 样本数量。
- 完整性门禁。
- RTF P50 门禁。
- RTF P95 门禁。
- 失败率。
- 数值正确性。
- 音乐质量范围。

建议主要适用范围的实时性能资格要求 P50 与预先定义的 P95 门禁均满足相应等级。

样本量不足时，保持 PERFORMANCE_CANDIDATE，而非正式产品资格。

## 55. 稳定性回归

针对最终候选执行有界稳定性测试。

重点覆盖：

- 冷启动。
- 暖进程。
- 连续不同请求。
- 重复相同 Seed。
- 不同歌曲长度。
- 不同 Context。
- Graph Cache。
- NAR Buffer Reuse。
- VAE 多 Tile。
- 取消后重新执行。
- 长任务。
- 可控内存压力。

优先完成至少10次连续完整生成的候选回归。

如果资源和时间允许，扩展至30次正式稳定性测试。

可以复用符合相同预登记契约的性能实验请求，避免重复消耗 GPU。

所有运行必须计入真实分母。

未完成30次时不得签发原 YR-PERF-1.0 的30请求稳定性 GO。

## 56. 优化后的资源生命周期

检查：

- GPU Memory Allocated。
- UMA Working Set。
- Allocator Reservation。
- Graph Cache。
- Buffer Reuse。
- Process Restart。
- Cancellation。
- Job Isolation。
- Stale Output。
- Unexpected Worker。
- 未完成的写入。
- 实际资源释放。

注意：

Allocator Cache 并不等同内存泄漏。

必须通过稳定工作量重复、进程退出及资源释放证据区分。

## 57. Runtime Manifest 一致性

每个 C0/C1 Candidate 必须绑定：

- Source SHA。
- Upstream SHA。
- Patch Manifest。
- Compiler。
- HIP Runtime。
- Driver。
- Device Identity。
- Binary SHA256。
- Model SHA256。
- Quantization。
- GEMV Policy。
- Sampling Policy。
- Attention Policy。
- Graph Policy。
- NAR Solver。
- NAR Steps。
- VAE Policy。
- Compute Precision。
- Known Limitations。

Build、Install、Generate、Benchmark、Verify 和 Resume 必须使用同一配置身份。

严禁再次出现安装了某个 Profile，实际运行却调用另一个 Profile 的问题。

## 58. Independent Evidence Auditor

在已有：

scripts/yr_perf_1_0/audit_observations.py

基础上新增版本化独立审计能力。

审计器必须尽可能从实际原始证据重新派生：

- 实验名册。
- Attempt 数量。
- 成功/失败。
- 完整歌曲。
- GPU Identity。
- Kernel Dispatch。
- Actual Steps。
- Velocity Evaluation。
- RTF。
- Stage Time。
- Paired Speedup。
- Numerical Gate。
- VAE Gate。
- 最终性能资格。

不能只信任由 Benchmark Runner 写入的 PASS 字符串。

## 59. Mandatory Mutation Assurance

至少覆盖以下错误注入：

M01：将32实际积分步篡改为16，但请求字段仍为32。

M02：删除部分 Velocity Evaluation。

M03：伪造双 EOS。

M04：将截断音频标为完整歌曲。

M05：篡改实际音频时长。

M06：将 Kernel-only latency 冒充 E2E。

M07：将未同步 HIP Event 作为正式计时。

M08：BF16/Q8 标签互换。

M09：旧 Profile Receipt 被新 Profile 接受。

M10：错误 gfx 架构被接受。

M11：CPU/Vulkan fallback 被标为 HIP。

M12：删除失败样本。

M13：减少固定 Token 工作量。

M14：减少实际 NAR 工作量。

M15：修改 Sampling Config 后冒充同契约实验。

M16：篡改 VAE PCM Error。

M17：隐藏 VAE Tile Seam 失败。

M18：将拟议容差门禁冒充已批准门禁。

M19：把单样本实时成绩冒充完整 Profile 资格。

M20：将旧 Commit CI 冒充最新 HEAD CI。

M21：将独立 AOT Kernel 成绩冒充 GGML 集成成绩。

M22：将未执行的质量实验标为 PASS。

M23：将其他硬件或 Linux 历史实验标为 Windows 结果。

M24：Graph Reuse 导致 Stale KV 或 Stale Output 时错误接受。

必须保留：

- Pristine Control。
- 实际 Mutation Injection。
- 注入前后 Fingerprint。
- Expected Violation Code。
- Actual Violation Code。
- Auditor Execution Result。
- 原始证据未修改证明。

Harness Exception 不得计为 KILLED。

如果 Pristine Control 失败，该轮 Mutation 结果不得作为可靠资格。

Deliverables：

W11_10_REALTIME_QUALIFICATION_MATRIX.csv

W11_10_STABILITY_RECEIPTS.jsonl

W11_10_RUNTIME_MANIFEST_VERIFICATION.json

W11_10_INDEPENDENT_EVIDENCE_AUDIT.json

W11_10_MUTATION_MATRIX.json

W11_10_ORIGINAL_EVIDENCE_POST_VERIFICATION.json

W11_10_QUALIFICATION_REPORT.md

---

# PART XV — Task Priority & Execution Waves

## 60. Wave 0 — Freeze, Reconciliation and Profiling

执行：

W11-00。

W11-01。

输出：

- 历史性能差距解释。
- 真实设备级热点。
- 更新后的优化预算。
- 实际瓶颈优先级。

不允许在缺乏真实瓶颈数据时直接大规模修改 Kernel。

## 61. Wave 1 — Semantic Decode Attack

执行：

W11-02。

W11-03。

W11-04。

优先：

- Q8_0 真实 MatVec。
- BF16 实际算子契约适配。
- 分相 LM Head。
- Logits Transfer。
- CPU Sampling。
- 同步和 Launch Overhead。

每取得一个正确且有净收益的优化：

立即进行源码级测试、证据保存和独立配对实验。

不需要等所有 Semantic 优化结束后才开始 NAR 研究。

## 62. Wave 2 — NAR Attack

执行 W11-05。

优先关闭实际时间贡献最大的 Velocity Graph 热点。

始终保持32 Midpoint Steps 和实际工作量。

根据真实证据选择：

- GEMM。
- Attention。
- Graph。
- Buffer。
- Conditioning Cache。
- Fusion。

避免无明确收益的全量重构。

## 63. Wave 3 — Correctness Closure

执行：

W11-06。

W11-07。

VAE 是强制 P0，应在 Wave 0 后尽早开展固定输入 RCA，而不是等全部性能优化完成。

Graph、Attention 和 TopK 根据实际热点有条件开展。

W11-08 可以作为有界独立工作流插入合适时段，但不得阻塞主线。

## 64. Wave 4 — Candidate Integration

执行 W11-09。

生成 C0/C1 候选。

执行固定工作量、完整歌曲及32候选有界质量 Smoke。

不满足前置门禁的候选不得进入后续资格。

## 65. Wave 5 — Realtime Qualification and Delivery

执行 W11-10。

完成：

- Realtime 性能分级。
- 数值资格。
- 稳定性。
- 证据独立审计。
- Mutation。
- 安全扫描。
- GitHub 交付。
- GPU 释放。

## 66. Stop-loss Discipline

针对每个候选优化：

1. 证明存在实际瓶颈。
2. 建立最小可证伪实验。
3. 优先完成固定输入验证。
4. 进行真实 Kernel/Operator 对照。
5. 确认净收益。
6. 再进行模型集成。
7. 再进行完整歌曲生成。

如果固定输入正确性失败，不允许继续大规模歌曲实验。

如果完整算子路径没有实际净收益，优先停止该机制的产品晋级工作。

如果多次受控实验确认某项机制收益极小，则把资源投入更大的真实热点。

不要重复执行相同失败实验而没有新的根因假设。

每项被放弃的优化都需要保留负面证据和原因。

证明某项优化不适用于 gfx1151，同样是有效科研成果。

---

# PART XVI — Qualification Gates

## 67. 新增 YR-PERF-1.1 后继门禁

不要修改历史 YR-PERF-1.0 判决。

新增版本化资格账本。

| Gate | Mandatory Predicate |
|---|---|
| YP11-G01 | 原始双精度基线完整封存 |
| YP11-G02 | 历史 Windows 性能差异核验 |
| YP11-G03 | 真实 gfx1151 Device-level Profiling |
| YP11-G04 | Semantic 时间归因 |
| YP11-G05 | BF16 GEMV 实际算子契约 |
| YP11-G06 | BF16 GEMV 数值及集成正确性 |
| YP11-G07 | BF16 GEMV 固定工作量实际收益 |
| YP11-G08 | Q8 GEMV 数值正确性 |
| YP11-G09 | Q8 GEMV 固定工作量实际收益 |
| YP11-G10 | Sampling/Logits/KV 正确性 |
| YP11-G11 | NAR 实际热点归因 |
| YP11-G12 | NAR 32步及64次求值契约 |
| YP11-G13 | NAR 逐步数值正确性 |
| YP11-G14 | NAR 固定工作量实际收益 |
| YP11-G15 | VAE 原始 RED 复现 |
| YP11-G16 | VAE 首个分歧及根因确认 |
| YP11-G17 | VAE 修复及正式数值门禁 |
| YP11-G18 | Graph/Attention/KV 生命周期 |
| YP11-G19 | C0 BF16 Candidate |
| YP11-G20 | C1 Q8 Candidate |
| YP11-G21 | 完整歌曲自然结束资格 |
| YP11-G22 | G1 Realtime |
| YP11-G23 | G2 Realtime |
| YP11-G24 | G3 Realtime |
| YP11-G25 | 有界音乐质量 Smoke |
| YP11-G26 | 稳定性及资源生命周期 |
| YP11-G27 | Independent Evidence Audit |
| YP11-G28 | Mutation Assurance |
| YP11-G29 | Security & License |
| YP11-G30 | Exact-head CI |
| YP11-G31 | Engineering Promotion Candidate |
| YP11-G32 | Independent Acceptance |

允许：

PASS

FAIL

PARTIAL

NOT_RUN

NOT_APPLICABLE

NOT_ESTABLISHED

BLOCKED

REVIEW_PENDING

科研任务完成和性能假设成立必须分开。

例如：

BF16 GEMV 经过真实研究后发现不比原始 GGML 更快，可以关闭研究任务，但其性能收益门禁不能标记 PASS。

G2/G3 未达到不自动否定 G1 的真实成果。

完整官方五指标和96候选正式质量实验保留为后续任务。

不得通过本次32候选 Smoke 签发正式产品音乐质量 GO。

---

# PART XVII — Evidence, Source Delivery & GitHub

## 68. 目录

建议新增：

research/windows_gfx1151/yr_perf_1_1/

reports/windows_gfx1151_yr_perf_1_1/

patches/yr_perf_1_1/

scripts/yr_perf_1_1/

tests/yr_perf_1_1/

必须包含：

MISSION_SPEC.md

MISSION_STATE.json

TASK_LEDGER.json

BLOCKERS.md

DECISIONS.md

BASELINE_FREEZE_MANIFEST.json

SOURCE_PROVENANCE.json

ENVIRONMENT_LOCK.json

EXPERIMENT_PROTOCOL.json

PATCH_MANIFEST.json

EVIDENCE_INDEX.json

QUALIFICATION_GATE_LEDGER.json

ENGINEERING_PROMOTION_MANIFEST.json

FINAL_REPORT_CN.md

REPRODUCTION_WINDOWS.md

## 69. Attempt Ledger

每次实验必须绑定：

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

失败重试使用新的 Attempt ID。

原始结果不可覆盖。

未经身份核验的已有文件不能直接认定为有效缓存。

## 70. Source-level RCA Discipline

遇到重要缺陷：

1. 保存原始失败。
2. 构建最小复现。
3. 确定实际源码路径。
4. 建立根因假设。
5. 设计对照实验。
6. 排除替代解释。
7. 实现最小修复。
8. RED → GREEN。
9. 相关全量回归。
10. 真机复验。
11. 更新门禁和证据。

不能通过简单重试、关闭检查器、放宽阈值或隐藏失败作为根因修复。

## 71. Engineering Promotion Manifest

每项合格优化必须记录：

- Asset ID。
- Source Repository。
- Exact Commit。
- Original Author。
- Patch SHA256。
- License。
- Supported Architecture。
- Operator Contract。
- Actual Model Precision。
- Numerical Evidence。
- Fixed-workload Speedup。
- Actual E2E Benefit。
- Quality Evidence Scope。
- Reliability Evidence Scope。
- Known Limitations。
- Runtime Dependency。
- Rollback。
- Independent Review。
- Promotion Status。

允许：

PROMOTION_CANDIDATE

RESEARCH_ONLY

REJECTED

BLOCKED

NOT_ESTABLISHED

本次不得自行批准正式产品仓晋级。

## 72. 上游贡献

基于实际发现准备最小维护者友好贡献包。

潜在社区：

- GGML。
- yue2.cpp。
- YuE2-Studio。
- 作者 AMD GEMV。
- 作者 Fast TopK。
- ROCm/HIP。
- rocBLAS/hipBLAS。
- PyTorch ROCm。

每个贡献包必须包括：

- Actual Problem。
- Exact Source。
- Minimal Reproducer。
- Confirmed Root Cause。
- Expected vs Actual。
- Minimal Patch。
- Regression Test。
- Physical gfx1151 Evidence。
- Numerical Contract。
- Performance Scope。
- Known Limitations。

明确保留原作者贡献归属。

没有明确授权，不向外部社区实际提交。

## 73. Security & Rights

阅读 RC800–RC803 治理报告。

不提交：

- 受限第三方歌词。
- 原始 benchmark 转写。
- 未确认可分发的音频。
- 模型权重。
- SDK Binary。
- 未确认分发权利的 HIP DLL。
- 凭据。
- 私有用户信息。
- 不必要的主机身份信息。

原始证据保存在本地适当的授权存储。

公开仓保存：

- 源码。
- Patch。
- 复现命令。
- 脱敏日志。
- 数值证据。
- Artifact Hash。
- 适用范围。

## 74. GitHub Delivery

将实际成果提交到：

AIwork4me/YuE2-ROCm-Research。

优先继续 Draft PR #25。

建议更新 PR 标题：

[YR-PERF-1.1] Windows gfx1151 Semantic & NAR Optimization, Native GEMV Integration and VAE Numerical Closure

若使用独立后继 PR，则明确依赖于 PR #25。

提交：

- 可构建源码。
- 最小 Patch Series。
- 实际测试。
- 数值对照。
- 性能数据。
- 负面结果。
- 源码级 RCA。
- 完整证据索引。
- 英文摘要。
- 中文最终报告。

完成适用的：

- Windows CPU CI。
- Ubuntu CPU CI。
- Existing Repository Regression。
- Security Scan。
- Public Evidence Scan。
- Physical gfx1151 Verification。

不得关闭现有仓库安全或历史研究门禁。

CI 通过只能证明对应软件测试范围。

真实 GPU 性能资格必须来自物理执行证据。

推送后验证：

- 正确 Repository ID。
- 本地 HEAD。
- 远端 HEAD。
- 两者一致。
- PR Base/Head。
- Exact-head CI。
- 原始基线未修改。
- W7900 研究分支未修改。
- 既有 PR 未被擅自修改。
- 工作树状态。
- 原始证据完整性。

CI 尚未完成时，如实标记 PENDING。

CI 结果必须绑定实际候选 Commit，不得继承旧版本绿色检查。

## 75. GPU Resource Release

完成所有授权任务后：

- 停止本任务拥有的服务及进程。
- 停止本任务拥有的 Profiler。
- 确认无未完成写入。
- 确认无残留 Worker。
- 确认无本任务残留 GPU Memory Allocation。
- 封存原始及新实验。
- 保留已校验模型缓存。
- 释放 GPU Lease。
- 记录最终资源状态。

不终止其他项目或系统显示进程。

---

# PART XVIII — Final Research Report

## 76. 最终中文报告

必须提交：

reports/windows_gfx1151_yr_perf_1_1/FINAL_REPORT_CN.md

报告应包含：

### A. Executive Verdict

- Semantic Optimization。
- BF16 GEMV。
- Q8 GEMV。
- NAR Optimization。
- VAE Numerical Closure。
- Realtime Qualification。
- Engineering Promotion Readiness。

### B. Exact Git & Physical Environment

实际源码、构建、模型、驱动、HIP、GPU 和 GitHub 状态。

### C. Historical Performance Reconciliation

解释此前 Windows 高速生成结果与当前完整歌曲基线的关系。

### D. Device-level Profiling

完整 Semantic/NAR 性能分解、实际 GPU 时间、Host Overhead 和缺失观测范围。

### E. Semantic Root Cause

逐 Token GEMV、Attention、Logits、Sampling、Synchronization 和实际优化归因。

### F. BF16 GEMV

作者原始 Kernel、GGML 契约、集成方案、正确性、微基准和实际模型收益。

### G. Q8 GEMV

实际量化路径、UMA 带宽、Kernel 改进和模型收益。

### H. NAR Flow Matching

32步、64次 Velocity Evaluation 的真实热点、根因、优化和逐步数值结果。

### I. VAE Numerical Root Cause

首个分歧算子、控制实验、修复、严格门禁及适用的替代门禁状态。

### J. Graph/Attention/Sampling

实际收益、失败机制、KV 正确性及最终配置。

### K. Fixed-workload Performance

所有有效单因素及组合消融。

### L. Complete-song Performance

| Metric | A0 | C0 | A1 | C1 |
|---|---:|---:|---:|---:|
| ABC Tokens | 实测 | 实测 | 实测 | 实测 |
| Semantic Tokens | 实测 | 实测 | 实测 | 实测 |
| ABC Decode | 实测 | 实测 | 实测 | 实测 |
| Semantic Decode | 实测 | 实测 | 实测 | 实测 |
| Semantic tok/s | 实测 | 实测 | 实测 | 实测 |
| NAR Time | 实测 | 实测 | 实测 | 实测 |
| Actual NAR Steps | 实测 | 实测 | 实测 | 实测 |
| Velocity Evaluations | 实测 | 实测 | 实测 | 实测 |
| VAE Time | 实测 | 实测 | 实测 | 实测 |
| Actual Audio Duration | 实测 | 实测 | 实测 | 实测 |
| Cold E2E | 实测 | 实测 | 实测 | 实测 |
| Warm P50/P95 | 实测 | 实测 | 实测 | 实测 |
| RTF | 实测 | 实测 | 实测 | 实测 |
| Realtime Speed | 实测 | 实测 | 实测 | 实测 |
| Peak Memory | 实测 | 实测 | 实测 | 实测 |
| EOS/Truncation | 实测 | 实测 | 实测 | 实测 |

未执行单元使用明确状态，不填写估算值。

### M. Realtime Qualification

G1、G2、G3 分级判决。

按实际歌曲长度及适用范围分别报告。

### N. Music Quality Smoke

32候选范围、完整性、异常、自动评价及待人工盲听。

### O. Reliability

连续请求、长 Context、长 NAR、VAE、多 Job、取消和资源释放。

### P. PyTorch Reference RCA

已确认事实、未确认根因及剩余阻塞。

### Q. Evidence Assurance

原始证据保护、独立复算、Mutation、失败记录及结果可信度。

### R. Engineering Promotion

哪些资产可以进入后续产品晋级审阅，哪些必须保留研究状态。

### S. Upstream Contributions

实际准备的最小贡献包及提交状态。

### T. Remaining Work

96候选正式质量实验、384候选官方评测、五指标、便携运行时、独立验收及未关闭技术问题。

### U. Reproduction

从固定源码到实际 Build、Generate、Profile、Benchmark、Verify 的准确命令。

禁止提供未执行过的伪复现命令。

### V. Final Resource State

GPU、进程、工作树、本地/远端身份、CI 和证据封存状态。

---

# PART XIX — Definition of Done

## 77. 本次目标判决

以下为预期可争取的 Scoped Verdict，不是预先授予的 PASS：

YR_PERF11_DEVICE_PROFILING_GO

YR_PERF11_HISTORICAL_PERFORMANCE_RECONCILIATION_GO

YR_PERF11_SEMANTIC_ROOT_CAUSE_CLOSED

YR_PERF11_BF16_GEMV_NATIVE_INTEGRATION_GO

YR_PERF11_Q8_NATIVE_GEMV_GO

YR_PERF11_SEMANTIC_FIXED_WORKLOAD_SPEEDUP_GO

YR_PERF11_NAR_BOTTLENECK_CLOSED

YR_PERF11_NAR_32_STEP_NUMERICAL_GO

YR_PERF11_NAR_FIXED_WORKLOAD_SPEEDUP_GO

YR_PERF11_VAE_NUMERICAL_ROOT_CAUSE_CLOSED

YR_PERF11_VAE_NUMERICAL_CORRECTNESS_GO

YR_PERF11_GFX1151_REALTIME_CANDIDATE

YR_PERF11_GFX1151_2X_REALTIME_CANDIDATE

YR_PERF11_GFX1151_3X_REALTIME_CANDIDATE

YR_PERF11_EVIDENCE_ASSURANCE_GO

YR_PERF11_ENGINEERING_PROMOTION_CANDIDATE

YR_PERF11_INDEPENDENT_ACCEPTANCE_PENDING

必须将 Root Cause Closed、Numerical Correctness GO、Performance Candidate 和 Product Qualification 分别判决。

即使 G2/G3 未实现，只要真实瓶颈已经确认、有效优化得到验证、负面结论具有充分证据，科研任务仍可取得有价值的阶段性成果。

但不允许签发未达到的性能或质量资格。

## 78. 最终成功标准

本 Mission 最重要的成果是：

1. 完整解释 Semantic Decode 的真实耗时来源。
2. 实际完成有收益的 BF16/Q8 Native HIP Kernel 集成，或证明候选机制不具备收益。
3. 实质减少 NAR 64次 Velocity Evaluation 的耗时。
4. 关闭或明确、可独立审阅地处置 VAE 数值缺陷。
5. 建立可信的 C0/C1 优化候选。
6. 在完整音乐生成契约下争取1×、2×、3×实时性能。
7. 保留全部原始基线、失败和负面实验。
8. 提交可维护、可复现、可独立验证的代码及科研证据。
9. 将成果真实推送到 AIwork4me/YuE2-ROCm-Research。
10. 安全释放 Radeon 8060S。

立即从 W11-00 开始。

优先完成真实 Profiling，然后集中执行 Semantic Decode 和 NAR 两大性能攻坚，同时进行 VAE 数值缺陷根因修复。

不要在本阶段开展完整96候选正式质量实验或384候选官方评测。

不要为了获得更高 RTF 成绩而改变完整音乐生成工作量。

不要在没有真实证据的情况下宣布性能目标实现。

完成所有可执行任务后，将完整成果提交至研究仓，核验 GitHub 精确 HEAD 和 CI，并向我提供完整中文研究报告。