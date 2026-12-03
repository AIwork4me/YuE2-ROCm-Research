# MISSION YR-PERF-1.3 — Author Optimization Reproduction, Generation Contract Alignment & Cross-OS Performance Gap Closure

## 0. Executive Mission

你是一名 Principal AMD GPU Software Engineer、ROCm Runtime Architect、RDNA GPU Kernel Optimization Engineer、Windows/WSL2 AI Infrastructure Engineer、SGLang/GGML Engineer 和 Numerical Computing Scientist。

请在同一台 Windows + AMD Ryzen AI MAX+ 395 + Radeon 8060S（gfx1151）物理主机上，利用 Windows Native HIP 与 WSL2 ROCm 两种执行环境，高质量完成 YuE2 作者性能复现、生成契约对齐、跨环境性能差距根因分析及 Windows 原生性能优化。

作者最新直接反馈：

在同样的 Radeon 8060S 硬件上，Linux 生成3分钟音乐的时间由原先约500秒降低至78秒。

作者提供的参考：

1. https://github.com/yiakwy-xpu-ml-framework-team/AMD-sglang-benchmark-fork/pull/5

2. 核心 Kernel 支持4倍提速：

https://github.com/yiakwy-xpu-ml-framework-team/flash-float-jit-kernels/pull/3

3. 特别检查：

cot=full，ABC Planning 必须开启。

ode_steps=32。

semantic max tokens 必须对齐。

本次 Mission 必须充分尊重作者提供的技术指导，同时通过真实源码、实际执行及控制实验独立验证其适用范围。

不得将作者口头反馈未经复现直接认定为正式性能基线。

本次核心科学问题：

1. 作者从500秒降低至78秒的真实优化机制是什么？
2. 在同一台 Windows 主机的 WSL2 中，能否复现作者高性能路径？
3. 作者所谓核心 Kernel 4倍加速具体对应哪个算子、哪份代码、什么形状和什么精度？
4. 当前 Windows GGML 为什么明显慢于作者报告的生成速度？
5. 性能差距有多少来自生成工作量、模型精度、Runtime 实现、Attention、NAR Matrix、编译器、BLAS、驱动接口或 UMA 内存管理？
6. 为什么 Windows 固定 Decode Graph 可以达到约80.5 tok/s，而自然生成仅约36.7次阻塞调用/s？
7. 作者 NAR Fast Path 中的有效长度 Attention、融合计算、设备侧 Solver 能否在 Windows 原生 HIP 中取得实质收益？
8. 能否在保持完整 ABC、32步 Midpoint、自然结束及音乐质量契约的条件下，使 Windows Native HIP 接近作者的生成性能？

本次不再进行没有明确根因假设的通用 Kernel 或 Layout 优化。

立即执行实际环境探测、源码审阅、部署、构建、GPU 实验、性能消融、根因分析、代码修复、数值验证、独立验核及 GitHub 交付。

不要仅输出分析或执行计划。

---

# PART I — Repository, Source Identity & Research Governance

## 1. 唯一正式交付仓库

https://github.com/AIwork4me/YuE2-ROCm-Research

Repository ID：

1414197760

现有研究 PR：

https://github.com/AIwork4me/YuE2-ROCm-Research/pull/25

YR-PERF-1.2 已核查 HEAD：

16b9c2c347da51d157df396be111a3def02a5c6b

YR-PERF-1.1：

e8aec77ca7f5f36fc81d8ac367f764ff212bb7f8

YR-PERF-1.0：

ec66da413de62142a63d6743cee68f9dccfe850e

执行前重新核查实际远端状态。

优先在 PR #25 当前研究分支进行 forward-only commits。

如果存在其他活动研发者或需要隔离新的研究范围，则创建明确依赖于上述固定 HEAD 的后继分支：

mission/yr-perf-1.3-author-wsl2-windows-gap-closure

不得覆盖其他研发者的工作。

禁止：

- Force push。
- 改写 Git 历史。
- 擅自合并或关闭 PR。
- 修改已经冻结的 YR-PERF-1.0/1.1/1.2 证据。
- 修改 W7900 Linux RC7 系列实验。
- 干扰其他项目。
- 未经授权向外部项目提交 Issue 或 PR。
- 自行将研究补丁晋级至正式产品仓。
- 发布未经验收的性能声明。

遵循科学研究与稳定工程分离交付原则。

## 2. 作者源码

### Source A — AMD SGLang Optimization

Repository：

https://github.com/yiakwy-xpu-ml-framework-team/AMD-sglang-benchmark-fork

PR：

https://github.com/yiakwy-xpu-ml-framework-team/AMD-sglang-benchmark-fork/pull/5

此前核查 Base：

c67d541a40f8bf851e9fc1e925f5316638838cd6

此前核查 HEAD：

3ec259fc297582d343d5791060aa64b9441e6c51

### Source B — Author-designated Kernel PR #3

https://github.com/yiakwy-xpu-ml-framework-team/flash-float-jit-kernels/pull/3

此前核查 HEAD：

5285abaa094c7982bdbfb0e84b5c159c5fb0a846

### Source C — AMD gfx1151 TopK

https://github.com/yiakwy-xpu-ml-framework-team/flash-float-jit-kernels/pull/38

此前核查 HEAD：

f475f82c27c120d11f1f58e0123a5bce030246e7

### Source D — SGLang Upstream

https://github.com/sgl-project/sglang/pull/53742

### Source E — Windows GGML Native HIP

https://github.com/AIwork4me/yue2.cpp

固定历史 Commit：

81f3200e8b138b9a20077422d40bcfaaf204b353

https://github.com/AIwork4me/ggml

固定历史 Commit：

39927eae359a6a57118c179e63287d699627fb20

所有历史 SHA 必须实际验证。

如果作者代码已有更新，先记录新旧差异。

历史 PR 复现与最新代码复现必须使用独立实验臂。

不得无条件拉取 latest 后，将结果声称为原 PR 的复现成绩。

## 3. 作者 PR #3 与 PR #38 的适用性调查

此前源码审阅发现：

PR #3 涉及：

- Producer/Consumer Scheduling。
- TMA Multicast。
- WGMMA。
- Cluster Barrier。
- FP8 GEMM。
- sm_90a。
- In-place Transpose。

主要属于 NVIDIA Hopper 实现。

PR #38 则直接包含：

- ROCm 7.2。
- gfx1151。
- Radeon 8060S。
- AMD Radix TopK。
- 最高约4.25倍 TopK Microbenchmark Speedup。

必须重新审阅 PR #3、PR #38 及 PR #5 之间的实际依赖关系。

查明：

- 作者指定的 PR #3 是否存在其他 AMD 相关提交。
- PR #3 的优化思想是否被后续 AMD 实现复用。
- PR #5 实际加载哪个 Flash Float Kernel。
- 实际4倍加速究竟发生在哪个算子。
- 算子测试形状和真实 YuE2 请求的形状是否一致。

不得将 NVIDIA WGMMA/TMA 指令直接视为 gfx1151 可执行优化。

允许研究适用于 RDNA 的等价流水线、LDS 和矩阵调度思想，但必须独立验证。

若作者所指4倍机制不能唯一确认：

标记 AUTHOR_KERNEL_REFERENCE_AMBIGUOUS。

保留已确认的 PR #38 实验，不阻塞其他任务。

---

# PART II — Physical Host & WSL2 Research Environment

## 4. 物理硬件

目标主机：

- AMD Ryzen AI MAX+ 395 系列。
- Radeon 8060S。
- gfx1151。
- RDNA 3.5。
- 128GB UMA 系统内存。
- Windows Host。

上一轮已验证环境：

- Windows Build 26300.9974。
- AMD Driver 32.0.22032.6002。
- TheRock SDK 7.14.0rc3。
- HIP Runtime 70051384。
- Native HIP AOT。
- BF16/Q8_0 GGUF。

以上是历史观测值。

必须重新探测实际环境。

## 5. Windows 环境冻结

在安装或修改任何 WSL2 环境之前，先完成 Windows Native HIP 原始基线保护。

冻结：

- Windows Build。
- Driver。
- HIP Runtime DLL。
- Compiler。
- SDK。
- 原始引擎二进制。
- 原始 GGML HIP DLL。
- 模型 SHA256。
- 原始请求。
- 原始音频。
- 原始日志。
- 既有203个冻结文件。
- YR-PERF-1.1/1.2 公开 Git blob。

验证当前 Windows Native HIP 基线仍可正常运行。

未经机主明确授权，不得：

- 升级或降级 Windows GPU Driver。
- 替换 System32 DLL。
- 修改 BIOS。
- 修改全局 UMA 显存配置。
- 修改 Windows 安全策略。
- 重启 Windows。
- 删除已有 WSL Distribution。
- 执行 wsl --unregister。
- 终止其他项目的 WSL 环境。

如必须执行需要授权的系统操作，记录具体阻塞，先完成其他不依赖该操作的任务。

## 6. WSL2 Doctor

首先执行实际环境检查：

Windows PowerShell：

```powershell
wsl --status
wsl --version
wsl -l -v
Get-CimInstance Win32_VideoController
Get-CimInstance Win32_OperatingSystem
Get-CimInstance Win32_ComputerSystem
Get-CimInstance Win32_Processor
```

在目标 WSL Distribution 中：

```bash
uname -a
cat /etc/os-release
cat /proc/version
ls -l /dev/dxg /dev/kfd /dev/dri 2>/dev/null || true
free -h
df -h
command -v rocminfo || true
command -v hipcc || true
command -v amd-smi || true
command -v rocprofv3 || true
```

以上为预定诊断命令，实际执行结果必须归档。

确认：

- WSL Version 2。
- 实际 Linux Distribution。
- WSL Kernel Version。
- /dev/dxg。
- GPU Virtualization Route。
- ROCm Runtime。
- ROCDXG 或 legacy roc4wsl 路径。
- gfx1151 Device。
- GPU Memory Available。
- WSL Memory Limit。
- CPU 数量。
- Swap。
- 文件系统。
- 其他活动 GPU 任务。

不得因为 /dev/kfd 缺失就直接判定 WSL2 GPU 不可用。

不得因为 /dev/dxg 存在就直接判定 ROCm 可用。

必须执行真实 HIP Kernel。

## 7. WSL2 ROCm Compatibility

查阅当前官方资料：

https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/install/installryz/wsl/howto_wsl.html

https://rocm.docs.amd.com/projects/install-on-linux/en/latest/reference/system-requirements.html

https://rocm.docs.amd.com/projects/rocprofiler-sdk/en/latest/how-to/using-rocprofv3-on-wsl.html

核查当前驱动是否支持 Strix Halo/gfx1151 的 WSL2 ROCm。

区分：

- 官方支持组合。
- 可运行但未明确列入支持矩阵的实验组合。
- 不支持组合。

优先选择能够复现作者代码的实际版本。

作者 PR #38 中记录：

PyTorch 2.13.0+rocm7.2。

HIP 7.2.53211。

gfx1151。

但这些不自动等于作者78秒实验所用环境。

建议建立两个有条件执行的 WSL Profile：

WSL-AUTHOR：

尽可能接近作者原始环境。

WSL-SUPPORTED：

与当前 Windows 驱动兼容、官方明确支持的 ROCm 软件组合。

两者可以共用同一套经过验证的版本。

如果作者版本与当前驱动不兼容，保留真实阻塞，并使用官方兼容组合开展独立复现。

不得伪造作者原始环境。

禁止通过 HSA_OVERRIDE_GFX_VERSION 冒充其他 GPU 架构获得正式验收。

## 8. WSL2 工作空间

优先复用现有稳定 WSL2 Ubuntu Distribution。

如需安装新的研究 Distribution，使用独立名称，例如：

Ubuntu-YuE2-Research

建议 Linux 工作目录：

```text
~/yue2-research/
    upstream/
    environments/
    models/
    builds/
    fixtures/
    experiments/
    logs/
    evidence/
```

正式 Linux 构建及模型推理优先使用 WSL2 Linux 文件系统。

避免从 /mnt/c 直接加载大量模型或进行正式性能测试，除非它本身是明确的文件系统对照实验。

跨环境数据交换可使用经过授权的 Windows 共享目录。

Windows 和 WSL2 各自保存：

- 模型。
- Runtime。
- 构建产物。
- 独立实验输出。

通过 SHA256 验证共享输入完全一致。

不得使用硬链接修改冻结证据。

## 9. WSL2 Memory & GPU Lease

同一台8060S只有一套共享物理 GPU 和系统内存。

Windows Native 与 WSL2 推理必须轮流执行。

建立跨环境统一 GPU Lease。

不能让 Windows 任务持有一个独立锁，同时 WSL2 任务持有另一个独立锁，从而产生双重 GPU 占用。

建议由 Windows Host Orchestrator 统一管理：

- Experiment ID。
- Execution Environment。
- GPU Lease。
- Worker PID。
- Start/Stop。
- Timeout。
- Artifact Collection。
- Cleanup。

正式性能实验期间：

- 禁止其他竞争性 GPU 推理。
- 尽量固定 Windows 电源模式。
- 记录后台内存压力。
- 记录 CPU/GPU Clock、温度及功耗，实际可测时。
- 记录 WSL VM 驻留内存。
- 记录 Windows Host Available Memory。
- 记录 Page Fault/Swap 活动，实际可测时。

先观察现有 WSL 内存限制。

如需修改 .wslconfig，应：

- 明确修改前后差异。
- 备份原配置。
- 取得必要授权。
- 避免影响其他 Distribution。
- 保留足够 Windows Host 安全内存余量。

128GB 系统内存不能直接等同于128GB GPU 可分配内存。

不允许通过耗尽主机内存来测试 OOM。

## 10. WSL2 Physical Admission

必须依次完成：

D0：设备枚举和架构识别。

D1：HIP AOT Vector Kernel。

D2：FP32 Elementwise。

D3：FP16/BF16 MatMul。

D4：INT8 MatMul，适用时。

D5：PyTorch Device Tensor。

D6：PyTorch Linear。

D7：SDPA/Attention。

D8：Conv1D/ConvTranspose1D。

D9：GPU Memory Allocation and Release。

D10：真实小模型或 YuE2 子图执行。

每项保存：

- 实际 Device。
- 实际 Backend。
- 实际 Kernel。
- Source。
- Binary SHA256。
- Runtime。
- Numerical Result。
- Exit Status。

只有 GPU 架构及实际 learned-compute 执行得到证据，才签发 WSL_ROCM_GFX1151_ADMISSION_GO。

如果 WSL2 无法通过准入：

不得使用 CPU 结果冒充 Linux ROCm。

保留 BLOCKED，继续 Windows 本地可执行的实验。

---

# PART III — W13-00: Author-aligned Generation Contract Audit

## 11. 冻结历史实验契约

首先阅读：

research/windows_gfx1151/yr_perf_1_0/EXPERIMENT_PROTOCOL.json

reports/windows_gfx1151/yr_perf_1_0/WP01_NATIVE_HIP_BASELINE_RECEIPTS.jsonl

reports/windows_gfx1151/yr_perf_1_0/REPRODUCTION_WINDOWS.md

reports/windows_gfx1151/yr_perf_1_1/FINAL_REPORT_CN.md

reports/windows_gfx1151/yr_perf_1_2/FINAL_REPORT_CN.md

reports/windows_gfx1151/yr_perf_1_2/W12_09_COMPLETE_SONG_BENCHMARK.csv

research/windows_gfx1151/yr_perf_1_2/QUALIFICATION_GATE_LEDGER.json

必须验证：

- 历史实际请求 SHA256。
- 原始音频 SHA256。
- 原始模型 SHA256。
- 真实 ABC EOS。
- 真实 Semantic EOS。
- 实际32步。
- 实际64次 Velocity/Chunk。
- 实际 Audio Duration。
- 所有历史失败状态。

不覆盖历史证据。

## 12. 获取作者78秒实验

如本地或 GitHub 已有对应：

- 原始 Request JSON。
- 原始生成音频。
- 原始运行日志。
- Commit。
- Environment。
- Launch Command。
- Performance Breakdown。

必须优先使用。

如果作者尚未提供：

建立 AUTHOR_78S_EVIDENCE_PENDING。

继续使用：

- 作者 PR #5 公开测试请求。
- 作者公开测试配置。
- 原始研究仓冻结请求。
- 本次预登记的180秒级原创测试请求。

不得将新设计的请求声称为作者78秒原始请求。

正式区分：

AUTHOR_EXACT_REPRODUCTION。

AUTHOR_SOURCE_REPRODUCTION。

AUTHOR_ALIGNED_NEW_WORKLOAD。

## 13. 参数映射

建立 SGLang 与 GGML 的真实参数语义映射。

| Contract | SGLang | GGML |
|---|---|---|
| ABC Planning | cot=full | cot=full |
| ABC Budget | abc_max_tokens | abc_sampling.max_tokens |
| Semantic Budget | semantic_max_tokens | semantic_sampling.max_tokens |
| ODE | ode_steps | steps |
| Solver | 实际 Midpoint 路径 | solver=midpoint |
| CFG | 实际 cfg_scale/guidance | cfg_scale |
| Seed | 实际 Seed/RNG | lm_seed、seed |
| VAE Core | vae_core_frames | 实际 GGML Tile 配置 |
| VAE Halo | vae_halo_frames | 实际 GGML Halo |
| Output | 48kHz Stereo | wav16 48kHz Stereo |

以上映射需重新核对固定源码。

特别注意：

SGLang 的实际 ode_steps 可能受到 num_inference_steps 覆盖。

GGML 的 Semantic Budget 还会受到 duration、Context 和 Prompt/ABC 长度限制。

禁止只比较请求字段。

必须记录最终生效值。

## 14. 正式生成契约

主实验：

- cot=full。
- 禁止预生成 ABC。
- 禁止预生成 Semantic Tokens。
- abc_max_tokens=4096。
- semantic_max_tokens=9000，除非作者真实请求另有值。
- 32个实际 Midpoint Steps。
- 每个完整 NAR Chunk 64次 Velocity Evaluation。
- batch size=1。
- variation=1。
- 无 Adapter。
- 相同原始模型 Revision。
- 相同歌词。
- 相同 Style。
- 明确 CFG。
- 明确随机数策略。
- 48kHz Stereo WAV。
- 实际自然双 EOS。

必须审阅：

ABC Temperature、TopP、TopK、Repetition Penalty、Penalty Window、Min Tokens。

Semantic Temperature、TopP、TopK、Repetition Penalty、Penalty Window、Min Tokens。

历史 Windows 协议：

ABC：

temperature=0.7

top_p=0.9

top_k=30

repetition_penalty=1.005

penalty_window=100

min_tokens=32

max_tokens=4096

Semantic：

temperature=1.0

top_p=0.95

top_k=100

repetition_penalty=1.2

penalty_window=50

min_tokens=200

max_tokens=9000

这些是历史协议，作者实际配置必须重新核查。

如两种 Runtime 的采样、惩罚窗口或默认 CFG 语义不同：

明确列出差异。

不能仅因为 Seed 相同就假设 Token 轨迹相同。

## 15. 修复请求契约验核器

上一轮审阅发现：

cold_baseline.py 对 cot、steps、solver、duration 等字段进行了明确断言。

但尚未完整验证嵌套 Sampling 参数及最终生效 Token Budget。

新增版本化 Effective Generation Contract Auditor。

必须独立核查：

- Requested Configuration。
- Parsed Configuration。
- Effective Configuration。
- Actual Execution。

例如：

请求 semantic_max_tokens=9000。

实际 Context Clamping 后可能只剩4500。

最终自然 EOS 可能发生在1872。

三者必须分别记录。

错误配置、字段被忽略、默认值变化、实际 Budget 缩减必须明确反映在证据中。

## 16. 180秒级实验设计

YuE2 Codec Frame Rate 约25Hz，实际值以固定模型和源码确认。

理论：

4500个 Semantic Token 对应约180秒。

9000个对应约360秒。

建立三类工作量：

### Workload A — Historical Complete Song

使用冻结 A0-en、A0-zh、A1-en、A1-zh。

用于连接历史研究结果。

### Workload B — Fixed 4500-token Decode

固定 Prefix、固定 Token 轨迹，执行4500个 Codec Token 的 Teacher-forced Decode。

用于研究长工作量。

可以人为固定步数，但必须标记：

FIXED_WORKLOAD，不是自然结束完整歌曲。

### Workload C — Natural 180-second-class Song

优先使用作者原始请求。

如果不可获得，预先设计具有充分歌词结构的原创中文和英文请求。

冻结请求及 Seed 后再正式执行。

允许有限的探索请求，但探索结果必须完整保留，并与正式验收名册分离。

不得通过：

- 强制输出4500个 Token。
- 禁止 EOS。
- 循环拼接音乐。
- 重复已有音频。
- 提前截断后标记完整。
- 挑选最快的自然生成样本。

来制造作者78秒复现成绩。

正式180秒级范围建议预登记为162–198秒实际音频。

真正作者精确复现则使用作者实际音频时长和工作量，不使用人为替代范围。

## 17. Model Precision Alignment

首先建立 BF16 主对照。

作者 SGLang BF16 与 GGML BF16 GGUF 必须核查：

- 原始 Model Revision。
- Tensor Mapping。
- Parameter Identity。
- 权重转换。
- Weight Type。
- Activation Type。
- Accumulation Type。
- NAR State Type。
- Attention Type。
- VAE Runtime Weight Type。

BF16 标签相同不代表整个模型数值契约相同。

Q8_0 独立作为工程性能对照，不用于掩盖 BF16 跨 Runtime 精度差异。

## 18. Timing Contract

统一报告以下三种边界：

T-COLD：

从新进程启动、模型加载到完整音频保存。

T-WARM：

服务已经启动，但可能发生阶段性模型加载和 Eviction。

T-RESIDENT：

所有实际需要的模型已驻留，用户提交请求至音频可用。

不得将 Warm Process 与 Model Resident 混为一谈。

同时报告：

Server E2E。

Client E2E。

Model Loading。

First Request。

ABC。

Semantic Prefill。

Semantic Decode。

NAR Setup。

NAR Solve。

VAE。

Audio Export。

所有正式 E2E 必须包含实际完成及文件可用边界。

Deliverables：

W13_00_AUTHOR_EVIDENCE_STATUS.json

W13_00_SOURCE_IDENTITY_MANIFEST.json

W13_00_GENERATION_CONTRACT_MAPPING.csv

W13_00_EFFECTIVE_CONFIG_AUDITOR/

W13_00_FROZEN_WORKLOAD_ROSTER.json

W13_00_MODEL_PRECISION_ALIGNMENT.json

W13_00_TIMING_CONTRACT.json

W13_00_AUTHOR_ALIGNMENT_REPORT.md

---

# PART IV — W13-01: Author Optimization Reproduction in WSL2

## 19. 复现作者 SGLang

基于固定 PR #5 Base 和 HEAD 分别构建隔离环境。

优先复用 YuE2-ROCm-Research 已有：

- RC5 Build。
- RC7 Performance Profile。
- ROCm Dependency Pins。
- Author Patch Series。
- JIT Verification。
- Model Download Receipts。
- Serve Script。
- Reference CLI。

先审阅脚本实际支持的环境。

这些历史脚本面向 W7900 Native Linux，不一定适用于 WSL2 gfx1151。

必须检查：

- /dev/kfd 假设。
- /dev/dri 假设。
- rocm-smi/amd-smi 假设。
- gfx1100 硬编码。
- W7900 VRAM 假设。
- Python Wheel 架构。
- Linux HIP Library 路径。
- JIT Compiler。
- WSL ROCm Detection。
- /dev/dxg。
- ROCm Device Enumeration。
- Process Launch。
- Memory Policy。

仅实施必要的 WSL2/gfx1151 兼容修改。

禁止顺便进行大规模 Runtime 重构。

## 20. Profile Consistency

特别防止之前研究发现的 Runtime Profile Mismatch。

必须确保：

Install 使用的 Profile。

Doctor 使用的 Profile。

Serve 使用的 Profile。

Generate 使用的 Profile。

Benchmark 使用的 Profile。

Evaluator 使用的 Profile。

均具有明确身份。

不得安装 Performance RC7 环境后，实际 Generate 却调用 Reference RC5 环境。

记录：

- 实际 Python Path。
- 实际 Imported SGLang Path。
- 实际 Torch Version。
- 实际 ROCm Runtime。
- 实际 JIT Module。
- 实际 Loaded Library。
- 实际 Source SHA。
- 实际 Environment Variables。

## 21. Author Baseline L-S0

固定作者原始 Base。

运行：

- 完整安装与 Doctor。
- 最小 AR。
- 最小 NAR。
- 最小 VAE。
- 短完整歌曲。
- 历史 Windows 对照请求。
- 作者原始请求，若可获得。

记录所有失败。

如果原始 VAE 出现 MIOpen 内存增长或重复 Solver Planning：

建立受控 Timeout 和资源准入。

不要为了复现500秒而让主机耗尽内存。

真实未完成实验标为 TIMEOUT/OOM/BLOCKED。

不得把未完成运行填写为500秒。

## 22. Author Optimized L-S1

固定作者 PR #5 HEAD。

核查实际启用：

- AMD GEMV。
- Sliced SDPA。
- AMD TopK。
- MIOpen Solver Policy。
- Fast NAR。
- Flash Attention。
- 适用的 Graph Strategy。

不能只凭环境变量或源码默认值判断 Fast Path 已命中。

必须取得实际运行证据：

- Kernel Dispatch Count。
- Actual Function。
- Actual Backend。
- Fast-path Hit Count。
- Fallback Count。
- JIT Build Receipt。
- Actual Code Object。
- gfx1151。
- Runtime dtype。

## 23. Author Performance Verdict

分别判决：

AUTHOR_EXACT_78S_REPRODUCED。

AUTHOR_EXACT_78S_NOT_REPRODUCED。

AUTHOR_SOURCE_PATH_REPRODUCED。

AUTHOR_ALIGNED_HIGH_PERFORMANCE_OBSERVED。

AUTHOR_EVIDENCE_INCOMPLETE。

AUTHOR_ENVIRONMENT_BLOCKED。

不得因为任意歌曲生成耗时小于78秒就宣称复现3分钟78秒。

只有实际完整歌曲长度、Token、ODE、计时边界及作者请求对齐后，才能作出相应判断。

Deliverables：

W13_01_WSL_DOCTOR.json

W13_01_WSL_COMPATIBILITY_MATRIX.md

W13_01_WSL_GPU_ADMISSION.json

W13_01_AUTHOR_ENVIRONMENT_LOCK.json

W13_01_AUTHOR_BUILD_RECEIPTS.jsonl

W13_01_AUTHOR_FASTPATH_DISPATCH.json

W13_01_AUTHOR_BASELINE_RECEIPTS.jsonl

W13_01_AUTHOR_OPTIMIZED_RECEIPTS.jsonl

W13_01_AUTHOR_REPRODUCTION_REPORT.md

---

# PART V — W13-02: Author Optimization Causal Ablation

## 24. 核心任务

不能仅比较作者 Base 和 HEAD 后，将全部收益归因于一个 Kernel。

建立实际作者优化因素：

A：Sliced Attention。

B：AMD GEMV。

C：Fast TopK。

D：MIOpen Solver。

E：Fast NAR。

F：Graph Strategy。

首先通过 Git Diff 和实际源码确定哪些因素属于 PR #5 新增，哪些已经存在于 Base。

如果 Fast NAR 已存在于 Base：

不得将它错误归因于 PR #5。

## 25. Ablation Arms

| Arm | Configuration |
|---|---|
| L0 | 作者原始实际配置 |
| L1 | Sliced Attention 对照 |
| L2 | AMD GEMV 对照 |
| L3 | Fast TopK 对照 |
| L4 | MIOpen Solver 对照 |
| L5 | 全部作者优化 |
| L6 | Fast NAR On/Off |
| L7 | Graph On/Off |
| L8 | 必要的关键交互组合 |

实际依赖关系允许调整。

例如某个因素不能在 Base 上独立启用，则在完整优化配置上执行 Leave-one-out。

所有 Arm 必须：

- 保持实际工作量。
- 保持有效精度，或明确作为不同精度实验。
- 使用相同 Fixture。
- 使用配对顺序。
- 保存原始配置。
- 保存实际 Dispatch。

## 26. Sliced Attention

审阅：

python/sglang/srt/models/yue2/cuda_graph.py

python/sglang/srt/models/yue2/fa3.py

验证：

- 原始 Masked Attention。
- 容量级 KV。
- 实际长度 KV。
- Masked SDPA。
- Sliced SDPA。
- SDPA Math Fallback。
- 实际 Flash Attention Backend。
- Eager。
- Graph Capture。

重点比较：

相同 Q/K/V。

相同有效上下文。

相同 GQA。

相同 Mask 语义。

相同 dtype。

不要将原本错误计算未来 Token 的实现作为优化候选。

作者源码提及特定容量级 Mask 可能非常慢。

必须在当前 WSL2 gfx1151 复现实测，而非直接引用30倍作为真实结果。

## 27. AMD GEMV

审阅：

python/sglang/srt/models/yue2/gemv_amdgpu.py

python/sglang/srt/models/yue2/csrc/gemv_amdgpu.cu

比较：

- 原 PyTorch F.linear。
- 实际 rocBLAS。
- 作者 AMD GEMV。
- 完整 LM Head。
- ABC Head。
- Semantic Head。
- 实际 Transformer 投影。

真实参考 Shape：

184704×2048。

151849×2048。

32769×2048。

以实际作者模型和 GGML 模型计算图再次核查。

记录：

- BF16 Input。
- BF16 Weight。
- FP32 Accumulation。
- BF16 Output。
- 实际 Wrapper Overhead。
- 逻辑有效带宽。
- Kernel-only 和完整算子。

不得将 Windows FP32 Activation/Output 适配变体的结果与作者原始 BF16 契约直接比较。

## 28. Fast TopK

复现 PR #38 原始测试：

Batch=1/8。

Sequence=65536/131072。

k=512。

同时覆盖 YuE2 实际 TopK 和词表范围。

测试：

- Gaussian。
- Logits。
- Near-tie。
- Negative Values。
- Large Span。
- NaN/Inf 策略。
- 实际 Sampling Wrapper。

特别检查历史已发现的 Radix Key Span 大于255时可能发生的错误排序。

未经 Guard 和独立数值验证，不允许使用 Fast TopK 进入正式质量候选。

分别记录：

- 作者原始实现速度。
- 正确性保护后的实际速度。
- 完整 Sampling E2E。
- 对完整 AR 的真实贡献。

4.25倍 TopK 不等于4.25倍 AR，更不等于4.25倍完整音乐生成。

## 29. MIOpen Solver

复现：

- Default Solver。
- 作者明确使用的 FAST Solver。
- 必要的 FindDb/Cache 对照。

固定相同 VAE Latent、权重、Core、Halo。

分别测量：

- Cold Solver。
- Warm Solver。
- Planning。
- Actual Convolution。
- Peak Memory。
- 重复请求。
- PCM 数值正确性。

不得把 W7900 历史57倍以上 VAE 加速直接继承为8060S成绩。

如果 WSL2 不支持某项 MIOpen 功能：

记录准确失败和底层函数。

## 30. Fast NAR

审阅：

python/sglang/srt/models/yue2/nar.py

python/sglang/srt/models/yue2/nar_fast.py

python/sglang/srt/models/yue2/fa3.py

确认：

- sgl_kernel 是否实际可用。
- Fused QK Norm + RoPE。
- Fused Add + RMSNorm。
- Fused SiLU + Multiply。
- Weight Packing。
- AR Session KV Reuse。
- ATen Varlen Flash Attention。
- GPU-resident Solver。
- 实际 State dtype。
- Velocity Graph Pool。

对 Reference NAR 与 Fast NAR 建立固定输入对照。

必须验证完整32步和64次 Velocity。

## 31. 性能归因

最终输出：

| Factor | Baseline | Optimized | Speedup | E2E Contribution | Numerical Scope |
|---|---:|---:|---:|---:|---|
| Attention | 实测 | 实测 | 实测 | 实测 | 实际 |
| GEMV | 实测 | 实测 | 实测 | 实测 | 实际 |
| TopK | 实测 | 实测 | 实测 | 实测 | 实际 |
| MIOpen | 实测 | 实测 | 实测 | 实测 | 实际 |
| Fast NAR | 实测 | 实测 | 实测 | 实测 | 实际 |
| Graph | 实测 | 实测 | 实测 | 实测 | 实际 |

不同因素可能存在交互。

不得直接累加各独立优化节省时间后宣称等于最终完整收益。

对于差距较大的组合，增加有针对性的双因素实验。

Deliverables：

W13_02_AUTHOR_PR_DIFF_AND_DEPENDENCY_AUDIT.md

W13_02_ATTENTION_ABLATION.csv

W13_02_GEMV_ABLATION.csv

W13_02_TOPK_CORRECTNESS_AND_SPEED.csv

W13_02_MIOPEN_SOLVER_ABLATION.csv

W13_02_FAST_NAR_ABLATION.csv

W13_02_FULL_PIPELINE_ABLATION.csv

W13_02_CAUSAL_ATTRIBUTION_REPORT.md

---

# PART VI — W13-03: Same-runtime Windows Native vs WSL2

## 32. 最重要的跨环境对照

使用同一个 GGML/YuE2 引擎：

W-G0：

Windows Native HIP。

L-G0：

WSL2 Linux GGML HIP。

固定：

yue2.cpp：

81f3200e8b138b9a20077422d40bcfaaf204b353

GGML：

39927eae359a6a57118c179e63287d699627fb20

以及必要的同语义补丁。

如果 Windows Portability Patch 在 Linux 上不适用，允许平台条件编译。

但必须完整披露不同 Patch。

禁止两种环境使用不同优化级别、不同模型和不同生成配置后声称 OS-only Comparison。

## 33. 同源码构建

分别记录：

- Compiler Version。
- LLVM Version。
- HIP Compiler。
- ROCm Runtime。
- hipBLAS。
- rocBLAS/Tensile。
- CMake Flags。
- Release Optimization。
- Fast Math。
- Wave Mode。
- gfx1151 Code Object。
- Linked Libraries。
- Backend Dispatch。

能对齐版本时优先对齐。

无法对齐时，明确将结论表述为：

WINDOWS_NATIVE_VS_WSL2_SOFTWARE_STACK_EFFECT。

不能称为纯操作系统效应。

## 34. Same-input GGML Benchmark

在两种环境使用：

- 完全相同的 BF16 GGUF。
- 完全相同的 Q8_0 GGUF。
- 完全相同的 VAE。
- 完全相同的输入 Fixture。
- 完全相同的 Token Prefix。
- 完全相同的 KV Snapshot。
- 完全相同的 NAR Noise。
- 完全相同的 VAE Latent。
- 相同 Graph Policy。
- 相同 VAE Policy。

实验层级：

G0：HIP Memory Microbenchmark。

G1：Single Kernel。

G2：真实 AR Projection。

G3：完整 Transformer Block。

G4：固定 Decode Prefix。

G5：真实 NAR Matrix。

G6：单次 Velocity。

G7：完整32步 NAR。

G8：固定 VAE Latent。

G9：完整自然音乐。

必须建立相同 Host Completion Boundary。

WSL2 计时不包含启动 wsl.exe 或 Distribution 初始化时，应单独披露。

Windows 原生进程启动开销同样单独记录。

## 35. Cross-environment Microbenchmark

使用同一份 HIP Source，在 Windows 和 WSL2 分别构建：

- Memory Streaming。
- BF16 GEMV。
- Q8 MatVec。
- FP16 GEMM。
- BF16 GEMM。
- INT8 GEMM，适用时。
- Q8 Block-scaled GEMM。
- Attention。
- Elementwise。
- Reduction。
- Kernel Launch。
- Graph Replay。
- Host-device Transfer。

固定相同 Shape、Input 和 Numerical Contract。

记录：

- Host Wall Time。
- 可验证 HIP Event。
- Actual Device Completion。
- Code Object。
- ISA。
- Kernel Launch Configuration。
- Register/LDS 使用量。
- 实际 Clock。

如果同源码 Kernel 在 Windows 上明显慢于 WSL2：

继续检查编译器生成 ISA、Runtime、Submission、内存分配和实际硬件状态。

不能仅凭耗时差异直接判定 Windows Driver Bug。

## 36. Measurement Trust

YR-PERF-1.2 已确认：

HIP Event 偶发负值。

WPR 无法启用系统性能分析策略。

正式 A/B 使用同步完成后的宿主壁钟。

本轮应继续保持该可靠边界。

WSL2 可以尝试 rocprofv3 实验性支持。

首先验证：

- 单 Kernel。
- 多 Stream。
- Graph Replay。
- Device Completion。
- Trace Completeness。
- Instrumentation Overhead。

如果 rocprofv3 在当前版本不可用，不影响同步宿主计时的固定工作量对照。

不得伪造 Hardware Counter。

117.18GB/s 是历史逻辑读取基准，不是已建立的 DRAM 上限。

## 37. Experimental Order

跨环境主要对照建议采用交替区组：

Windows → WSL2 → WSL2 → Windows。

下一组反向顺序。

每个区组记录：

- GPU 温度。
- 功耗及频率，实际可测时。
- CPU Load。
- Host Available Memory。
- WSL VM Memory。
- GPU Memory Available。
- 模型是否驻留。
- 后台进程。

避免先执行全部 Windows，再执行全部 WSL2，导致热状态或内存状态系统性偏差。

建议主要算子：

20次 Warmup。

100次有效计时。

至少3个独立进程。

完整重型实验可预登记较少次数，但至少提供足以判断配对差异的独立重复。

小样本不得签发高置信度 P95 保证。

Deliverables：

W13_03_WINDOWS_WSL_SOURCE_PARITY.json

W13_03_BUILD_AND_LIBRARY_COMPARISON.json

W13_03_SAME_KERNEL_CROSS_ENV.csv

W13_03_ISA_COMPARISON/

W13_03_GGML_FIXED_WORKLOAD_COMPARISON.csv

W13_03_GGML_COMPLETE_SONG_COMPARISON.csv

W13_03_CROSS_ENVIRONMENT_ATTRIBUTION.md

---

# PART VII — W13-04: AR Scaling & Natural-generation Performance Gap RCA

## 38. 已知异常差距

YR-PERF-1.2：

Q8_0 固定 Decode Graph P50：

12.4166ms。

约80.54 tok/s。

YR-PERF-1.1：

1873次 Semantic Graph Call 累计51.086秒。

平均约27.27ms/call。

约36.66 calls/s。

两者存在约2.2倍观察差距。

但固定 Graph 与自然生成的 Context、Graph 状态、CFG、模型工作量和测量边界尚未完全对齐。

必须建立受控 RCA。

## 39. Context Scaling Matrix

在 Windows GGML 和 WSL2 GGML 分别测量：

128。

256。

512。

768。

1024。

1536。

2048。

3072。

4096。

4500。

实际支持的更长 Context。

在各 Padding Boundary 前后增加：

255/256/257。

511/512/513。

1023/1024/1025。

2047/2048/2049。

其他实际 Graph Bucket Boundary。

记录：

- Actual KV Length。
- Padded KV Length。
- Allocated KV Capacity。
- Effective Attention Context。
- Graph Rebuild。
- Capture Count。
- Replay Count。
- Cache Hit。
- Actual Backend。
- Per-token Host Time。
- Valid Device Time。
- Attention Time。
- Matrix Time，具备可信测量时。
- CFG Branch Count。

## 40. AR 性能 RCA 假设

H1：Context Length 增长。

H2：KV Padding。

H3：Flash Attention Backend 变化。

H4：Graph Rebuild。

H5：Graph Capture/Replay。

H6：CFG 条件/无条件分支。

H7：Warm Process 仍发生模型 Eviction。

H8：实际 Compute Graph 形状不同。

H9：固定基准只测短前缀。

H10：CPU/GPU Synchronization。

H11：内存驻留或 GPU Scheduling。

H12：不同阶段精度或 MatVec Dispatch。

每项必须建立：

- Source Location。
- Actual Observation。
- Controlled Test。
- Alternative Explanation。
- Measured Effect。
- Verdict。

## 41. Sliced Attention Native Candidate

根据作者源码及实际 Windows RCA，研究：

- 使用真实有效 KV 长度。
- 减少不必要 Padding。
- 合理的 KV Bucket。
- 动态长度 Attention。
- 更合适的 Graph Reuse。
- Eager 与 Graph 的真实选择。

不是强制完全移除256对齐。

GGML 某些 Flash Attention Kernel 可能依赖相应布局和对齐。

任何新实现必须满足：

- 不泄露 Future Token。
- 不读取无效 KV。
- 不破坏 GQA。
- 不改变模型语义。
- 不污染下一次请求。
- 不错误复用旧 Graph。

比较：

A0：原始256 Padding。

A1：实际长度或最小合法 Padding。

A2：其他预登记 Bucket Policy。

A3：Graph Off。

A4：阶段级合格配置。

只有真实收益超过预登记性能门槛才允许晋级。

## 42. Model Residency

历史 Windows Warm Server 仍使用默认 Stage Eviction。

必须研究：

- LM Eviction。
- NAR Eviction。
- VAE Eviction。
- 模型加载。
- 权重驻留。
- Graph Cache。
- UMA Pressure。

建立：

R0：原始 Stage Eviction。

R1：明确模型常驻。

R2：安全的部分常驻策略。

保持生成计算完全一致。

分别报告：

- Cold Start。
- First Request。
- Warm Request。
- Fully Resident Request。
- Resident Memory。
- GPU Memory Available。
- Host Memory Available。
- Swap/Page Fault。
- 实际 E2E。

模型常驻不得导致系统不稳定。

不允许把模型加载从计时中移除后宣称 Kernel 加速。

## 43. Natural Trace Reconstruction

对历史1872 Token 以及新的4500 Token 固定工作量：

建立每 Token Time Series。

分别记录：

- ABC。
- Semantic。
- Prefix。
- Context。
- Graph State。
- KV Size。
- Backend。
- Phase。

用 Context Scaling 实验重建自然生成的预期耗时。

比较：

Measured Natural Decode Time。

Predicted from Fixed-context Measurements。

Residual。

必须尽可能解释固定图12.4ms与自然调用27.3ms之间的差异。

不能只提供平均值。

Deliverables：

W13_04_CONTEXT_SCALING_MATRIX.csv

W13_04_PER_TOKEN_TIMELINE.csv

W13_04_CFG_EFFECTIVE_WORKLOAD.json

W13_04_GRAPH_BOUNDARY_RCA.md

W13_04_ATTENTION_POLICY_ABLATION.csv

W13_04_MODEL_RESIDENCY_ABLATION.csv

W13_04_FIXED_NATURAL_RECONCILIATION.json

W13_04_AR_ROOT_CAUSE_REPORT.md

---

# PART VIII — W13-05: Cross-runtime NAR Replay

## 44. 建立四层 NAR 对照

N-LS：

WSL2 SGLang Reference/Fast NAR。

N-LG：

WSL2 GGML HIP。

N-WG：

Windows GGML HIP。

N-WP：

Windows PyTorch ROCm 核心 NAR 子图，支持时。

不要先尝试完整移植 SGLang Windows Server。

优先验证实际核心算子和 NAR 子图。

## 45. 固定 NAR 输入

跨 Runtime 共享：

- Semantic Token IDs。
- Token Mapping。
- AR Prefix。
- Conditioning。
- AR KV，具备语义映射时。
- Initial Noise。
- Time Schedule。
- Actual Latent Shape。
- NAR Steps。
- Solver。
- Weight Identity。

由于不同 Runtime 的 KV Layout、精度及 Tensor Mapping 可能不同，需要建立独立转换并验证。

不能简单复用二进制 KV 文件后假设语义相同。

建议采用两类 Replay：

Replay A：

完全相同的独立算子或子图 Activation。

Replay B：

使用相同 Semantic Tokens、Noise 和 Conditioning，由各 Runtime 正确构建实际 NAR State。

分别用于纯算子性能与完整 NAR 实现比较。

## 46. NAR Precision Audit

核查实际：

- Weight dtype。
- Activation dtype。
- Solver State dtype。
- Velocity Output dtype。
- KV dtype。
- Attention Accumulation。
- Norm Precision。
- Time Embedding。
- Final Latent dtype。

历史源码观察：

Linux 作者 NAR State 使用模型 dtype。

Windows GGML Solver State 采用 Host FP32。

此差异可能显著影响实际计算及误差。

建立：

P0：原始各自精度路径。

P1：能够对齐的共同有效精度。

P2：BF16 State 独立精度实验。

P3：FP32 State Reference。

不同精度实验必须独立统计。

不能将降低 State 精度取得的收益称为同精度 Kernel Speedup。

## 47. NAR 真实矩阵

上一轮已获取实际高频 Shape：

Fused QKV：

M=4096，N=1874，K=2048。

Gate/Up：

M=12288，N=1874，K=2048。

Down Projection：

M=2048，N=1874，K=6144。

以实际当前模型再次确认。

优先对比：

- 原生 GGML MMQ。
- 原生 GGML BLAS。
- PyTorch Linear。
- 作者 Fused NAR Matrix。
- gfx1151 可用的合法 Matrix Kernel。

尤其注意：

Q8_0/Q8_1 使用逐 Block Scale。

普通 INT8 GEMM 并非天然等价。

必须验证实际 Scale、量化、累加和输出语义。

## 48. NAR Flash Attention

对比真实：

- SGLang ATen Varlen Flash Attention。
- SGLang Reference Attention。
- GGML Flash Attention。
- Windows PyTorch 支持的 Attention Backend。

固定：

Q/K/V。

Actual Context。

GQA。

Mask。

有效长度。

dtype。

记录：

- Padding。
- Attention Shape。
- Backend Dispatch。
- Layout Conversion。
- KV Concatenation。
- Cast。
- Workspace。
- Actual Operator Time。

此前 NAR 单次串行诊断：

MMQ 约300.28ms。

Flash Attention 约142.10ms。

CONT 约42.42ms。

CONCAT 约24.28ms。

上述为诊断数据，不是正式 GPU 关键路径。

本次必须取得真实固定输入 A/B。

## 49. GPU-resident Solver

当前 GGML NAR 每次 Velocity Evaluation 包含：

Host State。

Upload。

GPU Velocity。

Readback。

Host Midpoint Update。

作者 SGLang 则可将状态保留在 GPU Tensor。

研究是否能够实现：

Native HIP Device-resident Midpoint Solver。

要求：

- 32步完整执行。
- 64次 Velocity Evaluation。
- 保留原始 FP32 State 作为同精度实验。
- 不改变 Time Schedule。
- 不改变 Noise。
- 不改变 Solver 语义。

重点比较：

- Host-side Solver。
- GPU-side Solver。
- 是否减少真实同步。
- 是否支持连续执行。
- 是否支持 Graph。
- 是否改变算术顺序。
- 是否引入额外内存。

此前显式上传和回读时间很小。

因此不能假定 GPU-resident Solver 必然取得明显加速。

如果固定工作量收益不足预登记门槛，停止继续扩大该实现。

## 50. Full 32-step NAR

所有合格候选必须执行实际：

32 Midpoint Steps。

64 Velocity Evaluation/完整 Chunk。

逐步记录：

- Initial State。
- First Velocity。
- Midpoint State。
- Second Velocity。
- Updated State。
- Final Latent。

数值验证：

- Max Abs Error。
- RMSE。
- Relative Error。
- Finite Check。
- State Norm。
- Error Growth。
- First Divergence。
- Final PCM。

不能通过单次 Velocity 或单个 GEMM 成绩推断完整 NAR。

Deliverables：

W13_05_CROSS_RUNTIME_NAR_CONTRACT.json

W13_05_FIXED_NAR_FIXTURE_MANIFEST.json

W13_05_NAR_MATRIX_BACKEND_COMPARISON.csv

W13_05_NAR_ATTENTION_COMPARISON.csv

W13_05_NAR_PRECISION_ABLATION.csv

W13_05_DEVICE_RESIDENT_SOLVER_ABLATION.csv

W13_05_NAR_STEPWISE_PARITY.json

W13_05_FULL_32_STEP_COMPARISON.csv

W13_05_NAR_ROOT_CAUSE_REPORT.md

---

# PART IX — W13-06: Root-cause-driven Native Windows Acceleration

## 51. 优化必须由跨环境因果证据驱动

完成 W13-01 至 W13-05 后，建立实际性能差距归因表。

不要提前决定必须重写哪个 Kernel。

根据证据选择最有价值的方向：

- AR Attention Effective Length。
- Graph Strategy。
- Model Residency。
- BF16 Matrix Dispatch。
- Q8 Matrix Dispatch。
- NAR Flash Attention。
- GPU-resident Solver。
- HIP Runtime。
- BLAS/Tensile Solution。
- Compiler ISA。
- UMA Memory Management。

## 52. 根因决策树

### Case A

WSL2 GGML 与 Windows GGML 性能接近。

WSL2 SGLang 明显更快。

判决：

主要差距证据倾向 Runtime/Algorithm Implementation。

优先将作者有效机制迁移至 GGML。

### Case B

同源码 WSL2 GGML 明显快于 Windows GGML。

同源码 Kernel 也显示稳定差距。

判决：

主要差距证据倾向 Native Windows 与 WSL2 软件栈实现。

继续定位 HIP Runtime、Compiler、BLAS、Memory 或 Submission。

### Case C

作者和 GGML 原始生成工作量不同。

统一固定工作量后差距明显缩小。

判决：

此前端到端差距包含 Workload/Timing Confounding。

不能继续使用未对齐倍率宣传。

### Case D

WSL2 无法复现作者高性能。

需要检查作者是否使用 Native Linux、不同 Driver、不同 ROCm 或不同实际配置。

不得直接判定作者结果错误。

### Case E

多种因素均存在。

报告各条件下的独立差异及交互。

禁止简单将剩余差距归因于操作系统。

## 53. Native Windows Optimization Arms

只为已经证明的真实根因创建候选。

建议：

W-A：

合格 AR Attention/Graph 优化。

W-R：

合格 Model Residency。

W-M：

合格 Matrix Backend 优化。

W-F：

合格 NAR Attention 优化。

W-S：

合格 Device-resident Solver。

W-C：

最优合格组合。

每个优化都必须可独立关闭。

被拒绝的 YR-PERF-1.1 BF16 Semantic Head 变体和 YR-PERF-1.2 两项布局补丁继续保留 REJECTED。

除非存在新的、明确不同的可验证假设，否则不重新开展这些实验。

## 54. Windows PyTorch ROCm Bounded RCA

此前 Windows PyTorch：

fill_ 在后续隔离实验中通过。

Conv1D 返回 miopenStatusInternalError。

System32 DLL 混用出现 Access Violation。

本次优先检查：

- PyTorch Linear。
- BF16 GEMV。
- Matrix Multiplication。
- SDPA。
- ATen Varlen Flash Attention。
- NAR Reference Subgraph。

如果 Conv1D 仍然失败，不阻塞 AR/NAR 核心模块验证。

禁止重新进行已知危险的 DLL 混用。

禁止替换系统库。

如果作者核心模块在 Windows PyTorch 中具备良好性能，可作为未来第二原生后端的研究候选。

但是：

- 不替代当前 GGML Native HIP 正式验收。
- 不宣称完整 Windows SGLang 已经可用。
- 不无限投入完整框架移植。

## 55. Stop-loss Discipline

本轮每个性能候选必须经过：

1. 实际根因证据。
2. 固定输入。
3. 算子数值正确性。
4. 真实算子性能。
5. 子图性能。
6. 完整阶段性能。
7. 完整歌曲性能。

沿用前一轮5%初始性能门槛，正式适用范围和统计方法须在实验前冻结。

不接受明显 P95 回归。

每个没有取得实际收益的方向，最多开展两轮具有不同根因假设的受控优化，然后进行 Stop-loss Review。

如果没有新的可信证据，停止继续调参。

禁止为了获得78秒目标改变：

- ODE Steps。
- ABC Planning。
- Semantic Token Workload。
- Effective Attention Context。
- 音频采样率。
- 生成完整性。

Deliverables：

W13_06_CAUSAL_GAP_DECISION_MATRIX.json

W13_06_WINDOWS_NATIVE_OPTIMIZATION_PATCHES/

W13_06_NUMERICAL_PARITY.json

W13_06_FIXED_WORKLOAD_ABLATION.csv

W13_06_FULL_STAGE_ABLATION.csv

W13_06_WINDOWS_PYTORCH_CORE_RCA.md

W13_06_REJECTED_OPTIMIZATION_REGISTRY.json

W13_06_NATIVE_WINDOWS_ACCELERATION_REPORT.md

---

# PART X — W13-07: VAE Safe-path Qualification

## 56. 不允许因追求速度忽略 VAE 正确性

历史严格分块门禁：

FAIL。

525帧、Core 512、Halo 16。

最大 PCM Difference：

0.0118560791。

首个分歧：

Tensile F16 ConvTranspose GEMM。

将短窗口计算形状对齐到525列后，319488个共同上下文元素逐位一致。

但完整 VAE 严格分块仍 FAIL。

必须继续保留该判决。

## 57. 跨环境 VAE 对照

固定同一 VAE Latent。

比较：

V-LS：

WSL2 PyTorch/MIOpen。

V-LG：

WSL2 GGML HIP。

V-WG：

Windows GGML HIP。

V-CPU：

适用的独立 CPU 高精度 Reference。

记录：

- 原始 Weight。
- Runtime Weight Conversion。
- dtype。
- Compute Precision。
- VAE Core。
- Halo。
- Full-context。
- Tiled。
- Actual Backend。
- First Divergent Operator。
- PCM Difference。
- Local Seam。
- Actual Time。
- Peak Memory。

作者 PyTorch VAE 和 GGML VAE 的实际权重及算术可能不同。

必须先确认 Tensor Mapping 和数值契约。

不得将两个不同实现的差异直接判定为 Windows Bug。

## 58. Full-context Engineering Safe Path

复用 YR-PERF-1.2 已完成的：

独立 Native HIP Full-context Decoder。

最大已测试：

7500 Latent Frames。

约300秒级音频。

历史图计划：

22.32GiB。

GPU 可用内存前后差：

36.45GiB。

上述快照差不是精确峰值。

7501帧已由显式上限拒绝。

本次必须补齐：

- 独立高精度 Reference。
- 预登记数值容差。
- 真实长歌曲 Latent。
- 内存准入。
- 受控低内存拒绝。
- 失败后同进程恢复。
- 资源释放。
- 连续生成。

此前默认整窗 HIP 对 CPU 最大差约0.129777。

必须继续调查，不能因为重复运行逐位一致便宣布正确性 PASS。

## 59. VAE Precision Policy

研究：

- 原始默认 Compute。
- VAE-local FP32。
- Canonical Shape。
- 独立稳定算术路径。
- MIOpen Reference。

必须将 VAE-local 精度策略限定在对应模型作用域。

不得影响 AR/NAR 的实际精度。

## 60. 有界确定性分块研究

继续上一轮 First-divergence Ledger。

在首个 GEMM 数值对齐后，定位下一处实际分歧。

允许针对明确根因开展有限实验。

本次不允许无限扩展完整 VAE Kernel 重写。

分别判决：

VAE_TILED_STRICT_EQUALITY_GO/FAIL。

VAE_DETERMINISTIC_IMPLEMENTATION_GO/PARTIAL。

VAE_FULL_CONTEXT_NUMERICAL_GO/PARTIAL。

VAE_FULL_CONTEXT_MEMORY_ADMISSION_GO/PARTIAL。

VAE_FULL_CONTEXT_RECOVERY_GO/PARTIAL。

安全整窗通过不能覆盖严格分块 FAIL。

容差若需要调整，必须经过独立批准，并在正式验证前冻结。

Deliverables：

W13_07_CROSS_ENV_VAE_COMPARISON.csv

W13_07_VAE_HIGH_PRECISION_REFERENCE.json

W13_07_VAE_DIVERGENCE_LEDGER.jsonl

W13_07_FULL_CONTEXT_MEMORY_ADMISSION.json

W13_07_LOW_MEMORY_RECOVERY_RECEIPTS.jsonl

W13_07_REAL_LONG_AUDIO_LATENT_RESULTS.csv

W13_07_VAE_SAFE_PATH_QUALIFICATION.md

---

# PART XI — W13-08: Complete-song Performance Qualification

## 61. 正式实验臂

至少建立以下可执行 Arm：

| ID | Environment | Runtime | Purpose |
|---|---|---|---|
| L-S0 | WSL2 | 作者原始 SGLang | 原始基线 |
| L-S1 | WSL2 | 作者优化 SGLang | 高性能复现 |
| L-G0-B | WSL2 | GGML BF16 | 同 Runtime |
| W-G0-B | Windows | GGML BF16 | 同 Runtime |
| L-G0-Q | WSL2 | GGML Q8_0 | 同 Runtime |
| W-G0-Q | Windows | GGML Q8_0 | 同 Runtime |
| W-G1-B | Windows | 合格 BF16 候选 | 原生优化 |
| W-G1-Q | Windows | 合格 Q8 候选 | 原生优化 |
| W-P | Windows | PyTorch 核心模块 | 条件性诊断 |

未通过前置资格的 Arm 不强行运行。

保留明确的 BLOCKED/NOT_RUN/REJECTED。

## 62. 历史与长歌曲范围

Level A：

历史约68–75秒的中英文完整歌曲。

Level B：

作者实际请求，取得时。

Level C：

冻结的180秒级自然完整歌曲。

Level D：

4500 Token 固定 Decode，以及对应真实固定 NAR 工作量。

Level D 不计入自然完整歌曲资格。

## 63. Performance Benchmark

主要候选建立：

至少3次独立冷进程。

至少10次暖进程请求，用于探索分布。

真实180秒级中英文任务。

如果资源不足，优先保证相同工作量的配对数量，并诚实报告范围。

不需要为每个已经拒绝的 Kernel 再执行大量完整歌曲。

必须记录：

- Actual ABC Tokens。
- Actual Semantic Tokens。
- Actual CFG Branches。
- Actual Context。
- Semantic tok/s。
- NAR Setup。
- Actual NAR Steps。
- Actual Velocity Count。
- Actual Chunk Count。
- VAE Policy。
- Actual Audio Duration。
- E2E。
- RTF。
- Memory。
- EOS。
- Truncation。
- Failure Count。

## 64. 性能目标

作者目标：

180秒完整音乐。

78秒生成。

RTF=0.433333。

Realtime Speed=2.307692。

正式区分：

G1：

RTF≤1。

G2：

RTF≤0.5。

G3：

RTF≤1/3。

Author-level：

在作者相同工作量、相同计时边界和数值契约下，接近78秒参考。

建议预先登记两个作者性能目标：

目标 A：

180秒同级完整歌曲达到不超过90秒，即至少2×实时。

目标 B：

作者精确匹配请求达到78秒参考范围。

如果作者原始重复测量无法取得，目标 B 只能签发单次或限定范围的性能观察，不能宣称统计等价。

达到2×实时不代表已经完全复现作者优化。

单个请求达到目标不等于完整 Profile 达到正式资格。

## 65. 完整阶段对照表

最终必须提供：

| Metric | WSL2 SGLang Base | WSL2 SGLang Opt | WSL2 GGML BF16 | Windows GGML BF16 | WSL2 GGML Q8 | Windows GGML Q8 | Windows Candidate |
|---|---:|---:|---:|---:|---:|---:|---:|
| Actual Audio Duration | 实测 | 实测 | 实测 | 实测 | 实测 | 实测 | 实测 |
| ABC Tokens | 实测 | 实测 | 实测 | 实测 | 实测 | 实测 | 实测 |
| Semantic Tokens | 实测 | 实测 | 实测 | 实测 | 实测 | 实测 | 实测 |
| Effective CFG | 实际 | 实际 | 实际 | 实际 | 实际 | 实际 | 实际 |
| Model Loading | 实测 | 实测 | 实测 | 实测 | 实测 | 实测 | 实测 |
| ABC Time | 实测 | 实测 | 实测 | 实测 | 实测 | 实测 | 实测 |
| Semantic Prefill | 实测 | 实测 | 实测 | 实测 | 实测 | 实测 | 实测 |
| Semantic Decode | 实测 | 实测 | 实测 | 实测 | 实测 | 实测 | 实测 |
| Semantic tok/s | 实测 | 实测 | 实测 | 实测 | 实测 | 实测 | 实测 |
| NAR Setup | 实测 | 实测 | 实测 | 实测 | 实测 | 实测 | 实测 |
| NAR 32-step | 实测 | 实测 | 实测 | 实测 | 实测 | 实测 | 实测 |
| VAE Time | 实测 | 实测 | 实测 | 实测 | 实测 | 实测 | 实测 |
| Audio Export | 实测 | 实测 | 实测 | 实测 | 实测 | 实测 | 实测 |
| Cold E2E | 实测 | 实测 | 实测 | 实测 | 实测 | 实测 | 实测 |
| Warm E2E | 实测 | 实测 | 实测 | 实测 | 实测 | 实测 | 实测 |
| Resident E2E | 实测 | 实测 | 实测 | 实测 | 实测 | 实测 | 实测 |
| RTF | 实测 | 实测 | 实测 | 实测 | 实测 | 实测 | 实测 |
| Realtime Speed | 实测 | 实测 | 实测 | 实测 | 实测 | 实测 | 实测 |
| Peak Memory | 实测 | 实测 | 实测 | 实测 | 实测 | 实测 | 实测 |

未执行单元写明状态。

禁止填写理论估算冒充实测。

## 66. Bounded Quality Smoke

对经过合格数值与实际性能验收的最终候选执行小规模质量筛查。

优先复用上一轮预登记的32候选设计。

如果先前名册未正式冻结，先冻结再执行。

验证：

- 完整歌曲。
- 双 EOS。
- 音频有效性。
- Lyrics Consistency。
- 语言。
- 可听伪影。
- Local Seam。
- 异常静音。
- Clipping。
- 基础风格一致性。

没有人工独立听评时必须标记 HUMAN_REVIEW_PENDING。

本轮暂不启动完整96候选正式质量实验及384候选 WildSongBench 全量评测。

没有正式五指标质量结果，不允许签发官方质量对齐或产品发布 GO。

## 67. Runtime Stability

对最终 Windows 候选执行：

- 冷启动。
- 暖进程。
- 连续不同请求。
- 长 Context。
- 长 NAR。
- VAE 内存准入。
- 请求取消。
- 失败恢复。
- Graph Cache。
- GPU 内存释放。

优先完成至少10次连续有效完整生成。

原正式30请求稳定性未完成时，保持相应状态。

Deliverables：

W13_08_COMPLETE_SONG_ROSTER.json

W13_08_COMPLETE_SONG_RECEIPTS.jsonl

W13_08_COMPLETE_STAGE_SCOREBOARD.csv

W13_08_180S_REALTIME_QUALIFICATION.json

W13_08_AUTHOR_LEVEL_COMPARISON.json

W13_08_BOUNDED_QUALITY_RESULTS.jsonl

W13_08_RUNTIME_RELIABILITY.jsonl

W13_08_FINAL_CANDIDATE_SELECTION.md

---

# PART XII — W13-09: Independent Evidence Assurance & Research Closure

## 68. Independent Auditor

从原始证据重新派生：

- Actual Environment。
- Windows/WSL2。
- gfx1151。
- Source SHA。
- Model SHA。
- Actual Loaded Runtime。
- Actual Backend。
- Effective Generation Configuration。
- ABC EOS。
- Semantic EOS。
- Actual Token Count。
- Actual NAR Step Count。
- Actual Velocity Count。
- Audio Duration。
- RTF。
- Fixed-workload Speedup。
- Cross-runtime Gap。
- Cross-environment Gap。
- VAE Gate。
- Author Reproduction Scope。
- Engineering Promotion。

不得信任由 Benchmark Runner 自己生成的 PASS 字符串。

## 69. 补齐历史 Mutation Assurance

YR-PERF-1.2：

已实际注入12项 Mutation。

12项均检测成功。

完整30项尚未完成。

本轮必须先读取历史 Mutation Ledger。

确认剩余18项具体内容。

在兼容的原始协议和隔离证据副本上补齐实际覆盖。

如果部分 Mutation 已因协议变化不适用：

明确记录依据并提交独立审阅。

不得仅新增18个测试函数却不执行实际 Mutation。

不得修改冻结原始证据。

## 70. 新增跨环境专项 Mutation

至少覆盖：

M31：WSL2 结果冒充 Native Linux。

M32：WSL2 结果冒充 Windows Native HIP。

M33：错误物理 GPU。

M34：不同模型 Revision 被视为相同。

M35：BF16 与 Q8_0 被标为相同精度。

M36：Requested Semantic Budget 冒充 Effective Budget。

M37：预生成 ABC 冒充现场生成。

M38：预生成 Semantic Token 冒充完整生成。

M39：CFG Branch Count 不一致。

M40：4500 Token 固定 Replay 冒充自然完整歌曲。

M41：40秒音乐冒充180秒音乐。

M42：Warm Process 冒充 Fully Resident。

M43：Server-only Time 冒充 Client E2E。

M44：PR #38 TopK 微基准冒充完整音乐4倍加速。

M45：PR #3 NVIDIA Kernel 冒充 gfx1151 实际 Dispatch。

M46：未命中的 Fast NAR 被标为已启用。

M47：改变 NAR State 精度冒充同精度优化。

M48：删除 OOM/Timeout/Failed Attempt。

M49：未对齐 Runtime 的差距冒充 OS-only Effect。

M50：作者78秒口头反馈冒充独立实测。

所有 Mutation 必须具有：

- 实际注入。
- Fingerprint Before/After。
- Expected Violation Code。
- Actual Violation Code。
- Auditor Exit Status。
- Pristine Control。
- 原始证据保护验证。

Harness Exception 不得计入 KILLED。

## 71. Causal Attribution Quality

最终根因必须分为：

CONFIRMED_CAUSAL。

SUPPORTED_BUT_NOT_ISOLATED。

HYPOTHESIS_REJECTED。

NOT_ESTABLISHED。

BLOCKED。

每个 Confirmed Causal Factor 应至少有：

实际源码。

原始失败或性能差距。

固定输入。

单因素控制。

相反对照。

实际效果。

可重复证据。

不得使用仅凭源码推测的因果结论。

## 72. PR #25 Research Closure

本轮完成后，准备科研收口。

科研合并资格与产品晋级资格分开。

即使没有达到78秒，只要：

- 研究假设得到真实验证。
- 原因和负面结果保存。
- 默认 Runtime 不被未合格补丁污染。
- 原始证据完整。
- CI 通过。
- 独立审阅准备完成。

即可作为科研收口候选。

不得为了追求性能目标无限延长 PR。

但没有机主明确授权，不实际合并。

## 73. Engineering Promotion Manifest

分类：

A：已验证基线资产。

B：已合格优化候选。

C：研究工具。

D：负面实验。

E：尚未关闭的正确性问题。

每项绑定：

- Source。
- Exact Commit。
- Patch Hash。
- Author。
- License。
- Physical GPU。
- Native/WSL2。
- Operator Contract。
- Numerical Evidence。
- Performance Scope。
- Supported Workload。
- Resource Cost。
- Known Limitations。
- Rollback。
- Independent Review。

WSL2 优化只能先作为 WSL2 实验资产。

不能直接批准 Windows Native 产品晋级。

## 74. Upstream Contribution Packages

如确认以下实际问题：

- Windows HIP Runtime。
- gfx1151 BLAS/Tensile。
- Windows Native Flash Attention。
- GGML Graph。
- Q8 MatVec。
- SGLang WSL Compatibility。
- VAE Shape-dependent Arithmetic。

为对应社区准备：

- Minimal Reproducer。
- Exact Environment。
- Source-level RCA。
- Expected vs Actual。
- Fixed-workload Performance。
- Numerical Evidence。
- Minimal Patch。
- Regression Tests。
- Scope and Limitations。

不得在缺乏因果证据时向 AMD 或其他社区错误归责。

未经授权，不实际提交上游 PR。

## 75. Security & License

公开仓禁止提交：

- 模型权重。
- 受限第三方歌词。
- 原始 Benchmark 转写。
- 未确认分发权利的音频。
- 大型真实 Activation。
- Credential。
- 私有主机信息。
- SDK Binary。
- 未确认分发权利的 HIP DLL。

所有第三方修改保留原作者归属及许可证。

原始音频和实验文件保存在授权本地证据空间。

提交脱敏指标、Hash、复现脚本、最小 Patch、合成 Fixture 和研究报告。

## 76. GitHub Delivery

交付到：

AIwork4me/YuE2-ROCm-Research。

建议更新 PR 标题：

[YR-PERF-1.3] Author Optimization Reproduction on WSL2, Cross-environment Causal Attribution and Windows Native HIP Acceleration

提交：

- 完整环境探测工具。
- Windows Host Orchestrator。
- WSL2 Setup/Doctor。
- Generation Contract Auditor。
- Author Reproduction Scripts。
- Cross-environment Benchmarks。
- Numerical Tests。
- 根因级优化 Patch。
- Negative Results。
- Evidence Auditor。
- Mutation Results。
- 英文摘要。
- 中文报告。

运行适用 CI：

Windows CPU。

Ubuntu CPU。

Observation Tests。

Evidence Tests。

Existing Repository Regression。

Public Evidence Guard。

实际 Windows/WSL2 GPU 验收。

最终核查：

- Repository ID。
- Local HEAD。
- Remote HEAD。
- PR HEAD。
- Base。
- Exact-head CI。
- Frozen Evidence。
- 其他研究分支未被本次修改。
- Worktree。

CI 尚未完成时标记 PENDING。

不得继承旧提交的 CI。

## 77. Resource Release

结束本次实验后：

- 停止 Windows Mission Worker。
- 停止 WSL2 Mission Worker。
- 停止本任务启动的 SGLang 服务。
- 停止 GGML 服务。
- 停止本任务 Profiler。
- 确认输出文件写入完成。
- 确认本任务无残留 GPU Allocation。
- 确认 Lease 释放。
- 保留已校验模型缓存。
- 保留可复现隔离环境。
- 封存全部原始证据。

不终止其他 Distribution 或其他项目。

不无条件执行 wsl --shutdown。

若需要终止专属研究 Distribution，必须确认它只承载本任务且不会影响其他工作。

---

# PART XIII — Execution Plan & Dependencies

## Wave 0 — Freeze and Dual-environment Admission

执行 W13-00 的历史冻结、源码核验及 WSL2 Doctor。

优先确认：

Windows Native 基线仍然有效。

WSL2 可实际运行 gfx1151 HIP Kernel。

作者代码与当前 WSL ROCm 栈兼容。

退出：

WINDOWS_WSL2_PHYSICAL_ADMISSION_GO。

或真实 BLOCKED。

## Wave 1 — Author Reproduction

执行 W13-01。

先最小算子、再短曲、最后作者完整请求。

目标：

复现作者原始与优化路径。

确认78秒是否对应实际180秒音乐。

## Wave 2 — Author Causal Ablation

执行 W13-02。

优先：

Sliced Attention。

BF16 GEMV。

MIOpen。

Fast NAR。

Fast TopK。

以真实收益更新优先级。

## Wave 3 — Same-runtime Cross-environment

执行 W13-03。

建立：

Windows GGML vs WSL2 GGML。

同 Kernel Windows vs WSL2。

这是区分 Runtime 与环境差异的关键实验。

## Wave 4 — Targeted Root Cause

执行 W13-04。

执行 W13-05。

重点：

AR 12.4ms vs 27.3ms。

Context Scaling。

NAR Matrix。

NAR Flash Attention。

Solver State。

## Wave 5 — Native Windows Optimization

执行 W13-06。

只修复已经通过因果实验确认的高价值问题。

执行 W13-07 的 VAE 安全工程资格。

VAE 可以在前置冻结完成后适时穿插，不必等待所有性能实验结束。

## Wave 6 — Complete-song Validation

执行 W13-08。

建立历史歌曲与180秒级音乐正式对照。

优先验证 G1、G2 和作者级性能。

## Wave 7 — Independent Assurance

执行 W13-09。

完成：

剩余历史 Mutation。

新增跨环境 Mutation。

科研资产分类。

独立审阅准备。

精确 HEAD CI。

GitHub 交付。

GPU 释放。

如果 WSL2 准入出现外部阻塞，不得整个 Mission 停止。

继续 Windows 本地的 AR Scaling、NAR Matrix、VAE 和独立 Kernel 可执行任务。

---

# PART XIV — Qualification Gates

建立新的版本化后继账本。

不得覆盖历史 YP-G14、YP11-G17、YP12-G24 等真实 FAIL。

| Gate | Mandatory Predicate |
|---|---|
| YP13-G01 | 历史证据完整性 |
| YP13-G02 | Windows Native HIP 基线有效 |
| YP13-G03 | WSL2 gfx1151 实际物理准入 |
| YP13-G04 | 作者源码及 Kernel 引用核验 |
| YP13-G05 | Author Effective Generation Contract |
| YP13-G06 | 作者78秒原始证据 |
| YP13-G07 | 作者 SGLang Source Reproduction |
| YP13-G08 | 作者原始性能复现 |
| YP13-G09 | 作者优化性能复现 |
| YP13-G10 | Attention Causal Ablation |
| YP13-G11 | GEMV Causal Ablation |
| YP13-G12 | TopK Correctness and Attribution |
| YP13-G13 | MIOpen Causal Ablation |
| YP13-G14 | Fast NAR Causal Ablation |
| YP13-G15 | Same-source GGML Cross-environment |
| YP13-G16 | Same-kernel Cross-environment |
| YP13-G17 | AR Context Scaling RCA |
| YP13-G18 | Fixed/Natural Decode Gap Closure |
| YP13-G19 | NAR Matrix/Attention RCA |
| YP13-G20 | Cross-runtime 32-step NAR |
| YP13-G21 | Native Windows Fixed-workload Speedup |
| YP13-G22 | Native Windows Complete-song Speedup |
| YP13-G23 | VAE Full-context Numerical Qualification |
| YP13-G24 | VAE Memory Admission and Recovery |
| YP13-G25 | VAE Strict Tiled Equality |
| YP13-G26 | 180秒级自然完整歌曲 |
| YP13-G27 | G1 Realtime |
| YP13-G28 | G2 Realtime |
| YP13-G29 | G3 Realtime |
| YP13-G30 | Author-level Performance |
| YP13-G31 | Bounded Quality and Reliability |
| YP13-G32 | Independent Evidence and Mutation Assurance |
| YP13-G33 | Security, License and Exact-head CI |
| YP13-G34 | Research Closure / Independent Promotion Review |

允许：

PASS。

FAIL。

PARTIAL。

NOT_RUN。

NOT_ESTABLISHED。

NOT_APPLICABLE。

BLOCKED。

REVIEW_PENDING。

科研任务完成、科学假设成立、性能目标达到、产品资格通过必须分开判决。

不能为了使整体 Mission PASS 而降低历史门禁。

---

# PART XV — Repository Layout

新增：

research/windows_gfx1151/yr_perf_1_3/

reports/windows_gfx1151/yr_perf_1_3/

patches/yr_perf_1_3/

scripts/yr_perf_1_3/

tests/yr_perf_1_3/

建议脚本：

```text
scripts/yr_perf_1_3/
    host_doctor.ps1
    wsl_doctor.sh
    run_experiment.ps1
    setup_author_wsl.sh
    build_ggml_windows.ps1
    build_ggml_wsl.sh
    audit_effective_contract.py
    run_author_ablation.py
    run_cross_env_benchmark.py
    run_ar_context_scaling.py
    run_nar_replay.py
    run_vae_qualification.py
    verify_evidence.py
    summarize_results.py
```

以上为建议文件结构，允许按真实实现调整。

所有实际执行过的命令及参数必须进入复现文档。

必须交付：

MISSION_SPEC.md

MISSION_STATE.json

TASK_LEDGER.json

DECISIONS.md

BLOCKERS.md

BASELINE_FREEZE_MANIFEST.json

SOURCE_PROVENANCE.json

WINDOWS_ENVIRONMENT_LOCK.json

WSL_ENVIRONMENT_LOCK.json

AUTHOR_EVIDENCE_STATUS.json

GENERATION_CONTRACT.json

EXPERIMENT_PROTOCOL.json

PATCH_MANIFEST.json

EVIDENCE_INDEX.json

CAUSAL_ATTRIBUTION_LEDGER.json

QUALIFICATION_GATE_LEDGER.json

ENGINEERING_PROMOTION_MANIFEST.json

REPRODUCTION_WINDOWS.md

REPRODUCTION_WSL2.md

SUMMARY_EN.md

FINAL_REPORT_CN.md

---

# PART XVI — Final Research Report

最终中文报告：

reports/windows_gfx1151/yr_perf_1_3/FINAL_REPORT_CN.md

必须包含：

## A. Executive Verdict

- 作者代码是否复现。
- 作者78秒是否复现。
- WSL2 是否达到高性能。
- Windows Native 是否取得因果加速。
- 真实差距主要来自哪里。
- 当前是否达到 G1/G2/G3。
- 是否达到作者级性能。
- VAE 工程资格。
- 科研收口。

## B. Physical Host and Software Identity

同一物理主机、Windows、WSL2、GPU、Driver、ROCm、Compiler、Library。

## C. Author Source and Kernel Audit

PR #5、PR #3、PR #38、上游代码及真实适用性。

## D. Generation Contract Alignment

ABC、Semantic Budget、CFG、32步、64次求值、VAE、EOS、实际音频时长、计时边界。

## E. Author Performance Reproduction

500秒基线、78秒优化是否真实复现。

缺失证据。

实际差异。

## F. Author Optimization Attribution

Attention、GEMV、TopK、MIOpen、Fast NAR、Graph。

## G. Same-runtime Cross-environment

Windows GGML vs WSL2 GGML。

## H. Same-kernel Cross-environment

同源码 Kernel、编译器、ISA、Runtime 和性能。

## I. AR Scaling RCA

完整 Context Scaling。

Fixed Decode 与 Natural Decode 差距。

Graph、KV、CFG 和模型驻留。

## J. Cross-runtime NAR

Matrix、Attention、State Precision、GPU Solver、64次 Velocity。

## K. Native Windows Optimization

真实根因、最小修复、数值正确性和实际收益。

## L. VAE Numerical & Safe Path

高精度参考、严格分块、整窗、长曲、内存准入、恢复。

## M. Complete-song Scoreboard

全环境、全阶段、实际工作量和 RTF。

## N. Performance Gap Decomposition

明确：

- Workload Effect。
- Precision Effect。
- Runtime Effect。
- Environment/Software Stack Effect。
- Timing Boundary Effect。
- Interaction。
- Unexplained Residual。

只有实际可识别的因素才填写定量贡献。

禁止对无法识别的因素强行给出百分比。

## O. Quality and Reliability

实际范围、失败、未执行资格。

## P. Evidence Assurance

历史 Mutation、新增 Mutation、独立复算。

## Q. Engineering Promotion

可晋级候选与拒绝资产。

## R. Upstream Opportunities

实际适合提交的 AMD/GGML/SGLang 技术贡献。

## S. Remaining Work

需要原生 Linux 复验的范围。

需要作者补充的证据。

正式96候选及 WildSongBench 五指标。

便携运行时。

独立产品验收。

## T. Final Git and Resource State

精确 HEAD。

CI。

GPU Release。

证据完整性。

---

# PART XVII — Definition of Done

本次最希望取得：

YR_PERF13_WSL2_GFX1151_ROCM_GO

YR_PERF13_AUTHOR_CONTRACT_ALIGNMENT_GO

YR_PERF13_AUTHOR_SOURCE_REPRODUCTION_GO

YR_PERF13_AUTHOR_78S_REPRODUCTION_GO

YR_PERF13_AUTHOR_OPTIMIZATION_CAUSAL_ATTRIBUTION_GO

YR_PERF13_SAME_RUNTIME_CROSS_ENV_GO

YR_PERF13_SAME_KERNEL_CROSS_ENV_GO

YR_PERF13_AR_SCALING_ROOT_CAUSE_CLOSED

YR_PERF13_NAR_CROSS_RUNTIME_ROOT_CAUSE_CLOSED

YR_PERF13_WINDOWS_NATIVE_SPEEDUP_GO

YR_PERF13_WINDOWS_NATIVE_2X_REALTIME_CANDIDATE

YR_PERF13_WINDOWS_AUTHOR_LEVEL_CANDIDATE

YR_PERF13_VAE_SAFE_DECODE_GO

YR_PERF13_EVIDENCE_ASSURANCE_GO

YR_PERF13_RESEARCH_CLOSURE_CANDIDATE

以上均为期望判决，不是预先授予的资格。

本次最重要的成果是科学回答：

在同一台8060S主机上，作者高性能路径究竟快在哪里？

Windows Native 与 WSL2 的差距究竟来自哪里？

哪些作者优化可以真实迁移至 Windows Native HIP？

能否在完整 ABC、32步 Midpoint、自然结束和数值正确性约束下，达到接近作者的完整音乐生成性能？

不能因为使用 WSL2 获得高性能，就宣称 Windows Native HIP 已经获得同等性能。

不能因为 WSL2 结果与 Windows 不同，就直接归因于操作系统。

不能因为没有获得作者原始请求，就停止所有可执行研究。

不能因为未达到78秒，就隐藏负面结果。

立即开始执行。

首先冻结 Windows 基线并完成 WSL2 ROCm 实际物理准入。

其次复现作者原始和优化路径。

然后进行生成契约、同 Runtime、同 Kernel 和同固定工作量对照。

最后根据已确认根因实施 Windows Native HIP 优化，并完成 VAE 工程安全资格。

所有成果提交到 AIwork4me/YuE2-ROCm-Research，优先继续 Draft PR #25。

完成精确 HEAD、CI、独立证据审计、历史证据保护及 GPU 资源释放后，向我提供完整中文科研报告。