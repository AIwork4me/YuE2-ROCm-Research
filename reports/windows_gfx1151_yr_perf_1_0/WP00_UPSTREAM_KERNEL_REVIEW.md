# WP00 作者 Kernel 与 RC7 证据

## BF16 GEMV

原作者为 `yiakwy-xpu-ml-framework-team`。SGLang PR #5 的 `gemv_amdgpu.cu`（Apache-2.0）使用每 block 128 线程、四个 wave32、每 wave 四行。输入 `x` 每 block 进入 LDS 一次，权重按 16 字节读取，FP32 累加和 shuffle 归约后写 BF16。Python 入口为 `gemv_amdgpu.linear`，使用 Torch cpp extension JIT，根据设备的 `gcnArchName` 生成编译参数。在模型内只改写无 bias 的 BF16 Linear，batch 为一且输入连续、`K % 8 == 0` 才走专用路径。连续性不保证子视图的基址 16 字节对齐。源码中的标量尾循环也无法补救不对齐的权重行。Windows 移植还需审查 LLP64 下以 `long` 计算行地址的范围以及同一设备与 stream 的契约。 [PR #5](https://github.com/yiakwy-xpu-ml-framework-team/AMD-sglang-benchmark-fork/pull/5) · [固定 Kernel 源码](https://github.com/yiakwy-xpu-ml-framework-team/AMD-sglang-benchmark-fork/blob/3ec259fc297582d343d5791060aa64b9441e6c51/python/sglang/srt/models/yue2/csrc/gemv_amdgpu.cu)

当前研究的 AOT 补丁保留设备计算，用独立测试程序供给对齐的 BF16 权重和输入。该实验绕开 Torch JIT、ABI 与服务端。GGML 的 BF16 权重路径必须按实际 `src1` 类型与输出布局另行对比。直接接入 BF16 输入及输出的作者函数可能改变 GGML 的数值契约。

## Fast TopK

PR #38 的 gfx1151 路径用 L2 scratch 保存分区直方图，再合并阈值和候选。输入粗粒度 key 被钳制到 `[0,255]`，阈值桶再用残数分辨。PR #5 wrapper 以行最大值平移并钳制输入，宽动态范围可折叠不同值。它还做 k 补齐、gather、可选排序和 dtype 转换，工作区按形状复用。Kernel-only 结果不含这些成本，跨 stream 复用缓冲及 tie、NaN、±Inf、`sorted_index` 契约需分别核对。 [PR #38](https://github.com/yiakwy-xpu-ml-framework-team/flash-float-jit-kernels/pull/38) · [固定 AMDGPU TopK 源码](https://github.com/yiakwy-xpu-ml-framework-team/flash-float-jit-kernels/blob/f475f82c27c120d11f1f58e0123a5bce030246e7/jit_kernel/csrc/topk_indexer/strix_halo/topk_fb_harnessed.cuh) · [RC7 失败 RCA](https://github.com/AIwork4me/YuE2-ROCm-Research/blob/5d59f5b3d969eb57ea74da7d949dd088d6755836/reports/w7900_rc7/09_FAILURE_RCA.md)

## 历史测量范围

| 机制 | W7900D 上的历史结果 |
|---|---|
| BF16 LM Head | `184704 × 2048`，2.304×，见固定输入微基准 |
| AR decode | 23.3 → 18.95 ms/token，报告约降 21%，不同轨迹需对齐工作量 |
| MIOpen FAST | 固定 VAE 案例，130.28 秒音频，213.31 → 3.69 秒；PR #5 的 MIOpen 主张未给出对应实现，RC7 FAST 配置属于独立实验 |
| 固定预算冷态请求 | 145.52 → 60.76 秒 |
| 固定预算温态 P50 | 67.00 → 54.21 秒，每臂 3 个 seed；逐请求记录为 40 秒预算截断 |
| TopK wrapper | W7900D 上真实形状 0.59×–0.74× |
| 强制 SDPA | W7900D 上失去已验证的 ATen varlen flash 路径，未入选 |

[RC7 GEMV](https://github.com/AIwork4me/YuE2-ROCm-Research/blob/5d59f5b3d969eb57ea74da7d949dd088d6755836/reports/w7900_rc7/04_GEMV_RESULTS.json) · [RC7 VAE](https://github.com/AIwork4me/YuE2-ROCm-Research/blob/5d59f5b3d969eb57ea74da7d949dd088d6755836/reports/w7900_rc7/05_MIOPEN_VAE_RESULTS.json) · [RC7 消融](https://github.com/AIwork4me/YuE2-ROCm-Research/blob/5d59f5b3d969eb57ea74da7d949dd088d6755836/reports/w7900_rc7/06_ABLATION_MATRIX.csv) · [RC7 逐请求记录](https://github.com/AIwork4me/YuE2-ROCm-Research/blob/5d59f5b3d969eb57ea74da7d949dd088d6755836/reports/w7900_rc7/07_END_TO_END_PERFORMANCE.csv)

RC7.2 报告把历史 Q3O 30 秒截断归因到评测输入，并记录全长修正。RC7.3-A 仅重核报告级数据，并记录自然时长目标 1/40。Windows 必须独立建立完整曲、全长评价和可复核分母。 [RC7.2](https://github.com/AIwork4me/YuE2-ROCm-Research/blob/5d59f5b3d969eb57ea74da7d949dd088d6755836/reports/w7900_rc7_2/FINAL_REPORT_ZH.md) · [RC7.3-A](https://github.com/AIwork4me/YuE2-ROCm-Research/blob/5d59f5b3d969eb57ea74da7d949dd088d6755836/reports/w7900_rc7_3_a/RC73_A_REPORT.md)
