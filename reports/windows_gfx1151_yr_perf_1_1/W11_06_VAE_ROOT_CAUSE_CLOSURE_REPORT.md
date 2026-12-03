# W11-06 VAE 数值 RCA

默认 core 512、halo 16 的固定 525 帧样本复现历史 RED，tiled 与 untiled WAV 均与历史 SHA-256 一致。首个 PCM 分歧在 983,040 帧，最大绝对误差 0.0118560791。CPU 及 HIP full-context crop 控制分别逐位匹配其整窗参考。短窗口左边界 496–498 帧有真实卷积 padding 差异，分析共同上下文从 499 帧开始。

默认精度时，首个 CONV1D 的 IM2COL、MUL_MAT、CONT 和加 bias，以及首个 Snake 与随后的 CONT 在 499–524 帧逐位一致。第一处分歧是首个转置卷积的 MUL_MAT，发生在 col2im 之前。FP16 weight 为 GGML [2048,12288]，FP32 activation 是 [2048,525] 或 [2048,29]。共同上下文的 319,488 个输出中 282,176 个不同，最大绝对差 0.00634765625。分段观测的 WAV 复现未插桩对应臂，排除了分段观测造成此 PCM 结果的解释。 [逐层对照](W11_06_FIRST_TRANSPOSE_COMPARISON.json)

独立从预置 F32 VAE GGUF 加载相同 runtime FP16 权重并重放实际 FP32 激活，只执行该 MUL_MAT。默认配置两种形状的完整算子结果各自与全图观测逐字节相同。此前两个尺寸均超过该源代码 MMF 列阈值，正常走 BLAS。对该节点指定 GGML_PREC_F32 后，共同上下文逐位相等。该控制锁定 BLAS 精度与形状的交互，但没有定位到 rocBLAS 内部的具体 solution、累加顺序或构成库缺陷的独立证据。 [单算子复现](W11_06_VAE_MINIMAL_REPRODUCER.json)

全局 BLAS FP32 降低了最终 PCM 误差，首个卷积自身随形状出现约 1.04×10⁻⁷ 残差。局部补丁试验对全部六个转置卷积的 GEMM 请求 F32，范围限制在 VAE，整曲最大差降为 0.0081176758。严格 PCM 仍失败。两种精度控制均保持研究状态。历史 YP-G14 和新严格门禁的判决均为 FAIL。替代容差及听感标准暂无独立批准。 [全局精度和整窗对照](W11_06_VAE_NUMERICAL_COMPARISON.json) · [局部精度试验](W11_06_VAE_SCOPED_F32_CONTROL.json)
