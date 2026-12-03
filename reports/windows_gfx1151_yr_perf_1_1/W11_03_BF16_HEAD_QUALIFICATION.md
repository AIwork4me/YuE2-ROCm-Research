# W11-03 BF16 分相 LM Head

适配版沿用原作者的四个 Wave32、每 wave 四行及 LDS 输入复用。LLVM/HIP 新实现以 FP32 保留激活和输出，BF16 权重原样读取。Guard 检查 gfx1151、Wave32、F32 输入输出、两相位实际尺寸、连续和对齐、单列及 GPU Buffer 类型。使用 size_t 寻址，Semantic 切片从上游 GGML 的实际 view 指针读取。Apache-2.0 授权及原作者归属随补丁交付。 [上游 PR #5](https://github.com/yiakwy-xpu-ml-framework-team/AMD-sglang-benchmark-fork/pull/5)

使用已校验 BF16 GGUF 真实权重和固定合成 FP32 激活，以现有 GGML 算子路径为基准。两相位、两臂各三进程，每进程 20 次预热和 100 次阻塞计时。所有测试进程都满足冻结的逐元素 FP64 约束。适配版各过程均产生真实 gfx1151 dispatch 标记。 [逐样本记录](W11_03_BF16_HEAD_SAMPLES.csv) · [误差与单进程统计](W11_03_BF16_HEAD_SUMMARY.json)

| 相位 | GGML P50 | 适配版 P50 | 判决 |
|---|---:|---:|---|
| Semantic 32,769 × 2,048 | 0.731 ms | 1.395 ms | 约 1.91 倍耗时，拒绝晋级 |
| ABC 151,849 × 2,048 | 5.825 ms | 4.384 ms | GGML 各进程 P50 3.20–6.09 ms，收益稳定性未建立 |

表格 P50 合并三进程的 300 个样本。Semantic 候选方向有可重复的负结果，保留为 opt-in 研究补丁。适配版的资格限定于独立 GGML 图、两种真实权重切片和合成激活。完整模型中的适配版 dispatch、真实激活、固定 prefix 和跨形状 Guard 回归尚缺。原 GGML 路径的完整模型输出另由 W11-01 观测。
