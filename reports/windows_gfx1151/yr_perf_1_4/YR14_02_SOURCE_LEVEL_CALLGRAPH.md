# YR14-02 Semantic AR 源码调用链

冻结引擎为 `81f3200e8b138b9a20077422d40bcfaaf204b353`，GGML 为 `39927eae359a6a57118c179e63287d699627fb20`。以下行号指固定源。

| 环节 | 固定源与行为 |
|---|---|
| 自然请求 | `src/pipeline.h:532` 的 `pipeline_generate` 执行 Score、根据生成结果构造 Semantic 前缀，并在 817–851 行调整 KV 容量后启动 Semantic 生成。 |
| Prefill | `src/generate.h:63` 的 `yue2_prefill` 清理或复制序列 KV，调用 `qw3lm_forward`。固定英文请求实际前缀为 902 token，CFG=1。 |
| 自然采样 | `src/generate.h:191–260` 处理 CFG、分布、随机抽样、EOS、进度日志和可选 attention mask，逐 token 调用 `qw3lm_forward_batch`。自然 EOS 也进一次前向，以便后续 NAR 使用完整 KV。 |
| 历史连续回放 | `scripts/yr_perf_1_3/ar_context_scaling.cpp:58–82` 以 902 个合成 token prefill，使用 5632 的 KV 容量及合成连续 token，调用同一个 `qw3lm_forward_batch`。计时在逐次结果检查和 CSV 输出之前停止。 |
| GGML 图键 | `src/qwen3-lm.h:712–731` 比较 256 对齐的上下文、批大小、起始 KV 槽、logits 区间和 KV epoch，按需要重新构造。 |
| 输入与同步 | `src/qwen3-lm.h:908–945` 上传 token、position、KV row 和 mask，执行图，并读回 32769 个相位 logits。直接分配失败可走 scheduler，见 `src/static-graph.h:24–53`。 |
| HIP graph | `ggml/src/ggml-cuda/ggml-cuda.cu` 另有 graph capture、更新与 launch。引擎 `rebuilt` 计数只反映上层 GGML 图键。 |

真实轨迹控制维持同一请求、ABC、实际 Semantic prefill、KV 容量、logits 切片和框架调用。Teacher 臂以冻结 token 驱动同一循环，结束时显式回放 EOS。Natural restore 臂恢复抽样。逐 token 计时的输入包含会阻塞的图调用及 logits readback。源位置与 GGML 重建计数不足以直接测量 HIP capture、每个 kernel 或设备 idle。
