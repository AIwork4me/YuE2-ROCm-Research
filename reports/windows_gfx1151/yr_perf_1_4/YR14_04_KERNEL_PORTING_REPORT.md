# YR14-04 作者 Kernel 迁移资格

| Kernel | Standalone | Numeric | Subgraph | Integrated | E2E Gain | Verdict |
|---|---|---|---|---|---|---|
| AMD BF16 GEMV | 历史 Windows gfx1151 AOT | 历史固定权重适配通过 | 历史 Semantic Head 变体慢 1.91× | NOT_RUN | 未识别 | 保留历史拒绝 |
| AMD Radix TopK | 本轮 WSL2 gfx1151 JIT | 保护后合成矩阵全匹配 | NOT_RUN | NOT_RUN | 未识别 | 原 wrapper 数值 FAIL，保护臂有明显耗时 |
| Fast NAR | 作者固定源码与契约 | 同码逐步对照 NOT_RUN | 同契约独立端点 NOT_RUN | NOT_RUN | 未识别 | 原样迁移受作者栈依赖阻塞 |
| Sliced/varlen Attention | 固定源码引用 | 同码逐算子 NOT_RUN | NOT_RUN | NOT_RUN | 未识别 | 待精度、layout 和掩码契约核对 |
| MIOpen VAE 配置 | 固定源码引用 | 同码逐算子 NOT_RUN | NOT_RUN | NOT_RUN | 未识别 | GGML 使用不同的转置卷积计算路径 |

当前独立 TopK 运行使用已安装的 Torch 2.12 ROCm 兼容 profile。AMD 的公开多架构 wheel 索引本轮最高观测到 Torch 2.13.0，作者锁定的 2.14.1 未列出。独立 TopK 结果不满足作者完整栈的精确复现条件。 [AMD wheel 索引](https://repo.amd.com/rocm/whl-multi-arch/torch/)
