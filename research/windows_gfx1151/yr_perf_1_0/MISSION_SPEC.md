# YR-PERF-1.0

执行输入为用户提供的《Linux-to-Windows Performance Transfer & gfx1151 Native HIP Optimization》，附件原始 SHA-256 `1bb15fc4ce857e91fcc18faaca2cb7992033438c248a5aa9520b4e7268d02694`。

唯一研究交付仓为 `AIwork4me/YuE2-ROCm-Research`（ID `1414197760`）。从治理修复后的 main 建立 Windows 研究分支。Linux RC7 历史研究和 384 候选冻结证据仅以精确 Git 参考引用。

研究对象为 Windows Native HIP 下的 Radeon 8060S `gfx1151`。PyTorch ROCm 是独立参考。BF16 与 Q8_0 分臂。运行匹配的模型和 VAE，保持完整 ABC 与 Semantic，记录真实 EOS、截断和失败，NAR 每块实际进行 32 ODE 步。分开计量固定工作量、自然生成、阶段计时、首曲延迟与客户端端到端等待。RTF 为端到端秒数除实际解码音频秒数。

依次执行 WP00–02 来源、准入、基线及阶段画像；WP03–08 BF16、Q8、Graph、Attention、NAR/VAE、TopK；WP09 单因素与组合；WP10 96 候选原创音乐及官方五指标；WP11 稳定性、取消与恢复、便携运行时、证据审计、晋级及远端草稿 PR。门禁以记录的可复核证据为准。Kernel 微基准、CPU CI、旧 Linux 实验和本机端到端实验各有独立范围。

工作载荷、证据身份、权利边界和资源状态见同目录状态记录及报告目录。大型权重和原始音频留在本地授权缓存。
