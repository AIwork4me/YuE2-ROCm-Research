# W11-00 历史 Windows 性能核查

**判决** HISTORICAL_COMPARABILITY_NOT_ESTABLISHED。上游引擎 PR 将 30 秒 / 13.0 秒和 60 秒 / 23.9 秒归属于独立显卡 RX 7900 XTX（gfx1100）及引擎 df4b193。前者是五次提交到结果的中位数，后者是一次冷态提交到结果。直接复算分别为 2.31× 和 2.51×。同一报告另把固定 ABC 的 30 秒 / 11.1 秒列为一项不同任务。约 3× 的 60 秒中文单曲成绩尚缺同口径回执。 [引擎 PR #1](https://github.com/timoncool/yue2.cpp/pull/1) · [Studio PR #242](https://github.com/timoncool/YuE2-Studio/pull/242) · [引擎复查评论](https://github.com/timoncool/yue2.cpp/pull/1#issuecomment-6888313789)

本地对比 df4b193755d4dc5648807763dfc6e27b56458ab1 和 81f3200e8b138b9a20077422d40bcfaaf204b353，src、yue-server.cpp、yue-synth.cpp 和 GGML gitlink 的 Git 差异为空。两者的 GGML gitlink 都是 f3fbd7a8c89157ff376d44638f60c4bef792d0a2。Studio 记录的 Windows 构建固定到 39927eae。这些证据降低了该两次引擎提交之间存在源码计算回归的可能性。gfx1100 与 gfx1151 的硬件、设备代码、DLL、输入、时长和计时边界均需单独控制，现有证据无法定量归因芯片差距。 [Studio 架构与构建说明](https://github.com/AIwork4me/YuE2-Studio/blob/e0cac12bcbdaf6624f6e6118d2291e846a9386c4/docs/windows-native-hip-gfx1100.md)

本机用研究构建的原生解码工具解码了已有同名 MP3。C6 和 C7 分别得到 1,440,000 和 2,880,000 帧，均为 48 kHz 立体声，C6 和 C9 逐字节一致。尚缺把音频哈希绑定到所报道的计时、请求、二进制和原始阶段日志的完整链条，历史 ABC、NAR 步数和 EOS 仍待核查。 [本地音频身份摘要](W11_00_HISTORICAL_AUDIO_IDENTITIES.json)

另有 GUI 回执记录 9 首总计 419.4 秒音频用时 78.2 秒，以及后续批次 515.1 秒用时 85.8 秒。这两项使用批处理总吞吐口径。 [Studio Report 45](https://github.com/AIwork4me/YuE2-Studio/blob/e0cac12bcbdaf6624f6e6118d2291e846a9386c4/qa/hip-final-hardening/reports/45-upstream-evidence-reconciliation.md)
