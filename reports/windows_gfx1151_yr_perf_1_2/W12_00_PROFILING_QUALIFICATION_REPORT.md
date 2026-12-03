# W12-00 Windows Native HIP 计时资格

在 Radeon 8060S 上构建并执行 P0–P7。每个形状含三进程、每进程五次预热与 20 次保留样本。每次记录主流同步与全设备同步后的宿主单调时钟，并验证 4,194,304 个结果字。P5 分开记录捕获加实例化与首次执行。P6 使用预制 Graph。P7 将固定页内存回传排在 Graph 后且纳入主流完成区间。

P3 各支流独立提交。主流完成中位数约 0.10 ms，全设备完成约 0.42 ms。P4 显式 fork/join 后，两个宿主边界均约 0.24 ms。初始 P3 试验得到 −0.01947 ms Event，回读正确，保留为失败尝试。随后完整样本中 P0 两次、P4 一次 Event 为负。带宽套件另保留六个非正 Event。正式耗时使用同步宿主样本。Event 仅作为诊断。

固定 GGML 中，`ggml_backend_sched_graph_compute` 调用异步提交后遍历后端同步。HIP 后端同步当前主流，并在并发区按 fork/join Event 集合建立依赖。Graph 在主流捕获或发射。1.1 的补丁在 stream 0 上包裹执行并等待 Event。该位置不会测量全部后端调度、调用侧开销或结果回传。两套时钟的差值缺少可用于精确设备归因的记录。

P8 实际层 0 跑 40 节点、133 个有效 KV 行、256 行 padding，Q8_0 与 BF16 的固定阻塞图延迟分别为 0.423 和 1.049 ms P50。该层使用引擎的 prefill attention helper、真实权重、实际 embedding 及 Native HIP prefill 产生的 KV。P9 使用 28 层 NAR、1,872 帧、132 行 AR 前缀、32 步与 64 次实际求值。Graph 专项控制与模型自己的 capture/replay 事件计时属于不同证据范围。

WPR 确认存在 `GPU.Light.File` profile。按 `wpr -start GPU.light -filemode` 实跑返回 `0xc5585011`，诊断为无法启用系统性能分析策略。没有修改权限或系统设置。结束时 WPR 未在录制。 [Microsoft WPR 命令](https://learn.microsoft.com/en-us/windows-hardware/test/wpt/wpr-command-line-options)

| 资格 | 结果 |
|---|---|
| OPERATOR_TIMING_QUALIFIED | PARTIAL，孤立控制支持阻塞宿主边界 |
| BLOCK_WALL_TIMING_QUALIFIED | PASS，范围为本报告的固定 P8、P9 |
| MULTI_STREAM_TIMING_QUALIFIED | PARTIAL，具有可验证完成边界，Event 诊断存在失效 |
| GRAPH_REPLAY_TIMING_QUALIFIED | PARTIAL，合成 P6 可复现，模型调用未逐次核验 replay |
| DEVICE_CRITICAL_PATH_QUALIFIED | NOT_ESTABLISHED |

[原始脱敏样本](W12_00_PROFILING_CONTROL_SAMPLES.csv) · [汇总](W12_00_PROFILING_CONTROL_MATRIX.csv)
