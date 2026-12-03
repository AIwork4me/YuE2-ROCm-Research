# YR14-01 完整管线宿主画像

未启用设备追踪的基线包含三个固定请求。在同一驱动宿主上，六条路径均写出 WAV 并退出。正式计时应标为 `process-start-to-exit-after-WAV`。目前一次每条件的取样仅供归因和诊断。

| 固定 A1-en | Windows Native | WSL2 |
|---|---:|---:|
| T-COLD | 117.189 s | 92.548 s |
| Semantic AR 含 prefill | 51.100 s | 28.700 s |
| NAR 32 步回调合计 | 42.884 s | 38.459 s |
| 实际音频 | 74.879 s | 74.879 s |

阶段加和仅使用当前互斥的宿主边界。ABC/Semantic prefill 包含在各自 AR 总时长内。NAR 步回调累计包含 solver 步内开销，实际 kernel time 与同步需要设备 trace。VAE 完整时长、两个 AR prefill 绝对值及所有冷态细项见基线分数表。模型装载、上传、CPU 前后处理、编解码和进程退出间隔的差值目前保留为剩余项。

轻量对照在 Semantic AR 循环记录阻塞图调用、采样、GGML rebuild 和 direct 路由。此处的 GGML rebuild 计数与 HIP Graph capture/replay 的物理次数分别定义。WSL 完整 `rocprofv3 --runtime-trace` 臂打开 `/dev/kfd` 失败并触发 SIGABRT，保留了原始错误。ROCDXG 的 AOT 与完整生成使用真实设备已通过，设备画像仍须用支持该环境的 tracing 链路闭环。

[宿主阶段分解图](YR14_01_BASELINE_WALL_BREAKDOWN.png) · [各曲预算](YR14_01_PERFORMANCE_BUDGET.json) · [已测阶段与未分解项](YR14_01_TOP20_BOTTLENECKS.csv)

Windows 另以 WPR GPU capture 运行固定 A1-en。进程墙钟为 169.896 秒，WAV 哈希等于未追踪基线。与该基线单次结果的差为 52.707 秒，约 45.0%。WPR 已成功保存本地 ETL，同时报告丢失 27,176,853 个事件。保留该追踪的失败边界，在设备完整时间线及启动、同步、idle 计数中标记缺测。

Native 物理回执和 WSL2 运行检查已确认任务进程退出，GPU 租约可再次获取，WPR 已停止，Native admission 探针再次验证 32 个值且回到同一 free-memory 读数。29.67 GB 的原生原始 ETL 保留在本地授权证据目录，公开分支只有摘要和哈希。 [追踪封存](YR14_01_TRACE_MANIFEST.json)
