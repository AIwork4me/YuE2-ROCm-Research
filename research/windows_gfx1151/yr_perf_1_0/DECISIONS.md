# YR-PERF-1.0 决策记录

- 使用主机实际检测到的 Ryzen AI Max+ 395；硬件名不添加 PRO 标识。Windows 安装、AMD 驱动、BIOS 和全局系统设置保持现有配置。AMD SDK 单独解包在研究工作区。
- 选中已审阅的 `yue2.cpp` Windows portability 分支和两个已有 GGML Windows 修复。BF16 与 Q8_0 共享同一基线二进制，Flash Attention 与编译时 HIP Graph 打开。仅调度证据采集使用额外日志补丁。
- 阵列由两首原创歌词、英文与中文各一首组成，精确输入哈希和种子分别冻结。360 秒作为语义预算上限。以 WAV 实际帧数计时长。原始音频、歌词、Torch 转储及未经脱敏的运行日志保留在本地。
- 等价范围为 GGML 自身 `cot=full` 实际执行 ABC 和后续 Semantic，固定 midpoint 积分；其采样器、KV、规划修补、VAE 与 Linux RC7 具有已记录差异。
- 现有码路径保留。未凭 standalone GEMV 结果变更正式 dispatch，也未启用缺乏完整质量证据的候选设置。
