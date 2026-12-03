# YR14-02 Semantic AR 自然生成与同轨迹回放

历史 Q8 控制发现自然完整歌曲 Windows/WSL2 Semantic 分别为 49.1/26.8 秒，而合成 4500-token 回放为 65.009/73.925 秒。历史 A、B 臂为固定单 Token 和合成连续回放。本轮 C、D 使用真实 902-token 前缀、同请求、同模型和同图调用接口，C 强制回放固定 token，D 使用正常采样。两侧首次 WSL C/D 由于独立可执行目录只加载了 HIP 模块，CPU 初始化模块未出现在 discovery 路径，故保留失败并补齐冻结 CPU 与 HIP 模块可见性后复验。

初始 Native 控制 1,873 次前向均走 GGML direct，两个臂的 ABC、Semantic token 与 WAV 的 SHA-256 一致。Natural 与 Teacher 的前向累计分别为 51.577 s 与 52.963 s，采样段分别为 0.325 s 与 0.002 s。Natural 的 8 个 GGML rebuild 步合计 0.314 s，其中包括该步的全部前向。采样及上层 rebuild step 单独解释二十多秒差距的假设与本次观测不符。等待 HIP 层 capture、同步和设备实际执行数据前，不能把剩余时间归给某一 kernel。

本轮 C/D 仍处受控观察范围。Teacher 从同一请求重建 AR 前缀和 KV，然后以固定序列驱动真实图调用。它没有逐字节比较 KV、logits 或设备 Graph snapshot。日志中的 teacher EOS 来自冻结轨迹，作为回放记录使用。
