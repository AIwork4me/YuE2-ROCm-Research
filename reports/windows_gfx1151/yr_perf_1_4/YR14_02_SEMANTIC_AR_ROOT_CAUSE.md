# YR14-02 Semantic AR 自然生成与同轨迹回放

历史 Q8 控制发现自然完整歌曲 Windows/WSL2 Semantic 分别为 49.1/26.8 秒，而合成 4500-token 回放为 65.009/73.925 秒。历史 A、B 臂为固定单 Token 和合成连续回放。本轮 C、D 使用真实 902-token 前缀、同请求、同模型和同图调用接口，C 强制回放固定 token，D 使用正常采样。两侧首次 WSL C/D 由于独立可执行目录只加载了 HIP 模块，CPU 初始化模块未出现在 discovery 路径，故保留失败并补齐冻结 CPU 与 HIP 模块可见性后复验。

初始 Native 控制 1,873 次前向均走 GGML direct，两个臂的 ABC、Semantic token 与 WAV 的 SHA-256 一致。Natural 与 Teacher 的前向累计分别为 51.577 s 与 52.963 s，采样段分别为 0.325 s 与 0.002 s。Natural 的 8 个 GGML rebuild 步合计 0.314 s，其中包括该步的全部前向。采样及上层 rebuild step 单独解释二十多秒差距的假设与本次观测不符。等待 HIP 层 capture、同步和设备实际执行数据前，不能把剩余时间归给某一 kernel。

本轮 C/D 仍处受控观察范围。Teacher 从同一请求重建 AR 前缀和 KV，然后以固定序列驱动真实图调用。它没有逐字节比较 KV、logits 或设备 Graph snapshot。日志中的 teacher EOS 来自冻结轨迹，作为回放记录使用。

Windows Graph off 反向控制前向累计 52.631 秒，恢复默认后 51.196 秒，四条 Native 控制的 ABC、Semantic token 和 WAV 哈希一致。此次单因素测试支持继续排除上层重建、采样与 Graph 开关本身作为主导单因素。

修正模块发现后，WSL2 Natural 与 Teacher 累计前向分别为 26.473 s 与 27.457 s。两平台同轨迹 Teacher 的前向仍相差约 25.506 s。原合成回放速度方向与本次实际轨迹的 teacher forcing 方向仍相反。原因范围已缩小到真实前向的设备执行与 host/driver 交互，KV 容量对照另行记录。早期 WSL 启动失败不计入可用时延。

## 单变量 KV 容量干预

在固定随机合成前缀与连续 token 中，只改变 `cfg.max_seq_len`，同一 Native 诊断二进制重新运行 1873 次。 5632 → 18944 → 5632 的累计耗时为 29.267 → 53.872 → 27.14 秒，各臂均走 direct、8 个 GGML shape misses。18944 对应实际冻结英文曲在 `pipeline_kv_capacity` 的 256 行对齐预分配。该变更在控制中将 Native 前向推进到自然/Teacher 的 51–53 秒区间。它解释了以小容量合成 Native replay 推断自然生成成本时的主要偏差。 [原始对照摘要](YR14_02_KV_CAPACITY_CONTROL.json)

固定源 `pipeline.h:817–828` 提前用语义预算与两倍声学预算中较大值预留 KV，`qwen3-lm.h:249–299` 按 `[head_dim,capacity,kv_heads,sets]` 给每层分配物理 K/V。因此 `S` 同时影响总字节、每个 head 的 stride、层与张量的地址间隔。256 行的 attention window 并未因本干预变化。后端缓存、TLB、UMA 物理放置与 kernel stride 的细分归因开放。

同一夹具在 WSL2 的 5632→18944→5632 下为 27.109→27.307→26.682 秒。两平台小容量约 27–29 秒，大容量的 Native 为 53.872 秒而 WSL2 仍约 27.3 秒。对 1873 Token 的端到端固定前向，该运行时与 KV 物理容量的交互已通过单变量干预及恢复。完整 4500-token 历史边界的其他差异和 Windows 地址 stride 机制仍开放。 [WSL2 容量控制](YR14_02_WSL_KV_CAPACITY_CONTROL.json)
