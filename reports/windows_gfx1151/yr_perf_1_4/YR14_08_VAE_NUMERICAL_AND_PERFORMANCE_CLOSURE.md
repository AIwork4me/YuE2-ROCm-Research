# YR14-08 VAE 数值与边界

Windows 冻结引擎保持 48 kHz 双声道 PCM16 与完整 tiled decode。复跑的三首冷启动 WAV 均与对应 YR-PERF-1.3 Windows 记录的 SHA-256 一致。独立检查读取 WAV PCM、复算真实长度，并将帧数绑定到 latents 的 1920× 上采样和 64 帧边缘裁剪。

历史固定 525 帧比较在首个 transpose-convolution GEMM 定位到输入列数与计算精度联合变化。固定输入布局时局部 FP32 控制可消除该算子差异，整图严格 tiling 仍 FAIL。历史 4500 帧整窗的四次输出逐字节匹配，耗时 13.52–14.47 秒。180 秒级整窗成本对应历史固定 latent 夹具。自然歌曲的 tiled decode 另计。

固定 semantic→NAR、固定 latent→VAE 的跨平台配对与高精度长序列参考仍开放。低内存注入、OOM 恢复及优化臂稳定性为 NOT_RUN。

本轮使用同一冻结 4500-frame latent 与独立整窗解码器，两个进程各解码两次。四份 48 kHz 双声道 IEEE F32 WAV 均为 8,639,936 帧，文件哈希相同，解码 15.806–16.132 秒。7501 帧由既定研究上限拒绝，退出码 3，随后同一设备再次完成两个 4500 帧解码。此为受控长度拒绝及进程间恢复。 [整窗回执](YR14_08_VAE_FIXED_REPLAY.json)
