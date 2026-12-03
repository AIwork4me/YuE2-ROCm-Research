# YR14-13 独立证据验核

`audit_song.py` 与生成执行程序分离。从原始日志恢复两个 EOS 与 token 计数、Semantic 流长度、已接受的 velocity 数、32 步顺序与回调耗时，从 WAV 解码验证 48 kHz 双声道 PCM16、样本长度和文件哈希，重算 RTF。WAV 帧数绑定冻结引擎的 1920× 上采样与 64 帧裁剪。排除短于 NAR/VAE 或整个 pipeline 自报时间的总耗时。基线 roster 的身份固定为两平台和三请求，导出保留失败、未启动和未完成状态。原始请求、输出 WAV 和完整日志在私有证据目录。

验核以原始 runner、引擎日志及其文件归档为证据输入。单表审计无法证明伪造的拓扑事件、跨文件协调篡改、重复使用逐位相同的 WAV 或完整官方质量。当前不可从日志中的 ROCm0 module load 推断每一算子的 device placement。独立代码审阅发现了设备匹配过宽、stage timing 和 receipt 可互相矛盾等问题，本次已加入回归。研究接受仍为 INDEPENDENT_ACCEPTANCE_PENDING。

本地完整裸 `pytest -q` 收集在既有测试中受阻。`tests/test_first_audio.py` 使用了未导入的 `os`，`tests/test_verify_wsb_artifacts.py` 依赖此 checkout 未包含的冻结 evaluator `artifact_storage`。YR-PERF 专项选择仍可执行，GitHub Windows 与 Ubuntu 分别执行对应 CI。
