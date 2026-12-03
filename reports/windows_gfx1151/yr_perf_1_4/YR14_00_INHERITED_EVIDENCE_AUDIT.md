# YR14-00 历史证据审计

研究基线为 GitHub main `667f40725d2692a4c52e9dafaa43aade65e7d475`。GitHub 元数据确认 #25 合并至该提交，分支头为 `0e36ead2c78eef44a0b9867336e3a55991747603`。#28 仍为开放草稿，HEAD 为 `18f4f8e12976f9d08b94cc0907256a5eac4cfadc`。

| 材料 | 类别 | 审计判断 |
|---|---|---|
| YR-PERF-1.0 报告、Windows 指南与门禁 | HISTORICAL_OBSERVATION | 自然中英文歌曲、AOT BF16 GEMV、测得的分块误差属于历史实机记录。耗时与参考对象依各臂的计时边界。 |
| YR-PERF-1.1 报告、Windows 指南与门禁 | HISTORICAL_OBSERVATION | Semantic Q8.0 1873 次图调用约 51.086 s，概率与采样约 0.144 s。作者 BF16 Semantic Head 适配慢约 1.91 倍。两个结果限制了从单算子推算歌曲收益的范围。 |
| YR-PERF-1.2 报告、环境锁与门禁 | HISTORICAL_OBSERVATION | Q8 单列 QKV 与 NAR K/V 布局融合逐位通过，性能门槛未通过。4 GiB 同步读 117.18 GB/s、双侧拷贝 139.06 GB/s 属指定测试。 |
| YR-PERF-1.3 中文报告、双平台复现指南、环境锁与门禁 | HISTORICAL_OBSERVATION | Windows 和 WSL2 的历史实机路径可作为复跑入口。历史 SDK、实际运行时及 GPU 准入需逐臂刷新。 |
| Complete Stage Scoreboard 与 Complete Song Receipts | HISTORICAL_OBSERVATION | Q8 英文配对的实际音频长度 74.879 s，ABC/Semantic 为 768/1872。历史 WSL2 失败保留。中文 166.639 s 合乎 180 秒档长度范围，英文 222.959 s 超出范围。 |
| Generation Contract Mapping 与 Author Alignment | SOURCE_VERIFIED | 预检公开 PR HEAD 与历史固定引用。作者公开 PR 记载约 40 秒场景。作者 180 秒/78 秒的原始绑定证据欠缺。 |
| TopK Microbenchmark 与 TopK Wrapper Control | HISTORICAL_OBSERVATION | 4.25× 报告来自 F32、B=1、L=65536、k=512。真实 k=30/100 的 wrapper 升到 512。跨度过大时出现 overlap=1/k，缩放恢复排名，需通过固定源码和物理控制进一步验核。 |
| Fixed AR Context Matrix 与 Continuous AR Replay | HISTORICAL_OBSERVATION | 4500-token 固定回放 Windows 65.009 s / WSL2 73.925 s，配对自然生成 Semantic 49.1 s / 26.8 s。两者是各自的测量边界与轨迹。 |
| 256-token bucket、真实 prefix、KV、capture、wrapper | HYPOTHESIS | 固定回放两环境各观察 19 次形状变化，现有证据不足以归因自然生成方向反转。 |
| Fixed NAR Control | HISTORICAL_OBSERVATION | T_lat=1872、prefix=132、32 步/64 次 Velocity，p50 524.360 ms。长曲 132.474/214.045 s 属不同自然工作量。 |
| VAE Control | HISTORICAL_OBSERVATION | 4500 帧整窗重复约 13.52–14.47 s。严格分块历史 FAIL。第一个 GEMM 的 shape 与计算类型已做干预，剩余整图残差开放。 |
| RC805 集成与权利处置 | BLOCKED | #28 的独立验核和权利处置尚待关闭。已读固定 HEAD 的 RC805 报告。集成 CPU CI、实机 profile、功能验收和权利处置均有开放项。 |
| 历史 Mutation Test | HISTORICAL_OBSERVATION | 1.2 报告 12 项有效变异，1.3 报告合同 7 项与 AOT 4 项。完整的 YR14 变异协议待跑。 |
| 作者同机 SGLang 和 78 秒 | NOT_REPRODUCED | 历史 Torch 2.14.1 wheel 缺失。PR #5 和 #53742 当前 HEAD 为历史 `3ec259fc297582d343d5791060aa64b9441e6c51`，PR #38 为 `f475f82c27c120d11f1f58e0123a5bce030246e7`。 |
| 本地旧 origin/main | SUPERSEDED | 从 `4276f5c3743458add99cfe6f35f6298899ecdbb5` 快进至已验证的远端 main。 |

历史数据范围见相邻 YR-PERF-1.0 至 1.3 报告目录与各自 Qualification Gate Ledger。

本轮在租约内分别执行 Windows HIP 和 WSL2 的物理探针。每侧验证 32 个读回值，Windows 识别 gfx1151 Wave32，WSL2 的 gfx1151 由设备枚举和指定代码对象共同确认。对应标记为 PHYSICALLY_VERIFIED。六条原始冷态复跑均输出完整 WAV，并进入本目录的基线分数表。

RC805 报告所列旧 #25 CPU CI、RC7/RC7.3 分数与权利审计继续作为历史证据使用。 [RC805 固定报告](https://github.com/AIwork4me/YuE2-ROCm-Research/blob/18f4f8e12976f9d08b94cc0907256a5eac4cfadc/docs/RC805_INTEGRATION.md)

精确的宿主和固件枚举记录保存在私有环境锁。物理 HIP 可用地址空间分别约为 83.95 GB（Windows）和 110.51 GB（WSL2）。固件 UMA 预留、功率、温度和频率遥测尚未取得统一动载证据。
