# W11-01/02/04 设备画像与 Semantic

Release Native HIP 复编译通过，COFF 设备镜像包含 gfx1151。采集了无诊断、宿主与 HIP Graph Event、逐算子串行采样三种配置。物理探针回读 32 个 GPU 运算结果。WPR GPU.Light.File 启动返回 0xc5585011，当前没有 ETW 时间线。此处的 CSV 使用图调用顺序记录 Event，并保留返回码和非正样本。

| 英文样本 | Semantic decode 图调用 | 图调用宿主机累计 | 回传调用累计 | 概率与抽样累计 | NAR Graph 调用宿主机累计 |
|---|---:|---:|---:|---:|---:|
| Q8_0 | 1,873 | 51.086 s | 0.782 s | 0.144 s | 38.490 s |
| BF16 | 1,706 | 63.879 s | 0.398 s | 0.134 s | 40.561 s |

每次 Semantic decode 回传 32,769 个 FP32 元素，共 131,076 字节，含自然结束所需 EOS 行。Q8_0 该阶段总回传 245,505,348 字节。输入准备加上传约 0.067 s，RNG 包含在 0.144 s 内并单独记录约 0.005 s。回传从已完成图的边界计起，含后端调用及同步。日志和计时修改了调度边界。Q8_0 唯一一次同构建配对为 111.639 s（诊断）与 113.297 s（关闭），WAV 与 token 摘要一致。约 −1.46% 的观察差只能说明这次配对的总时长差，真正的计时开销未建立。

完整多流或 Graph replay 期间，Event 不足以可靠划分设备与宿主耗时。Q8_0 Semantic 有 1,425/1,873 个调用的 Event 小于对应宿主阻塞调用的一半。BF16 为 1,363/1,706。对隔离 BF16 Semantic Head 的独立轻量图验证中，eager/replay 的 Event P50 为 0.672/0.684 ms，阻塞宿主 P50 为 0.761/0.776 ms，200 个样本均为正值。完整图需进一步校验时间戳、多流、捕获边界和同步，汇总 Event 与宿主时间之差未归为 idle、launch 或同步。 [Event 控制](W11_01_EVENT_CONTROL.json)

GGML 的 ABC head 从第 0 行截取 151,849 行，宽度 2,048，输出含相位内未参与候选筛选的少量间隔。Semantic head 从第 151,852 行截取 32,769 行，宽度同为 2,048。两者使用原 buffer 视图。真实 Semantic Head 样本中，Q8_0 × F32 → F32 走 MMVQ，两个 eager 样本的 Event 分别为 0.537 ms 和 0.456 ms。BF16 × F32 → F32 走 MMVF，两个为 0.806 ms 和 0.774 ms。源码确认 Q8_0 MMVQ 用 Q8_1 量化激活、FP32 块尺度和整数 SIMD dot，权重块是 32 个 int8 及一个 F16 scale。按该 head 读 71,305,344 个权重字节估计逻辑读取带宽约 133–156 GB/s。该推导限定在两次受串行诊断影响的 head 采样，DRAM 流量及整体 Semantic 带宽未建立。

每臂采了两次 Semantic eager 图，共 1,043 个 dispatch group。有融合的 group 涵盖多个 GGML 节点，可能触发多个设备 kernel。采样逐个同步，使正常重叠消失，非正 Event 对 Q8_0 和 BF16 分别保留 18 和 16 项。无法将各 group 时间简单相加并外推整曲。没有实测支持优先改写 TopK 或搬运整个词表。Q8_0 保留原 MMVQ，独立 packed 契约验证与定向访存方案仍待完成。 [算子采样与形状](W11_01_OPERATOR_SAMPLES.csv)

完整 GPU 关键路径分解仍为 PARTIAL。以上证据支持聚焦矩阵计算和 Attention，Meta 调度和回传在本次宿主测量中的量级较小。
