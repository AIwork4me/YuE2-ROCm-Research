# W11-05 NAR Velocity 画像

两个原始英文请求在五次新的 Native HIP 试验中均按 32 步 midpoint 运行，一个完整 chunk 各执行 64 次 Velocity Evaluation。所有音频 SHA-256 与各自冻结臂相同。本次完成的是基线复验与热点缩小，逐步状态对比及可晋级的优化收益仍待建立。

Q8_0 host-device 臂中，64 次同步计算调用累计 38.490 s。宿主构图 59.948 ms、scheduler reset 与 alloc 81.857 ms、上传和时间特征 3.811 ms、结果回传 28.626 ms。构图和分配合计低于该测量的 0.4%。源码中每次重建同拓扑，但 arena 重用地址。位置特征、mask、KV padding 分配在独立的持久 buffer，仅在 shape 改变时生成。每次上传当前状态 x_t 和 raw time 的特征，并从设备取回速度。没有发现每步重新加载持久权重的路径。单次调用的 GPU 跨 stream 空洞仍缺可信的直接归因。

| 单次串行 eager 采样 | Q8_0、1,872 帧 | BF16、1,705 帧 |
|---|---:|---:|
| NAR 主投影 route 与 Event 有效和 | MMQ, 114 组，300.28 ms | BLAS, 114 组，350.60 ms |
| Flash Attention Event 有效和 | 28 组，142.10 ms | 28 组，122.40 ms |
| 连续布局转换 Event 有效和 | 225 组，42.42 ms | 225 组，58.84 ms |

这些和仅汇总串行诊断中的有效 Event。两个精度的自然 token 数与 prefix 不同，不能由此算量化加速。Q8_0 在真实 NAR 大矩阵中实际分派量化 MMQ，仍有 F32 张量与未逐项锁定的有效精度。最重的孤立组来自 GEMM 与 Attention。约 0.14 s 的构图和分配开销不足以解释 NAR 的数十秒耗时，因此当前没有将调度缓存原型提升为性能候选。尚未完成固定噪声和 KV 对照，或分离融合、Attention 和 GEMM 加速。 [逐求值时间](W11_01_NAR_VELOCITY_PROFILE.csv) · [串行 dispatch 组](W11_01_KERNEL_HOTSPOT_MATRIX.csv)
