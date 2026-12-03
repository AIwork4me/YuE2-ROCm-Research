# YR14-03 Semantic AR 优化记录

AR-A0 冻结原始实现已复跑，未启用完整设备 trace。使用同请求与同 token 的 Native 自然和 Teacher 观测对采样开销做隔离，主要的高耗时仍存在于阻塞前向。AR-A1 至 AR-A5 的正式性能资格待完整因果闭环后推进。Graph off 为单因素反向诊断，不改变默认候选。
