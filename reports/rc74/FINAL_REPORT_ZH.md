# RC7.4 — 最终报告：W7900 性能、时长与因果研究 (探索性)

状态: **探索性研究成果交付；性能突破未达 1.5× 目标 (诚实负结果为主 +
两项方法论资产)；时长控制根因闭合；GEMV 因果链 4/6 边证实。**

运行时: 冻结 B3 身份 (RC806 今晚物理准入)。全部实验单变量对照 + 机器
校验门禁 + 独立审阅 (SAME_AGENT_SELF_CHECK 之外的隔离上下文复核)。

## C01/C02 — 性能基线与 AR 临界路径

| 指标 | 基线 (今晚实测) | 说明 |
|---|---|---|
| 语义 AR | 28 ms/token (81% 推理时间) | GPU 计算受限 |
| NAR | 0.6–0.75 s/ODE-step | 32 步 |
| VAE | 2.2 s | rc7 fork 快速路径 |
| 聚合 RTF (server) | **0.8525 (1.17× 实时)** | 8 组合 |
| 聚合 RTF (client E2E) | 1.0145 (0.99× 实时) | |
| B3 vs reference | 1.4–3.3× | 同请求对照 |

AR 剖析 (torch chrome trace, 846k 事件): 每步 147 次内核启动 + 一个
22ms 的 H2D 同步点 (window_penalty 的 Python list→CPU→GPU 转换) —
后者经 C04-b 证明是"同步等待"而非开销。

## C03 — KV 容量 (负结果)

Linux 路径按请求分桶容量 + 切片 SDPA: 9× 容量跨度内解码延迟影响 ≤5%
(混杂分离后), Windows 发现不迁移。按任务规则停止投入。

## C04 — AR 优化实验 (两项, 全部带机器门禁)

- **C04-a (作者 topk 内核, 负结果)**: gfx1100 上 microbench 慢 2.6×
  (0.333 vs 0.125 ms, k=50, (1,184832) fp32); 平局裁决分歧 (对抗分布
  下 topk 集合不等 — 数学上合法但改变轨迹); HIP graph 捕获失败;
  FastSampler 实际接通 (收据 sampler=fast_topk_amdgpu) 但每 token 更慢
  (29.1 vs 27.8 ms)。**作者的 gfx1151 内核收益不可迁移到 gfx1100。**
- **C04-b (GPU 常驻历史环, 方法论正资产)**: 位级恒等轨迹门禁通过
  (audio sha256 完全一致 = 1539 tokens), AR +0.2% — **H2D 移除无收益,
  证明 AR 是 GPU 计算受限**。位级恒等补丁协议可复用于任何宿主侧
  优化声明。

**AR 1.5×/2× 目标: 未达成。** 真实剩余瓶颈 = 每 token ~20ms GPU 前向
(权重流 roofline ~3.3ms/step → 6× 理论余量需要深度内核工程) 或并发
(投机解码/批处理), 不是宿主侧数据搬运。

## D01/D05 — 作者源审计与跨平台迁移

内核级 4.25× topk (gfx1151) vs E2E H800 短任务声明已解耦; 迁移矩阵:
fast_topk PORTABLE_WITH_ADAPTATION (gfx1100 上性能为负 — 实测否决);
GEMV JIT 已在 B3; MIOpen VAE 配置已在 B3。Windows 未实测 — 不宣称
Windows 获得相同收益。

## E01/E02/E04 — 时长控制 (根因闭合, 产品结论诚实)

- 精确规律: audio == semantic_tokens × 0.04 (全部 384 历史 + 26 本会话
  候选零偏差)。
- 378/384 自然 EOS; 自然下限 ~41.5s; 剂量响应 4.99 s/行 (σ=23.8s);
  风格提示无效; token 预算 = 截断 (按合同计 MISS)。
- **DURATION_CONTROL_NOT_ESTABLISHED** — 任何提示级策略命中上限
  5–14% (40s 档 4.5%)。后续方向: 计划级有界重规划 (ABC 计划→预测
  时长→小预算重试) 或模型后训练时长条件化 (本轮不修改冻结权重)。

## F01–F06 — GEMV 因果链

| 边 | 结论 | 证据 |
|---|---|---|
| 内核→数值差 | CONFIRMED | 1 bf16 ulp (3 试验, 真实 lm_head 形状) |
| 数值差→logits | CONFIRMED | 单次应用无离散翻转 (margin 73×) |
| logits→采样 | PARTIAL | 单次无翻转; 复合翻转发生 (轨迹分叉) — 精确步未定位 |
| 采样→token 轨迹 | CONFIRMED | 1033 vs 1539 tokens |
| 轨迹→音频 | CONFIRMED | 不同时长 + sha256 |
| 音频→ASR/PER | NOT_ESTABLISHED | 双音频封存待后续交叉评测 |

机制分类: 合法浮点误差 + 混沌采样放大 (非内核 bug、非 topk 契约违规、
非 RNG 顺序变化)。G30 未整体闭合 (反向干预与精确首翻转步为后续工作)。

## G02 — 实时资格 (统一公式)

| 挑战 | 结果 |
|---|---|
| Bronze (RTF ≤1.0) | **达成 (server: 0.8525)** |
| Silver (≤0.667) | 未达成 |
| Gold (≤0.5) | 未达成 |
| 作者 40s≤80s | 本会话 B3 40s 歌曲: en_short 41.9s 音频 / 54.3s 客户端 E2E — 单样本达成 (非 exact reproduction, 未取作者原始请求 → 标注 equivalent-target) |
| 作者 180s≤78s | 未达成 (155s 音频需 134.7s server) |

## G03 — 五指标质量试点 (Level 1, 进行中)

冻结 WSB 协议下 4 prompts × 2 候选 = 8 新鲜 B3 候选生成中; 官方 PER
评测排队 (Level 0 内核正确性 + 固定轨迹重放已由 F02/C04b 完成)。

## 独立审阅

隔离上下文审阅复核了 5 组声明 (R1 CI 修复、R2 准入收据、R3 统计、
R4 因果链、R5 时长规律) — 全部 CONFIRMED; 三处偏差 (E02 计数 24→26、
内核脚本未钉住版本、两处源码级检查按设计) 已当场修正。
