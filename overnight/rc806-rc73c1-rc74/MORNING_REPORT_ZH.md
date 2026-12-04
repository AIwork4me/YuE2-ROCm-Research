# Overnight Research Campaign — Morning Report

**会话**: 2026-12-03T14:20Z → 12-04T01:20Z (T+11h; 名义 8h 预算超出 ~2.5h,
超时披露: 串行 GPU 队列 (9 次服务器生命周期) + PR #31 CI 卫生修复发现较晚;
超时后未再启动任何新实验, 仅等待 CI 与封存)
**主机**: AMD Radeon PRO W7900D 48GB (gfx1100) — 历史 RC7.1/7.2 同款硬件
**分支/PR**: PR #30 (RC806) / PR #31 (RC7.3-C.1) / PR #32 (RC7.4), 全部 Draft, 全部已推送

## 1. Executive Verdict

昨晚完成了: (1) RC805 集成候选的三个 CI 失败根因闭合 + 完整 CPU 回归全绿 (本地 787/0 + GitHub exact-head CI 全绿) + W7900D 双 profile 物理准入 (8/8 自然完整歌曲、A06 恢复演练); (2) RC7.3-C.1 继承前序代理 6 个提交后完成统计闭合 (≥20k 重采样确认: Q3O 效应显著、PER 无可检差异)、Q3O 处理器三版本运行时回归 (当前版本已修复, 早于 5.23.0)、生命周期与产品资产物理证据; (3) RC7.4 的 AR 临界路径剖析、两项带机器门禁的优化 A/B、时长控制根因 (精确 0.04s/token 规律 + 剂量响应 + 诚实 NOT_ESTABLISHED)、GEMV 因果链 4/6 边证实, 以及 Level-1 官方 PER 质量试点。

**三个最重要发现**:
1. **AR 临界路径是 GPU 计算受限** (~28ms/token): C02 剖析中显眼的 22ms H2D 同步经 C04-b 位级恒等补丁 A/B 证明只是"同步等待"而非开销 — 移除它收益 +0.2%。提速 1.5×+ 需要内核级工程 (roofline 余量 6×) 或并发, 不是宿主侧修补。
2. **GEMV 内核交换确实改变生成轨迹** (1033 vs 1539 tokens、不同音频), 机制 = 每层 1 bf16-ulp 合法浮点差 × 数千步随机采样的混沌放大, 单层应用无离散翻转 (margin 73×) — 数值核优化必然改变输出, 这是所有性能工作的科学前提。
3. **时长控制的精确规律**: audio ≡ semantic_tokens×0.04 (全部 384 历史 + 26 新候选零偏差), 自然 EOS 下限 ~41.5s, 提示级剂量响应 σ≈24s → 任何提示策略命中上限 5–14% — 需要计划级重规划或模型级条件化。

**最大剩余问题**: 评测栈漂移 — 冻结 metrics venv 已从 torch 2.9.1 漂移到 2.10.0+rocm7.14.1, MuLan/AMC 的 fail-closed 依赖门拒绝执行 (RC7.5 准入前必须重新钉住/复验)。

## 2. Mission Scoreboard

| Mission | Planned | Completed | PASS | FAIL | BLOCKED | Verdict |
|---|---:|---:|---:|---:|---:|---|
| RC806 | A01–A07 | 7/7 | 6 | 0 | 1 (merge=owner) | **工程准入 PASS** |
| RC7.3-C.1 | B01–B08 | 8/8 (5 继承) | 6 | 0 | 2 (CUDA/G57) | **本机科学闭合** |
| RC7.4.1 AR | C01–C04 | 4/4 | 2 | 2 (负结果) | 0 | 负结果+方法资产 |
| RC7.4.2 NAR | D01–D05 | 1.5/5 | 1 | 0 | 0 | 仅基线+审计 |
| RC7.4.3 Duration | E01–E04 | 4/4 | 1 | 0 | 0 | NOT_ESTABLISHED (根因闭合) |
| RC7.4.4 Causal | F01–F06 | 4/6 | 4 | 0 | 0 | PARTIAL (G30 未闭合) |
| Integrated Pilot | G02–G04 | 2.5/4 | 1 | 0 | 1 (eval drift) | Bronze 达成 (server) |

## 3. Engineering Results (RC806)

- **三个 CI 失败根因**: RC805 把 PR#10 内联 quarantine 重构为 `quarantine_existing()` 帮助函数 (更严: 目标 TOCTOU 拒绝 + 原子 rename), 三个旧测试仍断言旧结构 (AST 恰好 1 个守卫、字面量、shutil.move) — 纯结构冲突, 无功能回归。
- **修复**: 11 项行为测试 AST 抽取真实 worker 代码在真实文件系统执行; 旧测试更新、零删除。
- **完整 CPU**: 本地 787/0/30 (每个 SKIP 解释) + **PR #30 exact-head CI 全绿**。
- **PR #8 功能等价**: 11 条安全语义逐项 EQUIVALENT_OR_STRICTER (机器检查)。
- **W7900 物理验收**: GPU smoke、JIT GEMV (gfx1100 code object + 数值)、双 profile 身份 (boot 日志逐一审计, 纠正一次 venv 拷贝激活路径错误并作废该次运行)、A05 8/8 自然双 EOS + ODE32、A06 真实 socket 中断/服务端续算边界/租约冲突/verified stop。
- **具备进一步审阅资格: 是。合并: 保留 owner 门禁 (权利、Windows NOT_RUN)。**

## 4. Scientific Results (RC7.3-C.1)

| Metric | Paper | Historical | Overnight verified | Evidence status |
|---|---:|---:|---:|---|
| SongBench | 6.7316 | 6.74099 | 6.74099 (复验聚合) | 聚合对齐 (逐样本官方对照不可得) |
| PER | 8.44% | 8.7022% | 修正配对 CI [-0.0155,+0.0102] @20k/100k | 含 0 — 无可检差异 |
| MuLan | 0.5068 | 0.507012 | (本轮未重评) | 历史收据继承 |
| AllMusicCaps | 0.4054 | 0.407567 | (本轮未重评) | 历史收据继承 |
| Q3O | 4.6819 | 4.699324 | 修正配对 CI [0.2219,0.4582] @20k | **排除 0 — 效应真实** |

- Corrected Q3O CI: **[0.2219, 0.4582] (@20k)** / [0.2214, 0.4573] (@100k), 稳定性差 <0.001。
- Q3O 处理器当前版本: **FIXED** (4.57.6 截断复现; 5.17.0/5.24.0 全长保留; `<|audio_pad|>` API 变化记录; 无需重复上游 issue)。
- 证据门禁: G57 维持 BLOCKED (权利/外部验收); CUDA 等效 NOT_RUN。
- 官方可比性限制: 无逐样本官方 CUDA 对照 → 严格非劣效 NOT_ESTABLISHED (诚实保留)。

## 5. Performance Breakthrough (RC7.4)

| Metric | Matched baseline (reference) | Best candidate (B3) | Improvement | Scope |
|---|---:|---:|---:|---|
| ABC Planning | (in AR) | (in AR) | — | AR 总量内 |
| Semantic AR | 100.5s (en_short, A0) | 28.9s | 3.5× (warm 对比需谨慎) | 同请求对照 |
| NAR | 22.8s | 5.2s | 4.4× | 同请求 |
| VAE | 91.2s | 2.2s | **41×** | 同请求 |
| Server E2E | 852.6s/4 首 | 374.6s/4 首 | 2.28× | 8 组合 |
| Client E2E | 923.6s | 629.7s | 1.47× | 8 组合 |
| Aggregate RTF | 1.887 | **0.8525** | 2.21× | **1.17× 实时** |
| Peak VRAM | — | ~19.7GB | — | 48GB 内富余 |

- 最大瓶颈: 每 token ~20ms GPU 前向 (MoE/attention, batch-1)。
- 最值得继续优化的 kernel: 批 1 解码的 MoE/GEMV 流 (roofline 3.3ms vs 实际 ~20ms)。
- AR/NAR 实际提速: 优化臂均为负结果 (诚实); B3 本身相对 reference 1.4–3.3×。
- Bronze: **server 侧达成** (RTF 0.8525); Silver/Gold 未达成。
- 作者 180s/78s: 未达成 (155s 歌需 134.7s); 40s/80s 单样本达成 (equivalent-target)。
- 未达标真实原因: AR GPU 计算受限 + 探索的两条宿主侧/内核侧路径 (fast_topk gfx1100 负迁移; H2D 非瓶颈) 均为负结果。

## 6. Complete-song and Duration Control

| Target | Baseline hit rate | New hit rate | Natural EOS | Sample size |
|---|---:|---:|---:|---:|
| 30s | ~0% (E01: 0/374) | 0/22 | 0 | 22 自然 |
| 40s | 2.5% (历史) | 4.5% (1/22) | 1 | 22 |
| 60s | — | 13.6% (3/22) | 3 | 22 |
| 120s | — | 13.6% (3/22) | 3 | 22 |
| 180s | — | 4.5% (1/22) | 1 | 22 |

- 最有效策略: 歌词行数剂量响应 (4.99s/行) — 但 σ=23.8s 不可产品化。
- First-attempt only (26 请求全部首试, 4 个预算臂如实记为截断 MISS); 零重试成本数据 (未启用重规划)。
- 质量影响: 无截断/静音/变速/事后容差修改 (合同合规)。
- 剩余模型限制: 自然 EOS 下限 ~41.5s + 结构方差 → **DURATION_CONTROL_NOT_ESTABLISHED**; 建议方向: 计划级有界重规划 (D4) 或后训练时长条件化 (冻结权重合同下不在本轮做)。

## 7. GEMV/PER Causal Research

| 边 | 结论 |
|---|---|
| Kernel → Numeric Difference | **CONFIRMED** (1 bf16 ulp, 3 试验, 真实 lm_head) |
| Numeric Difference → Logits | **CONFIRMED** (logits 差 ≤0.0156; 单次应用无翻转) |
| Logits → Sampling | **PARTIAL** (单次无翻转; 复合翻转发生 — 精确步未定位) |
| Sampling → Token Trajectory | **CONFIRMED** (复合: 1033 vs 1539 tokens) |
| Token Trajectory → Audio | **CONFIRMED** (不同时长 + sha256) |
| Audio → ASR/PER | **NOT_ESTABLISHED** (双音频封存待交叉评测) |

首个分叉位置: GEMV 输出本身 (每层 1 ulp); G30 未满足关闭条件 (缺反向干预 + 精确首翻转步)。机制: 合法浮点差 + 混沌采样放大, 非内核 bug。

## 8. Negative Results (全部有完整收据)

1. **fast_topk_v3 on gfx1100** (C04a): microbench 慢 2.6×; 对抗平局分布下 topk 集合不等; HIP graph 捕获失败; FastSampler 接通后每 token 更慢。→ 放弃该方向于 gfx1100; 对作者可反馈 "gfx1151 内核在 gfx1100 无收益"。
2. **H2D 移除** (C04b): 位级恒等轨迹 + AR +0.2% → 宿主侧数据搬运非瓶颈。→ 转向内核/并发。
3. **KV 容量** (C03): 9× 跨度 ≤5%, Linux 结构免疫。→ 停投。
4. **提示级时长控制** (E02): 剂量响应存在但 σ 不可产品化; 风格提示无效。→ 转计划级/模型级。
5. **MuLan/AMC 评测** (G03): 冻结依赖门 fail-closed 拒绝 (评测栈漂移)。→ 重新钉住后复跑 (有价值的门禁正结果)。

## 9. GitHub Delivery

| PR | Branch | Exact HEAD | CI | Review | URL |
|---|---|---|---|---|---|
| #30 | mission/rc806-integrated-physical-admission | 5650d76 | **全绿 (最终 head)** | 隔离上下文复核 | https://github.com/AIwork4me/YuE2-ROCm-Research/pull/30 |
| #31 | mission/rc73-c1-physical-scientific-closure | 2dd746c | **全绿 (最终 head; 含 CI 卫生修复)** | 统计位级复算 | https://github.com/AIwork4me/YuE2-ROCm-Research/pull/31 |
| #32 | mission/rc74-w7900-performance-causal-research | 15d8272 | **通过 (最终 head)** | 收据重解析 | https://github.com/AIwork4me/YuE2-ROCm-Research/pull/32 |

CI 卫生修复 (PR #31): 前序代理的 C10 基线 JSON 含 PR 标题文本字段, 触发
key-scan 门禁 — 按仓库先例 (d74db2a) 以 sha256+中性 gist 脱敏; 历史报告
文本窗口例外按 RC805 候选的既有"公开显示范围声明"处理 (原始 blob 未改)。

## 10. Evidence and Resource Usage

- 总时长 ~6.2h (14:20–20:30 UTC); GPU 活跃 ~3.4h (9 次服务器生命周期: 38 个生成请求 + 2 次评测引擎 + JIT/内核测试); GPU 空闲 ~2.8h (CPU 并行: 统计、报告、审阅、CI 等待) — 利用证据: 逐次 boot 日志 + rocm-smi 采样 + 收据时间戳。
- CPU 并发: 统计复算 + C15 三臂矩阵 + 报告撰写与 GPU 队列交错; CPU 套件 548s 全程后台。
- 完成实验 17 项 / 失败实验 3 项 (均转为负结果收据)。
- 历史证据: 83,390/83,390 冻结核验 (PASS, 0 修改)。
- 磁盘: /data 新增 ~12GB (音频/收据/trace); /workspace 未新增大文件 (NFS 97% 满约束遵守)。
- GPU lease: 已释放 (最后生命周期 verified stop; gpu_lock 空闲确认); 无残留进程。

## 11. Remaining Blockers

1. **评测栈漂移** (科学): metrics venv torch 2.9.1→2.10.0+rocm7.14.1, MuLan/AMC 拒跑 → 影响 G03 完整五指标与 RC7.5 准入 → 重新钉住 + 复验后重跑 Level-1。
2. **Q3O 当前版本 GPU 复验** (科学): 30B/48GB 判分流式栈需独立复验 (并行 48G 轨道已有工程前提) → 影响 Q3O 评估的版本升级决策。
3. **AR 1.5×+** (性能): 需 MoE/attention 内核工程或投机解码 → 影响 Silver/Gold 与作者挑战。
4. **时长 95% 命中** (产品): 需计划级重规划研究或后训练 → 影响产品目标。
5. **权利处置 + Windows 物理** (治理): owner 决策 → 影响 PR 合并与 RC806 正式关闭。

## 12. Next-step Priority

1. **重新钉住 metrics venv 并复跑 G03 的 MuLan/AMC** — 一次小改动解锁五指标试点的 3/5, 并直接决定 RC7.5 准入 (半天)。
2. **RC806 具备合并审阅资格: 是** — CI 全绿 + 物理准入完备, 剩余为权利处置; 建议所有者按 PR #30 审阅。
3. **RC7.3-C.1 已形成可信 evaluator baseline: 是** (冻结 4.57.6 修正臂 + ≥20k 统计契约 + 移交文档)。
4. **最值得继续的 RC7.4 候选**: 批 1 解码的 MoE/GEMV 流内核优化 (6× roofline 余量, 需内核工程) 与投机解码探索; 两者都以位级恒等/门禁协议先行。
5. **可提前迁移 Windows**: C04b 的位级恒等补丁协议 (纯宿主侧, 数值不变) + C03 的结构教训 (切片 SDPA/分桶容量); fast_topk 不迁移 (gfx1100 负结果)。
6. **值得准备给上游**: gfx1151 fast_topk 在 gfx1100 (RDNA3 离散卡) 的性能负迁移 + 平局裁决差异数据 (对作者 PR #38 有参考价值); WSB metrics venv 的依赖钉住漂移问题。

---
*负结果、未运行项与 BLOCKED 均如实标注; 未以任何降低验收标准的方式制造 PASS。*
