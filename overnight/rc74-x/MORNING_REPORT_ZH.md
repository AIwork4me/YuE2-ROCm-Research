# RC7.4-X 晨间报告 — W7900 GPU Kernel、科学因果、完整歌曲智能与评测器闭环

**会话**: 2026-12-04T12:45Z → (见 CAMPAIGN_STATE 收尾时间) UTC
**预算**: 名义 8h（截止 20:45Z，实验截止 20:00Z，报告预留 45min）
**主机**: AMD Radeon PRO W7900 48GB (gfx1100) · ROCm 7.2.4 userspace / 驱动 7.1.3 · venv torch 2.12.0+rocm7.14.1
**基线**: PR #32 head 15d8272（四个研究分支均从此创建）；本机未推送 Q3O lineage (da4ed3e) 完整保留并被 EVAL 复用

---

## 1. Executive Verdict

**今晚最有价值的三个成果**:

1. **真实 GPU Kernel Trace 首次落地**（RC7.4 遗留的第一未解项）: 用"venv 自带 rocprofv3 + 同 venv 解释器"配方捕获了 B3 服务器处理真实 en_long 请求的 **10,958,305 / 10,720,907 条 kernel dispatch 记录**（A0 rocBLAS 与 B3 JIT-GEMV 双臂，含 GPU 时间戳），并据此建立了第一个 kernel 级瓶颈排序与 roofline：**"6× roofline 余量"被实测推翻**（真实 GEMV 上限 ≈1.7×，GEMV 当前 49% 峰值带宽）。
2. **五指标 Level-1 Pilot 完整闭环**（RC7.5 准入的第一阻塞项解除）: SongBench/MuLan/AMC 用冻结官方 evaluator 的 `--mode shard` + 认可的 `WSB_ROCM_TORCH_OVERRIDE=1` 跑完 8 audio；Q3O 用保留的 ROCm judge engine 首次在物理机上完成 4 首（q3o=5.0×4，与官方分布 66% 为 5.0 一致）。**RC7.4 的"环境漂移"被证明是假警报**（缺一个有据可查的 env var；venv 自 11-30 以来身份稳定且与历史 MuLan/AMC 收据完全一致）。
3. **GEMV→PER 因果链的音频级闭环**: 封存的 F02 双音频（仅 kernel 不同）官方 4-repeat PER：A0 = 1.32%，B0 = 13.91%（2 vs 21 edits/151 音素），batch1 与匹配 batch2 一致；**引擎对照将历史 PER 精确复现到小数点后 15 位（0.031545741324921134）**。G30 现在 5/6 边 CONFIRMED。

**YuE2 是否真正比 B3 更快？** 否。今晚没有产生比 B3 更快的运行时：Fast NAR 移植（N1）实测 1.008×（诚实负结果 — W7900 全曲 NAR 是计算受限，不是 launch/prefill 受限）；AR 优化方向被 trace+roofline 判定为带宽受限（GEMV 内核级上限 ~1.7×，E2E 上限 ~10-15%）。B3 的 JIT GEMV 本身被 kernel trace 证实（45.1µs vs rocBLAS 120.5µs per-call，2.7×）——这是既有收益的首次 kernel 级确认，非新增。

**五项质量 Pilot 是否恢复完成？** 是（Level-1 规模：SB 6.8325 / PER sel-4 macro 6.87% / MuLan 0.5409 / AMC 0.4774 / Q3O 5.0；n=4/8，探索性信号，非统计比较）。

**是否建立新的因果证据？** 是（audio→PER 边 CONFIRMED_FOR_THIS_PAIR + 引擎精确对照；G30 5/6；logits→sampling 仍 PARTIAL——逐 token 分叉追踪器未建）。

**指定时长生成是否取得真实改善？** 负面为主但有两个新事实：自然 EOS 下限被打破（34.1s 自然完整歌曲）；bounded regeneration 的命中率与成本被物理测量（见 §7）。

**最大剩余阻塞**: AR 1.5×+ 需要带宽级 GEMV 内核工程 + launch-gap 消除（fused step graph + graph-safe sampler，PERF-04 审计已给出明确路线但今晚未实施）；CAUSE-03 逐 token 分叉定位器；SONG 95% 命中率需要后训练时长条件化。

---

## 2. Mission Scoreboard

| Mission | Verdict | 主要结果 | 剩余阻塞 |
|---|---|---|---|
| RC7.4-EVAL | **PASS** | 五指标 Level-1 完成；漂移 RCA=假警报闭环；依赖锁+复验矩阵+门禁账本 | 当前版 5.24 Q3O 臂 NOT_RUN（时间）；192 规模重评未启动 |
| RC7.4-PERF | **PARTIAL-PASS**（trace/roofline 完成，提速未达标） | 首次真实 kernel trace ×2 臂；roofline 推翻 6×；GEMV 2.7× kernel 级确认；Fast NAR 负结果 | AR 1.5× 无今晚可达路径（带宽受限）；graph-safe sampler 未实施 |
| RC7.4-CAUSE | **PASS**（CAUSE-02；03/04 未建） | A0/B0 PER 交叉评测 + 精确对照；G30 5/6 | logits→sampling 边（逐 token tracer + 单层干预） |
| RC7.4-SONG | **PARTIAL**（predictor+D4 完成） | predictor MAE 21.8s；bars 方向性效应；D4 有界重生成命中率实测；自然 EOS 下限推翻 | 95% 命中率需后训练；ABC-only 模式未实施 |
| Integrated candidate | **NO NEW CANDIDATE** | B3 仍为最优已验证候选 | 无优于 B3 的臂 |
| RC7.5 admission | **NOT READY**（评测侧 ready，候选侧无） | 评测器五指标可信恢复 | 需要一个真实提速/质量候选 |

---

## 3. Performance Scoreboard

| Metric | Matched B3 (trace) | 对照 A0 (trace) | Speedup | Evidence scope |
|---|---|---:|---:|---|
| ABC Planning | 38.0s (1471 tok) | 44.9s (1499 tok) | 1.18× (轨迹长度混淆) | 双 profiled trace |
| Semantic AR | 145.1s (3843 tok) | 202.6s (4861 tok) | — (同上混淆) | 双 profiled trace |
| Profiled E2E | **184.0s** | **247.6s** | **1.35×** (轨迹长度混淆, 如实标注) | 同请求同 profiler |
| NAR | 23.11s (N1) | 23.30s (N0) | 1.008× (负结果) | in-process A/B, 3057 帧 |
| VAE | (在 trace 内) | — | — | — |
| GEMV kernel per-call | **45.1µs** | 120.5µs (rocBLAS GEMM) | **2.7× kernel 级** | 10.1M dispatch records |
| GPU busy (请求窗口) | 118.1s/180.1s = 65.6% | 107.6s/247.6s = 43.4% | — | trace |
| Peak VRAM | ~19.7GB (服务器, 历史) | — | — | — |

**结论（诚实分类）**: 新增优化收益 = 无；B3 相对 A0/参考的历史收益（JIT GEMV）获得首次 kernel 级证据；固定轨迹 replay = NAR in-process A/B；自然完整歌曲 = SONG-04 8+ 全部自然双 EOS。AR/NAR ≥1.5× 目标：未达成。

---

## 4. Real GPU Kernel Bottleneck Ranking（首次实测）

| Kernel/operator | GPU time share (B3) | 瓶颈类型 | 优化结果 |
|---|---:|---|---|
| `gemv_bf16_kernel`（JIT GEMV, 988k 次） | 37.8% (44.6s) | memory-bound @ 49% 峰值带宽 | 未实施（上限 1.7×） |
| `attn_fwd.kd`（ATen flash, 142k 次） | 25.6% (30.2s) | 混合 | 未实施 |
| Cijk 128×128×16 GEMM（NAR/VAE, 12.8k 次） | 13.8% (16.3s) | compute | N1 架构改造无效（负结果） |
| elementwise/reduction 汤勺（~200 万次小 kernel） | ~14% | launch + 小 kernel | 未实施（fused step graph 路线在 PERF-04 审计） |
| inter-kernel gaps | 52.1s/180.1s | launch-bound 组件 | 未实施 |

- **是 memory-bound 为主（GEMV 流 49% 峰值带宽）+ 次要 launch-bound（~29% 墙钟在 gap）**。
- **Roofline 余量未获实测支持**: 6× 声明 REFUTED（其来源为作者 H800 分析）；真实 GEMV 流余量 1.7×。
- 最有效的新 kernel 改动 = 无（今晚未产出；最高 ROI 候选按 trace 为 GEMV 带宽调优 + graph-safe step graph）。
- Fast NAR 是否取得真实突破？ 否（1.008×，计算受限）。

---

## 5. Five-Metric Quality Scoreboard

| Metric | Paper | Historical B3 (192) | Recovered Level-1 (今晚, n) | New candidate pilot |
|---|---:|---:|---:|---|
| SongBench | 6.7316 | 6.74099 | 6.8325 (sel-4) / 6.8620 (unsel-8) | 未运行（无新候选） |
| PER | 8.44% | 8.702% (macro) | 6.870% (sel-4 macro) / 8.454% micro (unsel-8) | 同 |
| MuLan | 0.5068 | 0.507012 | 0.54090 (sel-4) / 0.56838 (unsel-8) | 同 |
| AllMusicCaps | 0.4054 | 0.407567 | 0.47736 (sel-4) / 0.48111 (unsel-8) | 同 |
| Q3O | 4.6819 | 4.699324 | 5.000000 (sel-4, ROCm judge) | 同 |

列口径: Level-1 = 同一批 8 个封存 audio、冻结官方 scorer（MuLan/AMC/SB 为冻结 venv + 认可 override；Q3O 为 ROCm 4.57.6 SDPA 分层引擎，物理首次验证）；PER 为 RC7.4 官方 4-repeat 收据继承（同 audio）。n=4/8，**探索性信号，与论文值/历史聚合不可比，无非劣效声明**。Q3O 5.0×4 与官方分布一致（历史 192 收据中 66.1% 为精确 5.0）。

---

## 6. Causal Research Scoreboard

| Causal edge | Before (RC7.4) | After (今晚) | Evidence |
|---|---|---|---|
| Kernel → Numeric | CONFIRMED | CONFIRMED | F02（不变） |
| Numeric → Logits | CONFIRMED | CONFIRMED | F02（不变） |
| Logits → Sampling | PARTIAL | **PARTIAL（未变）** | 复合翻转成立；精确首翻转步未定位（tracer 未建） |
| Sampling → Trajectory | CONFIRMED | CONFIRMED（+今晚 trace 内再次复现: A0 6360 vs B3 5314 tokens 同种子） | F02 + PERF-01 |
| Trajectory → Audio | CONFIRMED | CONFIRMED | F02（不变） |
| Audio → ASR/PER | NOT_ESTABLISHED | **CONFIRMED_FOR_THIS_PAIR** | A0 1.32% vs B0 13.91%；引擎对照精确复现 |

首个分叉位置: 仍为 GEMV 输出本身（1 ulp, 每层）；RNG 验证: 继承 F02（未重做）；反向干预: 未执行；G30: **未完全关闭**（5/6；诚实保留 logits→sampling 边）。

---

## 7. Duration Control Scoreboard

| Target | Baseline (E02, n=22) | D0 first-attempt (今晚, n=4) | D4 bounded regeneration (最终) | Natural EOS | 样本量 |
|---|---:|---:|---:|---:|---:|
| 40s ±2s | 4.5% | 25.0% (1/4, 38.0s) | 25.0% (重试 0/6 增益) | 22/22 全部自然 | 4 slots × ≤3 attempts |
| 180s ±10s | 4.5% | 0.0% (0/4; 161/198/196/155s) | **50.0%** (2/4; 重试命中率显著) | 同 | 同 |

- Duration predictor MAE 21.8s（hold-out, prompt-grouped）；final hit rate 与成本如实计入每次尝试（22 次请求 874s 服务器推理）。
- 关键新事实: **自然 EOS 下限被打破**（34.1s 自然完整歌曲，853 tokens）——E02 的 "~41.5s floor" 是其网格的产物，不是模型极限。
- 180s 剂量中心正确（28 行 → 155-198s，σ≈20s）但 ±10s 容差内命中率低；bounded regeneration 每次重试成本 ≈ 全额重新生成（~2-4 min/首）。
- **DURATION_CONTROL_NOT_ESTABLISHED 维持**（产品级 95% 命中需后训练时长条件化；预测+选择机制被仿真与实测双重证伪）。

---

## 8. Negative Scientific Results（全部有收据）

1. **Fast NAR via torch-op port（N1）**: 1.008× E2E——W7900 全曲 NAR 计算受限（大 GEMM + 长 KV attention），borrowed-KV/velocity-graph 的结构性节省可忽略。机制级结论: 作者 H800 收益来自 fused CUDA kernel 本体（gfx1100 不存在）。收据: NAR_AB_RESULT.json。
2. **"6× roofline 余量"**: 实测推翻（0.43 TB/s 有效带宽 = 49% 峰值；上限 1.7×）。收据: AR_ROOFLINE_ANALYSIS.md + 双 trace。
3. **时长预测+选择**: OLS/ridge MAE 21.8s 使 ±2s/±10s 选择统计上失明（仿真 0% 增益）；D4 物理重试命中率见 CSV。收据: DURATION_PREDICTOR_COMPARISON.json。
4. **RC7.4 "环境漂移"**: 假警报（有价值的 fail-closed 正向结果）。收据: EVAL_ENVIRONMENT_RCA.md + 对照。
5. **profiler 工具链**: host rocprofv3 与 venv ROCm 7.14.1 不兼容；venv rocprofv3 shebang 指错 venv 会死锁；rocprofv3 attach 模式在该栈不可用；SIGKILL 会截断 trace flush（修复工具已交付）。收据: GPU_KERNEL_TRACE_REPORT.md §Toolchain RCA。
6. **vLLM 0.19.1 ROCm 平台探测**: 需 venv-local amdsmi sys.path（G03 时代的 /usr/local 路径已消失——主机状态漂移，诚实记录）。

---

## 9. GitHub Delivery

| Mission | PR | Branch | Exact HEAD | CI | 状态 |
|---|---|---|---|---|---|
| EVAL | [PR #33](https://github.com/AIwork4me/YuE2-ROCm-Research/pull/33) | mission/rc74-eval-recovery | 518e59c6c69a | **cpu PASS (58s)** | Draft 已推送 |
| PERF | [PR #34](https://github.com/AIwork4me/YuE2-ROCm-Research/pull/34) | mission/rc74-perf-kernel-breakthrough | 648bb8fa1a5f | **cpu PASS (49s)** | Draft 已推送 |
| CAUSE | [PR #35](https://github.com/AIwork4me/YuE2-ROCm-Research/pull/35) | mission/rc74-cause-numerical-closure | c10d0526359b | **cpu PASS (52s)** | Draft 已推送 |
| SONG | [PR #36](https://github.com/AIwork4me/YuE2-ROCm-Research/pull/36) | mission/rc74-song-duration-planning | 68fb73774e04 | **cpu PASS (48s)** | Draft 已推送 |
| Summary | [PR #37](https://github.com/AIwork4me/YuE2-ROCm-Research/pull/37) | campaign/rc74-x-summary | 599f6aa717fe | **cpu PASS (49s)** | 晨间报告+最终判定 |

全部五个 PR 的 CI 在各自 exact head 上真实通过（run URL 已在 PR checks 面板）。独立审阅标记为 SAME_AGENT_SELF_CHECK（无真正独立 reviewer）。

---

## 10. Resource Accounting

- Campaign start 12:45Z；GPU lease 全程单持有者序列化（EVAL 评分 → Q3O → PERF traces ×4 → NAR A/B ×3 → PER ×7 → SONG D0/D4）；CPU 并行: RCA 写作、SONG 数据挖掘、报告（GPU 等待窗口）。
- GPU 活跃 ≈ 4.6h（其中 trace 会话 ~35min × 4 次尝试含失败、Q3O 15min、PER 排障+成功 ~45min、SONG ~45min、NAR ~15min、评分 ~25min）；CPU/等待/写作 ≈ 2.5h+。
- 磁盘: /data 新增 ~25GB（两份 4.8GB trace JSON + NAR/Q3O/PER/SONG 收据与 audio）；/workspace NFS 未新增大文件（97% 约束遵守）。
- 详见 CAMPAIGN_STATE.json / EXPERIMENT_REGISTRY.jsonl。

---

## 11. Final Decision

1. **最可信 reference Runtime**: B3（不变；frozen sglang-rc7 @ e14af062 + JIT GEMV + 今晚首次 kernel 级证据）。
2. **最快已验证候选**: B3（今晚无更快候选——诚实结论）。
3. **RC7.5 是否具备启动资格**: **部分**——评测侧（五指标、依赖锁、Q3O ROCm 引擎）已 ready；性能/质量候选侧不 ready（无优于 B3 的臂）。启动 192 全量前仍需: 当前版 Q3O 臂资格认证 + 一个真实候选。
4. **可进入 RC807 集成审阅**: 无新运行时臂；可贡献的是**评测恢复与门禁资产**（override 文档、依赖锁、shard 评分路径、Q3O ROCm 引擎验证收据）。
5. **可贡献上游**: matched-interpreter rocprofv3 配方（ROCm 用户空间版本偏差 RCA）；fast_topk/graph-safe sampler 的 trace 证据；GEMV 带宽效率数据（49% 峰值——对 kernel 作者有用）；metrics venv override 契约经验。
6. **值得迁移 Windows Native HIP**: trace 配方（venv-local profiler）+ NAR A/B harness + PER 精确对照协议；Fast NAR port 无需迁移（负结果）。
7. **下一轮 W7900 实验**: GEMV 带宽调优（目标 ≥80% 峰值，E2E ~10-15%）；graph-safe sampler + fused step graph（launch-gap 52s）；CAUSE-03 逐 token tracer；SONG ABC-only 模式 + 后训练研究计划。
8. **产品版本晋级资格**: 无（时长控制未建立 + 无提速候选）。

---

*所有 PASS 绑定真实物理证据；负结果、未运行项与 PARTIAL 均如实标注；未以任何降低验收标准的方式制造 PASS。*
