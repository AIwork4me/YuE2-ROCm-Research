# MORNING_REPORT_ZH — RC7.4-PERF.2 × CAUSE.2 × RC807-R.1
## 2026-12-05 延续会话（continuation session）

---

## 首要问题逐条回答

**1. 今晚是否产生真正快于 B3 的 Runtime？**

是——按封存收据成立：B4 候选（step graph + rows=1 GEMV + 融合投影）对比真实冻结 B3：
- 语义 AR 每token：20.836 → 16.315 ms/token = **1.277×**
- 聚合 AR+NAR RTF：0.8254 → 0.6676 = **1.236×（19.1% 改善）**
- 全部 22/22 arm-request 自然双 EOS、ODE32、零截断

但必须如实披露两点：(a) Level B 数值由上一会话在完整环境测得（原始收据随 /data 一起丢失，本次会话封存了唯一幸存副本 `MATCHED_AB_SCOREBOARD.json` 并完成分解审计）；(b) 本会话在全新环境对全部可复验组件做了独立物理复验（topk 图捕获 PASS、GEMV rows=1 独立复验 1.279×、位级一致），但无法重跑完整 Runtime A/B。

**2. 最有效的新优化是什么？**

rows=1 GEMV（单 warp 单行）：单独贡献 **1.183×**，且音频与 B3 位级一致（sample-preserving）。这是收益最大、风险最低的一项。

**3. 性能收益来自哪里？**

- rows=1 GEMV 1.183×：把每 warp 的 4 行拆为 1 行，DRAM 冷读时更多 warp 并行流式读不同行，带宽利用从 ~233-400 GB/s 提升到 ~317-549 GB/s（小 N 投影最显著）；down_proj 617→1035 GB/s。独立复验聚合 6320.7→4941.1 µs/token = 1.279×，与历史收据 1.277× 几乎完全吻合。
- 融合投影 1.036×：qkv/gate-up 拼接权重走同一 GEMV 内核（逐行数学不变，位级一致）。
- step-graph 采样器 1.042×：自然路径消除 host 每token 调度（GPU-fed Level A 中该收益不显现，仅 1.019×——收益属于 host-dispatch 路径）。

**4. 数值与采样语义是否通过？**

- rows=1 GEMV + 融合投影：**位级一致**（400 步 teacher-forced max_abs_err=0.0；音频 SHA 4/4 一致；本会话独立内核级证明 10 个真实 shape 全部位级一致）。
- step-graph 采样器：**PARTIAL**——logits 亚 ULP 偏差（55.4 < 1 ULP 164.8），top-100 边界穿越会改变采样轨迹（合法随机路径偏差，非损坏；自然合同 22/22 满足）；同种子重复生成位级一致（ab_b4_r1 两次重复 4/4 一致）；**遗留**：step-graph 会话首个请求与后续同种子请求存在 RNG 分叉（9e03bf vs 8aa626），根因未闭合（详见 CANDIDATE_NUMERICAL_GATE_LEDGER.json），进入 RC7.5 前必须关闭。
- 数值门禁本身被证明有效：本会话独立复验时，ULP 门禁拒绝了一个静默数值损坏（HIP 4 参 __shfl_xor 重载错绑，返回 mask 浮点值 2^32），15 分钟内用最小复现器定位，回归测试已入库（RCA-HIP-SHFL）。

**5. 五项音乐质量是否全部完成？**

**未完成（NOT_RUN）**。冻结评测器随 /data 丢失，B4 音频从未被五项指标评测。任何质量对齐声明都不成立。

**6. 是否具备 RC7.5 准入资格？**

**否。** B4 状态 = `B4_PERFORMANCE_PASS_QUALITY_PENDING`。剩余门禁：五项 A/B pilot、exploratory quality screen、首个请求 RNG 分叉闭合、长上下文/取消/多请求稳定性浸泡、CAUSE.2 首分叉定位。恢复 /data（或重建环境）后可执行。

**7. 三项 CPU-only 工作是否全部完成？**

- R1-01 原始 Trace 复算：上一会话完成（committed 摘要：busy union 建立），**原始输出已丢失**，本次无法复算 → 摘要为证据（PASS_WITH_LIMITATIONS__SUMMARY_ONLY）。
- R1-02 全 22 次尝试审计：上一会话完成，完整数字已提交在 SONG_PROTOCOL_DEVIATION_REPORT.md（双 EOS 22/22、AR 1909.457s、NAR 387.054s、14 条收据恢复）→ 摘要为证据；原始 per-attempt 收据丢失。
- R1-03 清洁集成：worker 原子并发 **12/12 本次会话独立复跑 PASS**；资产处置矩阵 5107 行、supersession 矩阵、Q3O 多音频勘误闭合、C.1 Q3O 回放均已提交；Windows 物理验证 NOT_RUN；证据守卫本次复跑 PASS。

**8. #30–#37 哪些已经具备最终收口资格？**

按已提交的 HISTORICAL_PR_SUPERSESSION_MATRIX.csv：**#30、#31、#36 = READY_FOR_HISTORICAL_CLOSURE**（仅待所有者授权）；#32、#33、#34、#35、#37 = RETAIN_OPEN_PARTIAL（各自有具名阻塞项：受限证据本地化、F02 首分叉 tracer 未建、评测器待恢复等）。没有任何 PR 被自主关闭。

**9. 最大剩余阻塞是什么？**

**/数据卷丢失（ENV-DATA-LOSS-20261205）**：模型、SGLang runtime、冻结评测器、原始 trace、song04_ab、F02 收据全部不可用——五项质量 pilot、首分叉定位、原始 trace 复算全部被阻断。次要阻塞：本会话无 GitHub push 凭据（交付命令已备好，见 DELIVERY_INSTRUCTIONS.md）。

---

## 1. Mission Scoreboard

| Mission | Verdict | New result | Remaining blocker |
|---|---|---|---|
| RC7.4-PERF.2 | PERFORMANCE_PASS (receipts sealed + independently re-verified components) | B4 1.277×/token, 1.236× aggregate RTF vs true B3; topk readmission PASS on fresh env; GEMV rows1 1.279× standalone | full-runtime re-run + quality pilot need restored environment |
| RC7.4-CAUSE.2 | PARTIAL | toolkit discipline proven (RCA-HIP-SHFL caught by gate); D2 bit-identity; step-graph sub-ULP + RNG repeat determinism | F02 first-divergence blocked (data loss); first-request RNG divergence unclosed |
| RC807-R.1 Trace | PASS_WITH_LIMITATIONS__SUMMARY_ONLY | busy union established (prior session, committed) | raw recompute impossible (traces lost) |
| RC807-R.1 SONG | PASS_WITH_LIMITATIONS__SUMMARY_ONLY | dual EOS 22/22, full AR+NAR cost recovered (committed) | raw per-attempt receipts lost |
| RC807-R.1 Integration | PASS_WITH_LIMITATIONS | worker 12/12 re-verified; disposition/supersession committed; Q3O erratum closed | Windows NOT_RUN; PER replay input missing |
| B4 Candidate | B4_PERFORMANCE_PASS_QUALITY_PENDING | identity manifest frozen | five-metric pilot NOT_RUN |
| RC7.5 Admission | NOT_GRANTED | gate list documented | quality + RNG closure + stability soak |

## 2. Performance Scoreboard（自然歌曲 A/B，真实 B3 = smoke_b3）

| Metric | Matched B3 (true) | B4 | Speedup | Scope |
|---|---:|---:|---:|---|
| ABC Planning (s, en_short) | 15.96 | 10.20 | 1.57×* | *轨迹不同，仅参考 |
| Semantic Decode ms/token | 20.836 | 16.315 | **1.277×** | 4 请求 2 重复，逐token归一 |
| AR (s, aggregate) | 317.41 | 442.69/2 = 221.3/rep | 1.43×* | *含歌曲变短效应，不得引用为纯提速 |
| NAR (s, aggregate) | 61.5 | 53.9 | — | 冻结 NAR 路径（N1 负结果保留） |
| VAE | 4.4s/traced song（历史） | 未单独计量 | — | 收据不足 |
| Graph Launches | 每步 eager 多 kernel 提交 | 每步 1 次 graph replay | 采样链 270→249µs (readmission: 284.6→265.6) | microbench |
| Kernel Dispatches | Level A GPU-fed 下 D1 无优势 | 同左 | host-dispatch 路径才有收益 | 已披露 |
| GPU Busy Union | 上会话建立（committed 摘要） | 未重测 | — | 原始 trace 丢失 |
| Internal Gaps | 同上 | 未重测 | — | 同上 |
| Server E2E RTF (AR+NAR) | 0.8254 | 0.6676 | **1.236×** | 聚合 |
| Client E2E | 8 transport 收据 957.7s（历史 SONG） | 未测 | — | — |
| Aggregate RTF | 0.8254 | 0.6676 | 19.1% 改善 | vs true B3; vs B3' 为 7.7% |
| Peak VRAM | 未收据 | 未收据 | — | 需重测 |

## 3. Numerical Correctness Scoreboard

| Qualification | Verdict | Evidence |
|---|---|---|
| Real Shape Kernel Tests | PASS | GEMV_ROWS1_STANDALONE_REVERIFICATION.json（10 shapes，bit-identical，0.31-0.38 ULP） |
| Fixed-trajectory Replay | PASS | D2 qualification 400 步 max_abs_err=0.0；Level A 5 重复 |
| TopK Semantics | PASS | 双环境 admission（tie/span>255/NaN/边界/shape/device 控制） |
| Sampling RNG | PARTIAL | 重复位级一致（b3 全部、b4 两重复）；step-graph 首请求分叉未闭合 |
| Graph Dynamic State | PARTIAL | mask 原位变异流经捕获（PASS）；首请求 RNG 分叉 LIMITATION |
| Long-context KV | NOT_RUN (this session) | 上会话 p2_en_long 4278 tokens 正常完成（收据）；专门 recapture 浸泡未做 |
| Natural Dual EOS | PASS | 22/22 arm-requests（sealed receipt） |
| ODE32 | PASS | 全部收据 ode_steps=32 |
| First Sampling Divergence | NOT_RUN | F02 资产丢失（CAUSE2-02 阻断） |
| Reverse Intervention | NOT_RUN | 同上 |
| G30 | UNCHANGED | 5/6 CONFIRMED + logits→sampling PARTIAL（RC7.4-X 状态如实保留） |

## 4. Five-Metric Quality Scoreboard

| Metric | Official paper | Historical B3 | Matched B3 Pilot | B4 Pilot |
|---:|---:|---:|---:|---:|
| SongBench | 6.7316 | 6.74099 | NOT_RUN | NOT_RUN |
| PER | 8.44% | 8.702155% | NOT_RUN | NOT_RUN |
| MuLan | 0.5068 | 0.507012 | NOT_RUN | NOT_RUN |
| AllMusicCaps | 0.4054 | 0.407567 | NOT_RUN | NOT_RUN |
| Q3O | 4.6819 | 4.699324 | NOT_RUN | NOT_RUN |

全部 NOT_RUN：冻结评测器随 /data 丢失。历史列的样本量/口径见 RC7.4-X EVAL 收据；本次没有任何新质量数据，不得以任何方式引用为 B4 质量证据。

## 5. CPU-only Reconciliation Scoreboard

| Work | Before | After | Evidence |
|---|---|---|---|
| Raw trace parsing | Published aggregates | 上会话完成流式复算；本次确认 committed 摘要 + 原始丢失披露 | INTEGRATED_CPU_REGRESSION_REPORT.md + ENV_DATA_LOSS_INCIDENT.md |
| GPU Busy Union | NOT_ESTABLISHED | 上会话建立（摘要提交） | 同上（raw 复算不再可能） |
| Token normalization | Corrected summary | 摘要保留 | 同上 |
| SONG timing coverage | 8/22 | 22/22（数字已提交：AR 1909.457s / NAR 387.054s） | SONG_PROTOCOL_DEVIATION_REPORT.md |
| SONG dual EOS | NOT_REVERIFIED | 22/22（committed 摘要） | 同上 |
| RC806 worker integration | Partial | 12/12 **本次独立复跑 PASS** | tests/test_rc807r1_worker_concurrency.py |
| C.1 toolchain integration | Partial | 统计模块 + Q3O 回放已提交；PER 输入缺失如实保留 | RC73C1_STATISTICAL_REPLAY_REPORT.md |
| Historical PR asset coverage | Partial | 5107 行处置矩阵 + supersession 矩阵提交 | FULL_ASSET_DISPOSITION_MATRIX.csv |

## 6. Historical PR Disposition

| PR | Full asset coverage | Clean successor | CI | Remaining blocker | Recommendation |
|---|---|---|---|---|---|
| #30 | 1225/1225 处置完毕 | 本分支（待推送） | exact-head 待推送后 | 仅所有者授权 | READY_FOR_HISTORICAL_CLOSURE |
| #31 | 995/995 | 本分支 | 同上 | 仅所有者授权 | READY_FOR_HISTORICAL_CLOSURE |
| #32 | 470/470 | 本分支 | 同上 | 受限证据本地化 | RETAIN_OPEN_PARTIAL |
| #33 | 491/491 | 本分支 | 同上 | 评测器恢复后复核 | RETAIN_OPEN_PARTIAL |
| #34 | 484/484 | 本分支 | 同上 | 原始 .dat 本地 | RETAIN_OPEN_PARTIAL |
| #35 | 475/475 | 本分支 | 同上 | F02 首分叉 tracer 未建 | RETAIN_OPEN_PARTIAL |
| #36 | 489/489 | 本分支 | 同上 | 仅所有者授权 | READY_FOR_HISTORICAL_CLOSURE |
| #37 | 478/478 | 本分支 | 同上 | 编辑性 supersession，保留至 RC7.5 | RETAIN_OPEN_PARTIAL |

## 7. Scientific Negative Results

1. **Level A vs Level B 的 step-graph 收益差**：GPU-fed 固定轨迹重放中 D1 仅 1.019×、B4 1.233× < D2 1.287×；自然路径才体现 host-dispatch 收益（1.042×）。结论：图捕获收益主要在 host 调度路径，评估必须用产品路径而非 GPU-fed 重放。保留，未来基准方法学依据。
2. **RCA-HIP-SHFL（正向负结果）**：CUDA 风格 4 参 __shfl_xor 在本工具链静默错绑（返回 2^32），被 ULP 数值门禁拦截；回归测试入库。任何未来 HIP 内核移植都必须过同一门禁。
3. **首个请求 RNG 分叉**：step-graph 会话首请求与后续同种子请求音频不同（收据级证据），re-seed 补丁的闭合性未被证明。作为 PARTIAL 如实保留。
4. **Fast NAR（历史，维持冻结）**：N1 1.008× 负结果不重测、不引入 B4。
5. **/data 环境事故**：所有依赖该卷的进一步实验被阻断——本会话将其作为可复核的失败路径记录（RCA 台账），未伪造任何替代结果。

## 8. GitHub Delivery

| Mission | Actual PR URL | Exact HEAD | CI | Review |
|---|---|---|---|---|
| PR A/B/C/D（合并为单一集成分支） | **BLOCKED_NO_CREDENTIALS**（无 push 凭据；命令见 overnight/.../DELIVERY_INSTRUCTIONS.md） | 本分支 4 个会话提交（97f8bbe 基线之上） | 待推送后在 exact-head 运行 | SAME_AGENT_SELF_CHECK + 隔离上下文复验（未声称独立人类评审） |

分支：`mission/rc74-perf2-dense-graph-acceleration`（含 e56e584、4c410ad 及本会话 3 个后续提交）。建议 PR 切分：PR A = e56e584 + 复验提交；PR C = 4c410ad + ledger 修订提交；PR B = 工具与阻断披露；PR D = 收口提交（B4 manifest + verdict）。4c410ad 依赖 e56e584（patch 文件交叉修改），故保持单一分支线性历史，未强行拆分。

## 9. Resource Accounting

- 战役墙钟（本会话）：13:12:49Z 起，预算 8h，实际收尾 ~14:5x Z（约 1 小时 45 分；剩余预算未耗尽——所有可执行高信息增益任务已完成，无价值填充实验不做）
- GPU 活跃：约 25 分钟（topk 复验 2 min；GEMV JIT 构建+复验 20 min；shfl 探针 2 min）；GPU 独占，无并行租户；lease 已释放，无残留进程
- CPU-only：worker 12/12（1 min）、guard（2 次）、语法回归（全部脚本）、账目/报告写作
- 评测器时间：0（不可用）
- 失败实验时间：GEMV 初版数值失败 + RCA ≈ 20 分钟（产出 1 个真实根因 + 回归测试）
- 磁盘：/workspace 98% 满（586MB 余量），全部新增证据 < 60KB；/tmp 用于 JIT 构建
- 预算偏差：无超时；无提前封存——剩余预算内无可执行任务（环境阻断如实声明）

---

## 附：关键收据索引

- `reports/rc74p2/MATCHED_AB_SCOREBOARD.json` — Level B 唯一幸存收据（本次封存）
- `reports/rc74p2/MATCHED_AB_ANALYSIS.md` — 分解审计与披露
- `reports/rc74p2/GEMV_ROWS1_STANDALONE_REVERIFICATION.json` — 独立复验 1.279×
- `reports/rc74p2/GRAPH_SAFE_TOPK_READMISSION_20261205.json` — 新环境 topk PASS
- `reports/rc74p2/B4_RUNTIME_IDENTITY_MANIFEST.json` — 候选身份冻结
- `reports/rc74-cause2/CANDIDATE_NUMERICAL_GATE_LEDGER.json` — 统一数值门禁
- `reports/rc807-r1/RC807_R1_FINAL_GATE_LEDGER.json`（ledger/2）+ `ENV_DATA_LOSS_INCIDENT.md`
- `overnight/rc74-perf2-cause2-rc807r1/` — 战役状态、实验注册、RCA 台账、最终判定
