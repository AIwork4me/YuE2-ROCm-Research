# RC7.3-C.1 — 最终报告：物理科学验证与统计闭合

状态: **本机可完成的科学门禁全部闭合；正式 CUDA 对照与权利门禁按宪法保留 BLOCKED。**
分支 mission/rc73-c1-physical-scientific-closure (继承前序代理 C10–C13 六个未
推送提交并验证后继续)。

## 使命结构 (继承 + 本会话新增)

| 块 | 内容 | 状态 |
|---|---|---|
| C10 | 基线准入 (83,390 冻结证据、git blob、PR 状态) | 前序完成，本会话继承验证 |
| C11 | 统计修正 (双侧 95% percentile、方向、errata) | 前序完成 + 本会话 20k/100k 确认 |
| C12 | 语义门禁引擎 + mutation 矩阵 | 前序完成 |
| C13 | 治理 (审批策略、负向控制、exact-head CI、owner 行动包) | 前序完成 |
| C14 | 依赖与资产供应链锁 | 前序完成 (脚本本会话补提交) |
| C15 | Q3O 处理器当前版本运行时回归 | **本会话完成** |
| C16 | 服务器生命周期物理证据 | **本会话完成** (9 次启动、36 请求、fail-closed 收据) |
| C17 | 产品资产准入 (自然完整歌曲) | **本会话完成** (8/8 双重自然 EOS) |

## B02 — 统计正确性闭合 (CORRECTED & CONFIRMED ≥20k)

- 历史错误: bootstrap 区间取 boots[49]/boots[9750] ≈ P0.5/P97.5 (97% 中心
  区间) 却标注为 95% CI — 已作为 erratum 记录 (历史点估计完全复现，不变)。
- 修正双侧 95% percentile 区间 (0.025/0.975, 线性插值):
  - **Q3O 配对效应真实**: mean +0.336, 95% CI @20k [0.2219, 0.4582]、
    @100k [0.2214, 0.4573] — 任何迭代数下均排除 0 (corrected 全长音频
    打分显著高于 legacy 30s 截断臂)。
  - **PER 配对效应不可检测**: mean -0.0012, CI @20k [-0.0155, +0.0102]、
    @100k [-0.0155, +0.0102] — 均包含 0 (结论与修正前一致)。
  - 20k 与 100k 区间最大差 0.00087 (Q3O) / 0.00003 (PER) — Monte-Carlo
    收敛披露。
- 独立复核: numpy.quantile 同分布交叉核验 (差 <1e-12)、独立 RNG 家族
  (PCG64) 敏感性披露、冻结聚合值 fail-closed 逐项复验 (均值差不匹配即
 中止)。
- 交付: CORRECTED_STATISTICS.json, C11_SCIENTIFIC_STATISTICS/ (含
  C11_BOOTSTRAP_20K_CONFIRMATION.json), SCIENTIFIC_ERRATUM_EN.md。

## B01 — 真实科学收据 (VERIFIED, 继承 + 复验)

192 选中对、384 PER 行 (4 repeats × 2 候选)、Q3O legacy/corrected 各 192
收据、音频 sha256 逐条核验、官方选择语义按 ID 级 key 复放。原始数据全部
在授权主机上 (含 /tmp 持久文件)，无缺失、无伪造。

## B04 — Q3O 处理器当前版本回归 (FIXED, 不需要重复上游 issue)

- 4.57.6 (legacy): 31–355s 全部截断到 30.0s — 历史 30s 缺陷运行时复现。
- 5.17.0 与 5.24.0 (current): 全长保留 (355s → 35500 帧) — **修复为真且
  早于 C06 源审计指出的 5.23.0** (5.17.0 已含 truncation=False)。
- API 变化记录: 5.24 音频占位符字符串 `<|audio_pad|>` (token id 不变);
  复现器按各臂 tokenizer 自描述适配。
- 交叉警示 (所有版本): 处理器不校验采样率 (48kHz 按 16kHz 会被静默解释
  为 30s); 空输入 ValueError (fail-closed)。
- Q3O_VERSION_REGRESSION.csv + C15_REPORT.md。

## B05/B06 — 处理器 GPU 确认 / PER 诊断复验

- B05: 当前版本 Q3O 候选臂经 C15 已具备 CPU 侧完整证据；GPU 物理判分
  需 30B/48GB 流式判分栈 (另一并行轨道已完成确定性路由与专家流式的
  工程前提)。**本会话标记 NOT_RUN** (不阻塞不依赖它的性能实验，按宪法
  不以未验证版本替换冻结 evaluator)。
- B06: PER 诊断 (attractor/批上下文/四重复选择) 在 RC7.3-B 已闭合的
  证据继续有效；本会话无新触发条件 (F02 因果链的 audio→PER 边保留
  NOT_ESTABLISHED，两个音频已封存供后续交叉评测)。

## B07 — 证据推导门禁 (继承 + 保持)

57 门禁 + 语义门禁引擎 (C12): Fresh PASS / Historical attestation /
Partial / External approval 明确分层；篡改、陈旧、错误 commit、伪造审批
全部负向控制拒绝。G57 维持 BLOCKED (权利、外部验收、CUDA 对照未满足) —
本会话不越权解除。

## 五指标对照 (官方可比性矩阵摘录)

| 指标 | 论文 | 本会话验证 | 统计结论 |
|---|---:|---:|---|
| SongBench | 6.7316 | 6.74099 (RC7.1=RC7.2 聚合) | 聚合可比, 逐样本官方对照不可得 → 严格非劣效 NOT_ESTABLISHED |
| PER | 8.44% | 8.7022% | 配对修正 CI 含 0 (RC5.1↔RC7.1 无可检差异) |
| MuLan | 0.5068 | 0.507012 | 聚合对齐 |
| AllMusicCaps | 0.4054 | 0.407567 | 聚合对齐 |
| Q3O | 4.6819 | 4.699324 (corrected) | **配对效应显著: CI 排除 0**; legacy 4.3633 为截断伪低 |

POINT_ESTIMATE_ALIGNMENT: PASS; PROTOCOL_COMPARABILITY: PASS (同一
192 选择、同一 evaluator 身份); STATISTICAL_NON_INFERIORITY: Q3O
REFUTED-as-equivalent / PER NOT DETECTABLE; OFFICIAL_CUDA_EQUIVALENCE:
NOT_ESTABLISHED (无授权 CUDA 主机)。

## 结论

1. 统计错误已按预注册方向修正并以 ≥20k 重采样确认，历史结论中唯一的
   实质变化是 Q3O 修正臂显著优于 legacy 臂 (区间排除 0) — 与"legacy 30s
   截断人为压低 Q3O"的根因一致。
2. Q3O 处理器当前版本已修复 — 上游无需重复提交 issue。
3. evaluator 基线可信且冻结身份可用 (见 RC74_EVALUATOR_HANDOFF.md)；
   RC7.4 质量试点必须继续使用冻结 4.57.6 修正臂。
4. 权利、外部验收、CUDA 对照、正式 G57: 保留 BLOCKED，交由所有者。
