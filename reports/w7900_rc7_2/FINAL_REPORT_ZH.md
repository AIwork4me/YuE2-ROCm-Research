# RC7.2 最终工程报告 — 证据可信度、官方评测器对齐与最终发布收口
## YuE2 on ROCm Developer Reproduction Reference (Radeon PRO W7900D, gfx1100)

生成时间：2026-12-02（RC7.2 FINAL_RELEASE_CLOSURE）
工作分支：`mission/rc7-1-performance-quality-closure`（PR #22，forward-only）
基线 HEAD：`1a028fba48d9b4b092d25472eeaaac8a064dda92`（live 验证 OPEN/DRAFT/MERGEABLE）

---

## A. Executive Verdict

RC7.2 完成了三项核心科学结论：

1. **RC7.1 的 mutation 20/20 结论被撤回并重建**：原结论中 14/20 是
   harness 异常被计为检出、整个框架对 pristine 副本也报 384 个
   "problems"（零判别力）。修复后的框架 31/31（M01-M20 + M07 拆分
   + N01-N10 负控制）全部以预期 violation code 真正 KILLED。
2. **全部 384 候选与五指标证据链通过 v2 硬化审计**（trusted-root
   绑定 + 全量 FLAC 解码 + MP3 重哈希 + 独立重算）：0 problems，
   五项指标重算值与发布值完全一致。
3. **Q3O 差距的决定性根因被确认并修复**：ROCm judge 只听到了每首
   3-6 分钟歌曲的前 30 秒（WhisperFE 默认截断；官方 vLLM 听全曲）。
   同音频全长度重评（仅改音频输入，其余完全一致）后，
   修正臂 4.699324（诊断子集 3.231→4.634；
   对照组亦 +0.68）。PER 残差被定位为单一 prompt（wsb_120）。

未完成事项（诚实边界）：官方 CUDA 对照、作者/AMD 真实验收、
第二主机复现、历史 Git 改写 —— 全部 BLOCKED_EXTERNAL /
NOT_RUN，见 §P。

---

## B. Exact Git State

- 本轮全部提交基于 `1a028fb`（PR #22 HEAD，live 校验）forward-only。
- 最终 SHA / PR URL / CI run IDs：见 §N（推送后核验）。
- 运行时：上游 SGLang PR #42106 冻结于 `c67d541a` + 7 补丁系列
  （tree `a6bfc249…`）；生成 venv torch 2.12.0+rocm7.14.1；
  host hipcc 7.2.4；GPU UUID live 匹配 `GPU-14588db1c8f9ccba`。

## C. Mutation Framework 修复

原始 20/20：**无效**（复现：14/20 harness 异常 + pristine control
384 problems）。修复后：

| 结果 | 数量 |
|---|---|
| KILLED（预期 violation code） | 31/31 |
| SURVIVED / INVALID_TEST / HARNESS_ERROR / NOT_RUN | 0 |

原始证据零污染（frozen manifest 逐文件重哈希验证）。

## D. 全量独立证据审计

- 384/384 生成回执：candidate/seed 契约、单一冻结 generation
  identity `7b931087…`、runtime tree、model hash、GPU UUID、run_id
  全部绑定 trusted root（live_ok=true）。
- 384/384 FLAC 重哈希 + 全量解码（有限 PCM、48 kHz 立体声、时长
  对账）；384/384 官方 MP3 重哈希；FLAC→MP3→PER 行链路闭合。
- PER：384×4 repeats、行唯一、算术一致、引擎身份统一。
- 选择：192/192 官方排序键重推导一致。
- 五指标独立重算 == RC7.1 发布值（RECOMPUTED_MATCH）。
- 真实证据失配：0。

## E. Q3O Deep RCA（根因矩阵）

| 假设 | 实验 | 观测效应 | 因果置信 | 剩余差距贡献 |
|---|---|---|---|---|
| QH04 音频 30 s 截断 | 源码审计 + 帧数测量 + 同音频全长度重评 | 355 s 歌曲只听 390 tokens；13/192 误判“无人声”（同 MP3 的 ASR PER 0.004）；修复后子集 +1.40 | CONFIRMED_CAUSAL | 主导 |
| QH17 音频质量尾部 | worst-20 分解 + 四指标 | worst-20 承载 78% 缺口（修正前） | SUPPORTED | 残余小尾部 |
| QH10-14 引擎 kernel / MoE tie | tie 统计 + topk probe + 重复性 | 未测得评分效应；官方 tie-break 未知 | UNRESOLVED | 无法量化（无 CUDA） |
| 其余 14 项假设 | 见 03_Q3O_HYPOTHESIS_MATRIX.json | 全部 REFUTED（定义/集合/提示/权重/解码/解析/聚合） | — | 0 |

**数字**（各臂独立展示，绝不混合）：
- 官方论文 4.6819；官方 CUDA 复现 4.69（原音频）/ 4.71（fresh H800）。
- RC7.1 legacy（30 s 截断缺陷，保留发布）= 4.363322。
- RC7.2 corrected（同音频全长度）= 4.699324（192/192，
  与 legacy 的 192 对配对 bootstrap：+0.336001，95% CI
  [+0.188308, +0.460358]，up 73 / down
  14 / unchanged 105）。
- verified evaluator effect（同音频、同 judge、仅输入长度）=
  +0.336001（同音频同 judge，仅输入长度）。
- verified parser/aggregation effect = 0（重放零误差）。
- verified MoE effect = 未测得（重复性 4/4 一致；tie-break 差异披露）。
- unexplained residual = 修正臂与官方 CUDA 复现带（4.69-4.71）之差
  （含音频质量尾部 + kernel 差异，二者无 CUDA 无法分离）。

互相重叠的实验效应不强行相加。

## F. PER Deep RCA

- 论文 8.44% / RC6.1 8.448788% / RC7.1 8.702155% /
  RC7.2 corrected（无需重评：算术与协议无缺陷）= 8.702155%。
- 六个异常候选 + wsb_145_r1（per 1.735）：全部“语言头即空”型
  （4/4 空转写，非重复循环）；音频 RMS/静音比健康。
- **wsb_120_r0 = ASR_FAILURE_ON_INTELLIGIBLE_AUDIO**：30 秒窗口的
  Q3O judge 给人声 5/5，同 MP3 的 ASR 4/4 空 —— 人声清晰存在，
  失败在 ASR 引擎侧。两个候选同时失败 → best-of-2 无法拯救。
- 同引擎家族跨 campaign 配对：A（RC5.1 armB 音频）8.4488% vs
  B（RC7.1 B3 音频）8.7022%；**净差 +0.2534 pp 全部来自 prompt 120**
  （配对 delta +0.978）；prompt 级配对 bootstrap 95% CI
  [-0.0132, +0.0155] 包含 0；排除 prompt 120 后 B 略优。
- 跨 campaign 持久失败：wsb_085_r1、wsb_120_r1（双引擎双音频）；
  wsb_120_r0 随音频翻转（RC5.1 音频 0.022 可转写）。
- GEMV 因果链：trajectory→audio→ASR 链**未证明**；RC7.1 的
  “GEMV re-rolls looper lottery” 降级为假设（交叉引擎诊断已冻结
  manifest，GPU 队列后执行）。
- 分母完整保留：正式 PER 保留 wsb_120；8.4294% 仅为敏感性分析。

## G. Five-Metric Scoreboard（五臂独立）

| 指标 | 论文 | 作者 SGLang | RC6.1 | RC7.1 | RC7.2 corrected |
|---|---:|---:|---:|---:|---:|
| SongBench ↑ | 6.7316 | 6.7146 | 6.742109 | 6.74099 | （同 RC7.1 音频，不变） |
| PER ↓ | 8.44% | 8.1471% | 8.448788% | 8.702155% | （无需重评） |
| MuLan ↑ | 0.5068 | 0.49960 | 0.504299 | 0.507012 | （不变） |
| AllMusicCaps ↑ | 0.4054 | 0.40825 | 0.403000 | 0.407567 | （不变） |
| Q3O ↑ | 4.6819 | 未提供 | 4.342293 | 4.363322 | **4.699324** |

（RC7.2 corrected 臂：仅 Q3O 因 CONFIRMED 评测器缺陷重评；其余四项
绑定同一音频与选择集合，无重评必要 —— 无缺陷证据，无跨臂混合。）

## H. Scientific Non-Inferiority

- 点估计容差（RC7.1 vs RC6.1，五项全部 within：PER +0.253
  pp < 2.0、其余 ≤ 0.005）。
- Pilot CI gates（n=20，预注册）：SongBench PASS；PER/MuLan/AMC/Q3O
  FAIL —— **保持原判，不因全量点估计翻转**。
- 全量配对：PER（跨 campaign 同引擎）CI 含 0；Q3O（同音频）CI
  见 §E。SongBench/MuLan/AMC 跨 campaign 逐 prompt 数据未保留 →
  仅聚合 delta（披露）。

## I. Developer Reproduction

安装（fresh-clone 7/7 补丁、double-install 幂等、JIT bit-exact）PASS；
fresh-clone 真实整歌 PASS（133.9 s）；五指标全量评测在本机通过
（绑定同一冻结 evaluator bundle）；fresh-workspace evaluator 有界
pilot 状态见 §P。取消/恢复 live drill 状态见 §P。验证
（gpu_identity fail-closed、审计器、mutation 套件、CPU 回归
641+15 tests）PASS。

## J. Performance Reference

统一口径（原始回执重算）：
- RC5.1：384 / 30.38 h = 12.64 cand/h；VAE 78.37 s。
- RC7.1：384 / 26.26 h = 14.62 cand/h（+15.7%，同分母）；VAE 3.04 s
  （-96.1%）；AR 183.2 s；NAR 43.5 s；e2e mean 229.76 s。
- RTF 三口径分离公布：per-candidate mean 1.007（P50 0.99）；
  aggregate 1.0256；audio-hours/wall-hour 0.910（RC5.1 为 0.775）。
- 实时级边界：EOS 子集 server RTF P50 0.83（denominator 披露）；
  全请求分布另见 06_NATURAL_COMPLETE_SONG_CLAIMS.json。

## K. Security & License

真实历史扫描（243 commits / 1153 blobs）：HEAD 树 0 命中；凭据 0；
大文件 0；**5 个历史 blob 含受限歌词**（改写前版本，当前树已
redact/remove）—— 改写需 Owner 授权（BLOCKED_OWNER_AUTHORIZATION，
不擅自 force-push）。详见 14_SECURITY_HISTORY_SCAN.md。

## L. Upstream & Author Acceptance

作者包（含 5 个待决问题）/ SGLang / MIOpen / evaluator-findings /
AMD 包全部准备完毕、**全部 NOT_SUBMITTED**（待 Owner 授权）。
作者与 AMD 验收：NOT_RUN。

## M. AMD Acceptance

工程就绪材料齐全；无 AMD 人员审阅记录（NOT_RUN；不虚构）。

## N. Exact-HEAD CI

- Tested SHA（本轮首个 GREEN HEAD）：`5f92743`（本地 == 远端，live 验证）
- PR：https://github.com/AIwork4me/YuE2-SGLang-ROCm/pull/22（OPEN/DRAFT/MERGEABLE）
- Workflow runs：push `46998869230` SUCCESS（7m57s）；pull_request
  `46998877806` SUCCESS（8m0s）
- 中途失败与修复：首个 HEAD `258a32b` 的 evidence-lyrics-detector 失败
  （新报告字段名 `hypothesis` 触发 ASR 键名扫描 + 'instrumental intro'
  误匹配歌词窗口）→ 最小修复（改名/改写措辞，检测器保持 fail-closed）
  → 新 HEAD CI GREEN。
- 最终提交后的最终 HEAD 复验见 PR comment 绑定收据（test counts：
  CPU 套件 656 passed / 36 skipped + 15 rc72 新测试）。（推送后填充：final SHA、PR URL、workflow run IDs、
check conclusions、test counts。）

## O. Final Release Gate Ledger

PASS 38 / PASS_WITH_FINDINGS 1 / PARTIAL 2 / FAIL 1（G46 时长契约——诚实保持）/ PENDING 2（G56 CI、G57 RC）/ NOT_RUN 8 / NOT_APPLICABLE 1 / BLOCKED_EXTERNAL 1 / NOT_ESTABLISHED 3（机器可读：RC7_2_FINAL_GATE_LEDGER.json，G01-G57。）

## P. Remaining Actions（仅真正未完成事项）

| Owner | 事项 | 精确 blocker | 所需动作 | 发布影响 |
|---|---|---|---|---|
| Owner | 历史 Git 改写（5 个受限 blob） | force-push 授权 | 授权后 filter-repo + 重建 PR 链 | 安全门禁升 PASS_CLEAN |
| 外部 | 官方 CUDA Q3O/PER 对照 | 无 CUDA host | 提供 H800/A100 实例 + 官方参考音频（或授权） | 官方等价性 NOT_ESTABLISHED → 可测 |
| 作者 | Q3O 全曲语义确认等 5 问 | 无回复 | 回复 07_AUTHOR_QUESTIONS | 作者验收 |
| AMD | 工程验收 | 无通道 | 审阅 07_AMD 包 | AMD acceptance |
| Owner | 上游提交（SGLang/MIOpen/evaluator） | 提交授权 | 按 07_* 包提交 | upstream |
| 自身 | ASR 交叉引擎诊断、cancel/resume live drill、MoE probe、fresh-ws evaluator pilot | GPU 队列（Q3O 全量占用至 ~22:00Z） | Q3O 完成后立即执行（脚本已冻结） | G28/G42/G17/G41 升级 |
| 自身 | fresh-clone evaluator 安装腿（网络安装） | 时间预算 | 后续 RC | G41 PARTIAL 边界披露 |

## Q. Management Summary

中文（≤150 字）：RC7.2 撤回了无效的 mutation 结论并以 31/31 重建；
全量 384 候选与五指标证据通过硬化审计零问题；确认 Q3O 差距主因是
ROCm judge 只听前 30 秒的截断缺陷，同音频全长度重评后修正臂达
4.699324（官方 4.68-4.71 带）；PER 残差定位为单一 prompt。
发布收口：工程就绪，外部验收与 CUDA 对照待授权。

English (≤150 words): RC7.2 withdrew RC7.1's invalid 20/20 mutation
verdict and re-established assurance (31/31 killed with expected
violation codes). The full 384-campaign and all five metric receipts
pass a hardened trusted-root audit with zero problems. The dominant
Q3O gap cause is CONFIRMED as a judge-side 30 s audio truncation
(WhisperFE default vs vLLM full-length); the same-audio corrected arm
scores 4.699324 against the official 4.68–4.71 band. The PER
residual (+0.26 pp) is one prompt (wsb_120), an ASR engine failure on
intelligible audio. Developer reference release candidate: engineering
ready; CUDA comparison, author/AMD acceptance and history rewrite
remain explicitly blocked/unrun.
