# AUTHOR_REVIEW — v1.6 FINAL（F04–F07 已集成；F09/F12 已完成）：贡献边界、许可/引用与待作者、AMD 确认的问题

> **联合评测更新**　[RX 7900 XTX 生成与 8060S 评分的五项结果](../blog-review/README.md)已覆盖 384 个候选和 192 个选优。下文的四项范围与 Q3O 取消状态仅指 RX 单机任务。
> The [joint review](../blog-review/README.md) adds Windows-native R3 Q3O scores. The original RX-only acceptance decisions below remain unchanged.

> [公开复核说明](PUBLIC_REVIEW_ZH.md) · [中文工程稿](BLOG_DRAFT_ZH.md) · [当前验收](FINAL_ACCEPTANCE.json) · [复验回执](REMOTE_VERIFICATION.json)
> The 2026-12-27 freeze describes the GPU experiment. Public file hashes and CPU verification are versioned separately. Use the linked review for scope and read-only commands.

**Status: FINAL / FROZEN（2026-12-27T21:50:00Z）— F04、F05、F06 与 F07 已交并集成；F09/F12 已完成；`FINAL_ACCEPTANCE.json` 为最终验收。** 本文面向 YuE2 作者与 AMD 审阅者，不是 AMD 或作者的名义发布；没有上游合并、没有 AMD 认证、没有作者签字。**本文件不是 AMD/作者背书的发布稿。**

Sources: `BLOG_CLAIMS.md`（final claim ledger）、`analysis/f11_v16/drafts/v16_pending_inputs.md`（closed audit trail）、`FINAL_ACCEPTANCE.json`。Baseline-style predecessor: v1.5 `AUTHOR_REVIEW.md`（history only）。

- **Campaign:** `YUE2-INT8-1.6-RX7900XTX-BLOG-FINAL` · **Branch:** `validation/yue2-int8-v16-blog-final` · **Base:** `452b5c3ce5d098576ff98f460c84f54272be03f5`（PR #57 head）
- **Final freeze / anchors:** 2026-12-27T21:50:00Z; content anchor `f3e53b90f7a5350ce46adf1db0200e234e84d93b`; PR #58; manifest entries 1387. **Gate source:** `F/FINAL_ACCEPTANCE.json` (snapshot 2026-12-27T21:22:42Z); per-family F04/F05/F06/F07 verdicts as recorded. `INT8_PRODUCTION_PERFORMANCE=PASS_WITH_SCOPE` accepted; six final judgements recorded.

## 1. 一句话边界

**YuE2 的模型架构、权重、VAE、训练与 H128 INT8 delta 的量化设计来自公开的 YuE2 项目与 `yiakwy-xpu-team` 模型发布；作者 fork 与 Flash Float 提供 SGLang/YuE2 运行时、图捕获/采样与 kernel 基础；本资格验证线（v1.3 → v1.4 → v1.5 → v1.6）负责 ROCm 10.1 / WSL2 适配、gfx1100 兼容与融合激活量化补丁、24 GB 池控制、评测器补丁，以及独立的性能/质量/数值验证。上述均未获作者或 AMD 的事先认可。**

v1.6 的新增工作仍是**资格验证线**：B1/B2 候选构建与测量、独立 R_oracle、F02 诊断/重复性、F04 VAE 完整配对（24 prompts / 48 real latents）、F05 ASR batch/env 诊断（16 env conditions + focus8 matrix + 50-slot anomaly set）、F06 native 异常审计（12 anomaly slots）、F07 R/B 性能消融（76 pairs/152 rows）、F08 复算、F10 数据修复、F11 图表与文档。**不是新模型训练、不是新模型权重、不是新算法（Hadamard/Sylvester、dp4a、step graph 都是既有设计）。** 未改模型权重、tokenizer、评测集、阈值；未做新的 BF16 全量生成；未做人工听评；未合并上游。

## 2. 贡献边界（继承 v1.5 的 pin，v1.6 未改）

| # | 组件 | 来源 / 固定引用 | 归属（我们理解） | v1.6 做了什么 |
|---|---|---|---|---|
| 1 | YuE2-3B 基础模型与架构 | `m-a-p/YuE2-3B` @ `8f24312f…`；本地模型卡 `cc-by-nc-4.0` | YuE2 作者（m-a-p）；权重 CC BY-NC 4.0 | 无改动；继续按每槽 `B_p…_c…` 复算，无新生成 |
| 2 | legacy VAE（48 kHz stereo FP32） | `m-a-p/YuE2-Vae-legacy` @ `b54118f0…`；权重 sha `b6d28362…` | YuE2 作者；CC BY-NC 4.0 | F04 已交付：24 prompts / 48 real latents / 96 arms V0↔V1 配对；VAE_NUMERICS PASS，但 PCM24 0/51、native winner flip prompt 12 → VAE_NUMERICAL_QUALIFICATION=NOT_CLEAN；未改生产 |
| 3 | INT8 H128 AR delta（165 decode linear；165 weight_int8 + 165 weight_scale） | `yiakwy-xpu-team/YuE2-3B-INT8-H128` @ `039ec60a…`；`ar_int8.safetensors` sha `20a95c25…` | HF 发布方 yiakwy-xpu-team；delta 是 YuE2-3B 的 quantized derivative，模型卡写明沿用非商用权重许可 | 复算 165 个 weight_int8 + 165 个 scale；未改量化语义/权重 |
| 4 | Hadamard-128、per-row weight scale、per-token per-128 activation scale、`max(amax,1e-8)/127` | delta 的 `quant_config.json` / README、`int8_h128.py` | **设计归属需确认**（模型卡未写明 Hadamard/calibration 的具体作者）；不自行归给 YuE2 论文作者 | v1.6 用 independent R_oracle 验证该规格；指出 R_exact 的实现 double rounding 缺陷；未改规格、未改阈值 |
| 5 | SGLang 运行时 fork | `yiakwy-xpu-ml-framework-team/AMD-sglang-benchmark-fork` @ `5a105f03…`；source tree commit `169e03cc…`；Apache-2.0 | fork 维护方；未核实其是否等于 YuE2 论文作者 | v1.6 只读运行，无生产 source 改动；未更改 B0 路径 |
| 6 | Flash Float | `yiakwy-xpu-ml-framework-team/flash-float-jit-kernels` @ `ce4bdb51…`；Apache-2.0 | fork 维护方 | 只读；F08 继承 hook 复算 |
| 7 | gfx1100 兼容、融合 H128 激活量化 `quantize_act_h128` / `gemv_int8_block_kernel`、server identity | v1.3 补丁 0001；`block_int8_gemv.cu`；device code `62b4d39c…`、extension `12c4e7fc6b19df56` | **本资格验证线（Q）编写的研究补丁**；不是已发布 YuE2 上游代码 | B1/B2 是 v1.6 的**候选**（未采用）；B0 生产不变；B1 有独立 extension/构建/设备计数 |
| 8 | 24 GB 容量控制 | v1.4 D 补丁 0003；v1.4 `VRAM_24GB.md` | 本资格验证线；未获作者/AMD 审阅 | 未改；v1.6 无新内存声明；WDDM shared 不算 dedicated |
| 9 | WSL2 / ROCm 10.1 runtime | v1.4 `runtime-rocm101`；`ENVIRONMENT_LOCK.json` | 本资格验证线 | v1.6 以 lock/hardware snapshot 记录；没有 fresh v1.6 8/8 recheck（继承 v1.5） |
| 10 | HIP Graph / DeepSelect step graph / 快速 NAR 等 runtime 优化 | fork `5a105f03` 的 `cuda_graph.py`、`song.py`、`fastpath.py` | fork 维护方既有实现；不是本验证线发明 | F08 独立复算 warmup-excluded counts；hook 级，不是硬件计数 |
| 11 | 评测器补丁 0006/0007/0009/0010/0011 | D `patches/evaluator/`；evaluator bundle 2026.09.09.2 | 本资格验证线（v1.4）；0011 引起 v1.3→v1.4 的 31 个 PER 差异 | F05 已交付：两门 PASS（OMP 单机机制 + inner batch 因果；B8 不重现 H；H↔D UNPROVEN；no remediation）；F06 已交付：无 evaluator engineering defect；v1.5 的归因仍是历史 |
| 12 | WildSongBench 数据、五个指标、ASR 模型与 Q3O judge | WildSongBench；evaluator release 2026.09.09.2；Qwen3-ASR-1.7B @ `7278e1e7…`；Qwen3-Omni-30B-A3B-Instruct @ `26291f79…` | 各自作者/许可 | v1.6 只做四指标复算；Q3O 0/384 CANCELLED_BY_USER；无五指标结论 |
| 13 | 官方试听 demo | https://yiakwy-xpu-ml-framework-team.github.io/AMD-sglang-yue2/ | 作者/项目官方材料 | 不是本机测量/本机输出；不引用为本 campaign 输出 |
| 14 | v1.6 验证、RCA、报告 | F 的 `V16_F01_*`、`V16_F02_*`、`V16_F03_*`、`V16_F04_*`、`V16_F05_*`、`V16_F06_*`、`V16_F07_*`、`V16_F08_*`、`V16_F10_*`、`analysis/f11_v16/**`（F07 已交） | **本资格验证线（v1.6）** | 见 `BLOG_CLAIMS.md` 的 V16-* claim ledger |

**没有做的事：** 没有训练/微调模型；没有修改 bf16 权重、INT8 delta、VAE、NAR、tokenizer；没有新的 BF16 全量生成或 BF16 质量评分；没有新的 listening study；没有上游合并；没有 AMD 认证；没有“作者/AMD 已批准”的暗示。

## 3. v1.6 的新证据改变了哪些审阅问题（需作者/AMD 确认）

1. **参考语义 —— 最重要。** 我们构造了 independent R_oracle（exact integer Sylvester–Hadamard，hcoeff 181/2048，true single RNE，correctly rounded fp32 scale）。它显示 v1.5 “corrected” R_exact 的 torch `float64→float32→bfloat16` 是 double rounding：2310 capture 上 64 rotated values / 25 code 差（10 calls），scale 5.3476e-3、dequant 7.6851e-4 FAIL；extended 143 code 差。**这是参考实现的语义问题，不是权重/模型问题。** 请确认：H128 规格的 “one bf16 round” 是否就是 R_oracle 的 single-RNE 定义？是否接受该发现公开披露？
2. **B1/B2 的归属与采用问题。** B1 = fp64 butterfly → float32 → bf16，和 R_exact 逐位一致；B2 = fp64 butterfly → true single RNE，和 R_oracle 精确一致；二者都未采用（B0 生产保留）。请确认：这两个候选（以及 R_oracle/F02 诊断）在联合稿中的归属是否只作为本资格验证线的验证/研究工件？是否愿意讨论将 single-RNE 修正上游化的路径（非本次发布内容）？
3. **B4-Safe rows=1 更正（继承 v1.5，仍需确认）。** B4-Safe 是另一 runtime 的 BF16-only rows=1/fused 投影实验；锁定 INT8 `block_int8_gemv.cu` 的 `kRowsPerWarp=4`；没有 rows1 符号/env；我们不写 rows1 claim。请确认措辞。
4. **24 GB / WDDM shared。** v1.4 B_p187 c1 达 25,790 MiB torch reserved、Windows shared 5.88 GiB、28.66 GiB committed；157/384 `peak_memory_mb`>24,576 MiB。这不是“纯 24 GB 驻留”。请确认以 WDDM shared 披露为可接受部署故事。
5. **评测器身份与环境隔离（F05 与 F06 已交）。** 最终 v1.5 1536 条 ASR repeat 是 native vLLM 0.36.0+rocm101（不是 0.19.1），sequential max_num_seqs=1，kv cap 2.5e9，sdk prompt，greedy 4096；native 与 fallback 非 transcript-equivalent（text exact 4/384；native better 360 / worse 17 / equal 7）→ 新独立 PER 协议。**F06 已交付：`F06_V16_COMPLETE_NO_EVALUATOR_DEFECT`；`evaluator_engineering_defect_found=false`；`formal_results_rerun_required=false`；8 loops + 4 language-None empties 是 decoder 结果，异常保留，无 rerun。** **F05 已交付：`ASR_BATCH_CAUSAL_EXPERIMENT=PASS`、`ASR_ENVIRONMENT_ISOLATION=PASS`；OMP_NUM_THREADS 单机机制（16 conditions + holdout8 8/8 D_exact）；inner 2/4/8 改变 7/8；B8 不重现 H；A_I8_full NOT_COMPLETED；H↔D UNPROVEN；no remediation。** 请确认联合稿的 native vLLM PER 与 F05/F06 表述。
6. **ASR 配置差异（v1.5 历史）。** v1.3→v1.4 只有 evaluator patch 0011（inner ASR batch 8→1）算与打分相关；31 个音频相同槽位 PER 不同、2 个 winner flip 的归因属配置差异 + greedy near-tie。是否同意公开披露并声明两个 ledger 不可混用？F05 已交付（两门 PASS；OMP single-machine 机制；B8 不重现 H；H↔D UNPROVEN；no remediation）；F06 审计未发现 evaluator engineering defect。
7. **Q3O 取消。** 用户因显存不足取消全部 Q3O 工作（CANCELLED_BY_USER；0/384；证据归档；不补零；不再进行）。是否接受联合稿按四指标结果公开披露该取消与容量证据（39.38 GiB streamed experts vs 23.47 GiB RAM）？
8. **标题与 “near-real-time”。** v1.5 以离线加权 RTF 0.93815195（1.066× 实时）支持 “near-real-time”；v1.6 F10 重建的加权 RTF 相同 0.938151952953704；正文写明不是 streaming / TTFA / 全双工。请确认 “Bringing Near-Real-Time Music Generation to AMD Radeon…” 与 “not an AMD-endorsed publication” 的最终文档状态是否接受。
9. **官方 demo 标签。** 链接到 https://yiakwy-xpu-ml-framework-team.github.io/AMD-sglang-yue2/ 时标注 “YuE2 authors official demo (not an RX 7900 XTX measurement from this run)” 是否准确？请提供 demo 的模型/版本/硬件说明。
10. **许可与引用。** YuE2-3B、YuE2-Vae-legacy、INT8 H128 delta 按本地模型卡为 CC BY-NC 4.0（非商用）；SGLang 与 Flash Float 是 Apache-2.0；本仓库代码 MIT；Qwen3-ASR-1.7B apache-2.0；Qwen3-Omni-30B-A3B-Instruct card 为 other/apache-2.0，以各自 model card 为准。请确认署名/引用/许可 wording 需如何放；引用 YuE2 论文 arXiv:2609.33757、模型仓库与 WildSongBench/evaluator。
11. **v1.6 新增发现的公开披露。** 是否接受把 “R_exact 的 double-rounding 缺陷、B1 oracle FAIL、B2 未采用、B0 保留、无 blanket numerical PASS、tie correction、F10 189/110/55 修复” 全部作为工程评审的负面/机制结果公开？
12. **F04 VAE 结果如何表述？** F04 把 v1.5 的不完整配对补齐为 24 prompts / 48 real latents / 96 arms：51/51 数值阈值 PASS；但 V0↔V1 PCM24 0/51，native 1/24 winner flip（prompt 12；V0-c1 新 4/4 truncation B_p012_c1），fallback 6/24 flips；V0 two-process 17/51。`VAE_NUMERICAL_QUALIFICATION=NOT_CLEAN`。请确认联合稿是否接受 “numerics PASS but PCM24 rule not cleanly satisfied → NOT_CLEAN” 的如实表述，以及是否认可 V1 FAST 的既定 identity。
13. **F06 异常审计如何表述？** `F06_V16_COMPLETE_NO_EVALUATOR_DEFECT`；`evaluator_engineering_defect_found=false`；`formal_results_rerun_required=false`；12 anomaly slots = 8 个 deterministic greedy repetition loops + 4 个 4-token language-None 空回答；输入 384/384、E0 48/48；异常保留在 frozen native PER，无 rerun；cap 8192/contextfill 不修；seg30/forced language/repetition stop 是 exploratory 新 evaluator design，未采用。请确认可公开披露该结论与局限。
14. **F05 ASR 结果如何表述？** 两门 PASS（`ASR_BATCH_CAUSAL_EXPERIMENT`、`ASR_ENVIRONMENT_ISOLATION`）；OMP_NUM_THREADS 单机机制（16 conditions；holdout8 8/8 D_exact）；inner 2/4/8 改变 7/8 focus8；B8 不重现 H（0/8）；A_I1_full 50/50 D_exact；A_I8_full NOT_COMPLETED（timeout）；A8 v1 OOM 无 claim；A8 robust v2 仅 exploratory（D_exact 4/50；anomaly31 h_triple 4/31）；H↔D cause UNPROVEN；no remediation；31 PER differences 仍在。请确认可公开披露该结论与局限。
15. **F07 R/B 消融如何表述？** `R_B_PERFORMANCE_ABLATION=PASS`；76 pairs / 152 rows；fixed 1024/2048/4096 clear；natural 1.0784× CI [0.9403,1.1999] includes 1.0 → no clear speedup；overall 1.1164×；replay 1.2115×；quant sub-stage 6.6567×、GEMV 1.0271×；`INT8_PRODUCTION_PERFORMANCE=PASS_WITH_SCOPE` 已被 FINAL_ACCEPTANCE 接受；0 design deviations/exclusions；5 incidents 记录；no production change。请确认可公开披露该结论与局限。

## 4. 已完成的最终状态 / 审计注记（终稿回答）

- **F04 VAE：** **已交付**（`V16_F04_VAE_REPORT.md`）：`VAE_COMPLETE_PAIRING=PASS`；`VAE_NUMERICS=PASS`；`VAE_REPEATABILITY=PASS_WITH_DEVIATION`（V0 2-process 17/51）；`VAE_WINNER_STABILITY=NOT_CLEAN`（native 1/24 flip prompt 12；fallback 6/24）；`VAE_NUMERICAL_QUALIFICATION=NOT_CLEAN`（PCM24 0/51 + new anomaly/winner flip）。未采用生产变更；不是全 384 质量表。
- **F05 ASR：** **已交付**（`V16_F05_ASR_REPORT.md`）：`ASR_BATCH_CAUSAL_EXPERIMENT=PASS`；`ASR_ENVIRONMENT_ISOLATION=PASS`；OMP_NUM_THREADS 单机机制（16 conditions；holdout8 8/8 D_exact）；inner 2/4/8 改变 7/8 focus8；B8 不重现 H（0/8）；A_I8_full NOT_COMPLETED（timeout）+ OOM v1 无 claim；A8 robust exploratory（D_exact 4/50；anomaly31 h_triple 4/31）；H↔D UNPROVEN；no remediation；31 PER differences 仍在。
- **F06 native anomaly：** **已交付**（`V16_F06_NATIVE_REPORT.md`）：`NATIVE_PER_ANOMALY_AUDIT = F06_V16_COMPLETE_NO_EVALUATOR_DEFECT`；`evaluator_engineering_defect_found=false`；`formal_results_rerun_required=false`；12 anomaly slots（8 截断 + 4 空）保留、未改记录、无 rerun；sensitivity 为 exploratory 新 evaluator 设计、未采用。
- **F07 R/B ablation：** **已交付**（`V16_F07_ABLATION_REPORT.md`）：`R_B_PERFORMANCE_ABLATION=PASS`；76 pairs / 152 rows；152/152 dispatch；8/8 replay；48,888 timed steps；fixed 1024/2048/4096 clear，natural CI includes 1.0 → no clear speedup；overall 1.1164×；replay 1.2115×；`INT8_PRODUCTION_PERFORMANCE=PASS_WITH_SCOPE` 已被 FINAL_ACCEPTANCE 接受；0 design deviations/exclusions；5 incidents 记录；no production change。
- **F09 / F11 / F12：** **已全部完成。** `FINAL_ACCEPTANCE.json`（23 门、counts、六项 final judgements、claim audit、12/12 图）与 `REMOTE_VERIFICATION.json` 已记录；`BLOG_CLAIMS_AUDITED=PASS`、`GITHUB_PUBLISHED=PASS`、`REMOTE_VERIFIED=PASS`；content anchor `f3e53b90f7a5350ce46adf1db0200e234e84d93b`、PR #58、manifest entries 1395。
- **环境：** `ENVIRONMENT_IDENTITY=PASS` 为 FINAL_ACCEPTANCE 最终门；basis 是继承 v1.5 8/8；`ENVIRONMENT_LOCK.json` 未做 v1.6 fresh 8/8。
- **最终状态已刷新：** `FINAL_ACCEPTANCE.json`（snapshot 2026-12-27T21:22:42Z）、`MISSION_STATUS.json` v3（provisional:false）与 `SCOREBOARD.md` 均为 final；最终门计数 17 PASS / 2 PASS_WITH_SCOPE / 1 PASS_WITH_DEVIATION / 1 FAIL_UNRESOLVED_REFERENCE_INCONSISTENCY / 1 NOT_CLEAN / 1 F06_V16_COMPLETE_NO_EVALUATOR_DEFECT 已进 gate JSON。

## 5. 现在可以写 / 不能写的边界（供作者与 AMD 审阅）

- **可写（带 V16 claim + scope）：** B0 生产、无新生成；B1 executed + 与 R_exact 逐位一致；R_oracle 的独立验证与 double-rounding 发现；B2 oracle-exact 但不采用；step-27 机制、tie correction、repeatability、3 条独立轨迹 R-vs-B1；F08 warmup-excluded counts；F10 修复与 RTF；**F04 VAE 已交（24 prompts/48 latents；VAE_COMPLETE_PAIRING PASS、VAE_NUMERICS PASS、VAE_REPEATABILITY PASS_WITH_DEVIATION、VAE_WINNER_STABILITY NOT_CLEAN、VAE_NUMERICAL_QUALIFICATION NOT_CLEAN）**；**F06 已交（`F06_V16_COMPLETE_NO_EVALUATOR_DEFECT`；8 loops + 4 empty；无 evaluator defect、无 rerun；异常保留）**；**F05 已交（两门 PASS；OMP 单机机制；inner batch 因果；B8 不重现 H；A_I8_full NOT_COMPLETED；H↔D UNPROVEN；no remediation）**；**F07 已交（`R_B_PERFORMANCE_ABLATION=PASS`；fixed 1024/2048/4096 clear；natural CI includes 1.0；overall 1.1164×；replay 1.2115×；`INT8_PRODUCTION_PERFORMANCE=PASS_WITH_SCOPE` 已被 FINAL_ACCEPTANCE 接受）**；四指标基线（明确 “inherited v1.5 native-PER dataset, re-verified in v1.6”）；Q3O 取消。
- **不能写：** 任何 blanket “numerics PASS/lossless/non-inferior”；B1/B2 已采用/已生产；B1 通过 oracle；B0 通过 forced replay；把 step-27 归因 fp32 butterfly；0.961738/step210 当 strict；19/43,701 当 formal graph；3.84% 当 audio 分率；14.83× 当 independent decoder（v1.6 用 14.60×）；cohort 变化当加速；native=fallback；vLLM 0.19.1；五指标/1920/960/Q3O 数字；all 384 EOS/EOS；纯 24GB；WMMA；AMD/作者背书；**F04 “VAE clean PASS/bit-identical/winner stable”**；**F04 当全 384 质量表**；**F06 “evaluator defect / 已修复 / 已排除异常 / F06 普通 PASS”**；把 F06 sensitivity 当正式 PER；**F05 “ASR 已修复 / batch8 重现 H / OMP 解释 H / A_I8_full 已完成 / 把 A8 exploratory 当 confirmatory”**；**F07 “所有场景加速 / natural 明显加速 / quant 6.66× 是整机加速 / token-matched 是全部 / 改了生产”**；任何与 FINAL_ACCEPTANCE / `REMOTE_VERIFICATION.json` 不一致的 F09/F12 数字。

## 6. 开放问题（可直接回到本文件）

- Q1：在 H128 的发布版规格中，activation quantization 的 bf16 rounding 是否明确是 “one RNE bf16 round” 而不是 float64→float32→bfloat16 的 double round？如果是，R_exact 是验证线实现 bug；如果不是，是否应把 R_oracle 的 single-RNE 作为我们的合同或改写？
- Q2：`yiakwy-xpu-team` 模型发布与 `yiakwy-xpu-ml-framework-team` fork 是否同一团队？联合稿署名（个人/团队/组织）希望如何？
- Q3：作者是否有官方 RTF / quality baseline 可引用（标明 not our measurement），而不用我们编造对照？
- Q4：是否允许引用 W7900D v1.3 的旧结果只作 “前一轮交叉平台 context”？
- Q5：官方 demo 的生成硬件/模型版本/采样设置是否有公开说明，是否可作 prior author demo 并明确不是本机测量？
- Q6：是否建议把 single-RNE 修正、融合量化路径、24GB 池控制或 WSL2 适配整理为上游 patch；由谁提交？
- Q7：作者是否愿意公开 review 本文件与 `BLOG_CLAIMS.md` 的 claim 表（含失败/未决条目）后再决定联合稿发布层级？
- Q8：F04 的 24-prompt 配对验证（24/48/96；numeric PASS but PCM24 0/51 and a new native winner flip → NOT_CLEAN）是否可作为 v1.5 配对缺口的 v1.6 结论接受，或需在全 384 上重新配对/重跑？
- Q9：F06 的 `F06_V16_COMPLETE_NO_EVALUATOR_DEFECT` 结论（8 greedy loops + 4 language-None empties；无 evaluator engineering defect；no 384×4 rerun；sensitivity exploratory 未采用）是否接受为 v1.6 最终 native 异常审计表述？
- Q10：F05 的 `ASR_BATCH_CAUSAL_EXPERIMENT=PASS`、`ASR_ENVIRONMENT_ISOLATION=PASS` 结论（OMP_NUM_THREADS 单机机制；inner batch 因果但 B8 不重现 H；A_I8_full NOT_COMPLETED；A8 robust exploratory；H↔D UNPROVEN；no remediation）是否接受为 v1.6 ASR 诊断表述？
- Q11：F07 的 `R_B_PERFORMANCE_ABLATION=PASS` 结论（76 pairs/152 rows；fixed 1024/2048/4096 clear，natural CI includes 1.0；overall 1.1164×；replay 1.2115×；quant sub-stage 6.6567×；`INT8_PRODUCTION_PERFORMANCE=PASS_WITH_SCOPE` 已被 FINAL_ACCEPTANCE 接受）是否接受为 v1.6 R/B 性能消融的表述？

## 7. 反映与联系

请在具体 evidence 文件/claim ID 上留审阅意见。任何修改都会生成新快照并重算哈希；不静默改数字。**本文件是 FINAL 审阅文档，不构成 AMD 或作者的认可；F09/F12 已完成，FINAL_ACCEPTANCE.json 为最终验收。**
