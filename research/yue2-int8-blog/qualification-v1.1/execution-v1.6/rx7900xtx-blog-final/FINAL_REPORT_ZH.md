# FINAL_REPORT_ZH — YuE2 INT8 H128 v1.6 综合报告（FINAL / FROZEN；F04–F07 已集成；F09/F12 已完成）

> **联合评测更新**　[RX 7900 XTX 生成与 8060S 评分的五项结果](../blog-review/README.md)已覆盖 384 个候选和 192 个选优。下文的四项范围与 Q3O 取消状态仅指 RX 单机任务。
> The [joint review](../blog-review/README.md) adds Windows-native R3 Q3O scores. The original RX-only acceptance decisions below remain unchanged.

> [公开复核说明](PUBLIC_REVIEW_ZH.md) · [中文工程稿](BLOG_DRAFT_ZH.md) · [当前验收](FINAL_ACCEPTANCE.json) · [复验回执](REMOTE_VERIFICATION.json)
> The 2026-12-27 freeze describes the GPU experiment. Public file hashes and CPU verification are versioned separately. Use the linked review for scope and read-only commands.

**状态：FINAL / FROZEN（2026-12-27T21:50:00Z）— F04（11:23Z）、F05（verdicts 15:50Z）、F06（11:28Z）、F07（21:10Z）已集成；`FINAL_ACCEPTANCE.json`（snapshot 2026-12-27T21:22:42Z）是权威 23 门最终验收，17 PASS / 2 PASS_WITH_SCOPE / 1 PASS_WITH_DEVIATION / 1 FAIL_UNRESOLVED_REFERENCE_INCONSISTENCY / 1 NOT_CLEAN / 1 F06_V16_COMPLETE_NO_EVALUATOR_DEFECT；不是 AMD 或作者背书。**

- **Campaign：** `YUE2-INT8-1.6-RX7900XTX-BLOG-FINAL`
- **Branch / base：** `validation/yue2-int8-v16-blog-final` / `452b5c3ce5d098576ff98f460c84f54272be03f5`（PR #57 head）
- **Evidence root（F）：** `/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final`
- **历史只读：** E = `execution-v1.5/rx7900xtx-final-qualification`；D = `execution-v1.4/rx7900xtx-wsl2-int8-only`
- **最终冻结 / anchor：** 2026-12-27T21:50:00Z；F04 11:23:23Z、F06 11:28:14Z、F05 verdicts 15:50:00Z、F07 report 21:11:17Z / verdict 21:10:35Z。**门来源：** `F/FINAL_ACCEPTANCE.json`（snapshot_utc 2026-12-27T21:22:42Z）；与 `MISSION_STATUS.json` v3、`SCOREBOARD.md` 一致。**Content anchor：** `f3e53b90f7a5350ce46adf1db0200e234e84d93b` · **PR：** https://github.com/AIwork4me/YuE2-ROCm-Research/pull/58 · **manifest entries：** 1395。
- **Claim ledger：** `BLOG_CLAIMS.md`（106 active claims，13 families；V16-* claim ID）。**审计/不一致记录：** `analysis/f11_v16/drafts/v16_pending_inputs.md`（全部历史 placeholder 已关闭；最终 anchor 与记录见 §5）。

> **阅读规则：** 本稿使用已交付并集成报告的 v1.6 证据（F01/F02/F03/F04/F05/F06/F07/F08/F10）与继承的 v1.5 native-PER 基线。**F04 §3.6、F06 §3.7、F05 §3.8、F07 §3.9 均已交付并集成；F09/F12 已完成并冻结：`FINAL_ACCEPTANCE.json`、`REMOTE_VERIFICATION.json`、`BLOG_CLAIMS_AUDITED=PASS`、`GITHUB_PUBLISHED=PASS`、`REMOTE_VERIFIED=PASS`（见 §5–§6）。** 不再有任何占位符；旧 v1.5 数值仅作历史，不得用作 v1.6 claim。

## 0. 一页裁决

- **生产保持 B0，没有新 384 全量生成。** B1/B2 均未采用；六个核心 F 基线 ledger 与 v1.5 E 字节相同（`V16-SCOPE-03`），`selected_v16_final` 由当前候选表派生并等于 `selected_v15_native`（`V16-F10-03`）。`INT8_NUMERICAL_QUALIFICATION=NO_GO` 是 FINAL_ACCEPTANCE 最终 judgement。
- **B1 确实在 RX 7900 XTX 上编译、加载、派发并完成全 replay。** 设备侧计数器精确：9,434 个 graph step 中 quant blocks 24,000,096 = 2,544×9,434；quant launches 1,028,306 = 109×9,434；GEMV blocks 317,586,176；GEMV launches 1,556,610 = 165×9,434（`V16-F01-02`）。B1 与 R_exact **逐位一致**：2310 capture 0/6,164,480 code 差；9,435 步 forced replay top1 1.0、relL2 0.0、max abs 0（`V16-F01-04`）。
- **独立数学参考 R_oracle 暴露了 R_exact 的 double-rounding 缺陷。** torch `float64→float32→bfloat16` 先在 float32 落到中点再 RNE；在 2310 capture 上 64 个 rotated 值差 → **25 个 code 差 / 10 blocks / 10 calls**，scale max rel **5.3476e-3**、dequant rel L2 **7.6851e-4**；B0 与 B1 都一样（`V16-F01-06`）。extended 24,657,920 codes 上 143 个 code 差（`V16-F01-07`）。**阈值未改；没有 blanket INT8 numerical PASS。**
- **1/24,657,920 残差已定位并被 B1 消除。** B_p031_c0、step 3、layer 13 `13.down`、K=6144、block-in-call 8、channel 126：R_exact code 70 → B0 code 71；B1/R_oracle code 70；`R_exact vs B1 = 0/24,657,920`（`V16-F01-08`）。
- **B2 对 R_oracle 精确但对 R_exact 失败，不采用。** 0/6,164,480、126/126 matrix；但 vs R_exact 25 code 差、scale 0.005319、dequant 7.685e-4，forced replay vs R_exact top1 0.973079 / relL2 max 0.061319（`V16-F03-01..04`）。
- **F02：** 首个非零 logit 差在 step 27，根因是 layer-26 `down_proj` block 24 ch 11 的 R_exact double-rounding，**不是 fp32 butterfly**（oracle 与 B0 一致）；因果替换恢复 rows 0..33；tie 修正后 strict top1 = **0.977424**（213/9,435），首个 strict top1 不一致在 **step 728**（旧 0.961738 / step 210 是 top_rows tie 排序 artefact）；R/B0/B1 repeat 全部逐位一致；3 条独立轨迹 29,245 步 R-vs-B1 逐位一致（`V16-F02-01..06`）。
- **F10：** 修复 189 个错 fallback PER cells（96 c0 + 93 c1；3 个真 PER tie 解释为何不是 192）；55 个 flip 不变；**110 个 selected-slot identifiers** = 55 out + 55 in（对称差；交集 137，并集 247）；RTF 重建，all-384 weighted **0.938151952953704**；selected_v15_native **0.927402193887**（P50 0.904756，P95 1.061447，RTF<1 164/192）；独立 CPU validator **100 checks / 0 errors**、**27/27 tests**（`V16-F10-01..07`）。
- **F08：** warmup 剔除后 **18 requests、42,547 AR replays（9,687 abc + 50 transition + 32,810 semantic）、1,152 NAR replays**；含 warmup 的 19 / 43,701 / 1,216 只能标注为含 warmup（`V16-F08-01`）；证据为 hook 级，不是硬件计数器。
- **F04 VAE 已交（24 prompts / 48 real latents / 96 arms；不是全 384）：** `VAE_COMPLETE_PAIRING=PASS`；`VAE_NUMERICS=PASS`（51/51；worst max_abs 1.908e-4、NRMSE 3.502e-6、SNR 109.11 dB）；`VAE_REPEATABILITY=PASS_WITH_DEVIATION`（V1 51/51 两进程×5；**V0 两进程仅 17/51**，34/51 单进程偏差）；`VAE_WINNER_STABILITY=NOT_CLEAN`（native 1/24 flip = prompt 12；fallback 6/24）；`VAE_NUMERICAL_QUALIFICATION=NOT_CLEAN`（numeric PASS 但 **PCM24 0/51** + new anomaly/winner flip → `pcm24_rule` no-winner-flip 未干净满足）。Timing **14.60×**（V0 1644.677 s → V1 112.619 s over 48 real latents；旧 14.83× 是 v1.5 11-input 样本）。`V16-F04-01..12`
- **F06 native 异常审计已交；`F06_V16_COMPLETE_NO_EVALUATOR_DEFECT`，`evaluator_engineering_defect_found=false`，`formal_results_rerun_required=false`：** 12 个异常槽 = **8 个 4/4 截断**（deterministic greedy 重复循环）+ **4 个空输出**（4-token `language None<asr_text>`，非静音）；selected = 2 截断（B_p103_c0、B_p139_c1）+ 1 空（B_p120_c0）。输入完整性 384/384 PASS；E0 frozen 重放 48/48 字段一致；context 检查无越界。**无 evaluator engineering defect；冻结 v1.5 native PER 记录保持不变；不需要 384×4 rerun。** 更大 cap 不修（8/8 仍 length；micro 2.573→4.944→7.068）；seg30、forced-language、repetition-stop 等只是 exploratory 新 evaluator 设计，未采用。`V16-F06-01..14`
- **F05 ASR 已交：`ASR_BATCH_CAUSAL_EXPERIMENT=PASS`、`ASR_ENVIRONMENT_ISOLATION=PASS`。** `OMP_NUM_THREADS` 单变量机制：E0 59.0211% → E_OMP8 51.2476% D_exact，独立 holdout8 **8/8 D_exact**（288.2 s）；16 个 fresh-process 条件中 5/16 D_exact，其他 env 变量无影响；mechanism 为 CPU STFT log-mel 1e-7 级差。**inner batch 是真实因果 knob**：inner 2/4/8 各改变 7/8 focus8 槽（near-tie 0–0.5 margin），但 **B8 不重现 H**（h_metric 0/8；h_triple 0/8），outer size 不独立（OUTER1_INNER8==B1）；**A_I1_full 50/50 D_exact**；**A_I8_full NOT_COMPLETED（timeout 无 claim）**，OOM v1 无 claim；length-ordered robust v2 是 EXPLORATORY（D_exact 4/50，anomaly31 h_triple 4/31，不重现 H）；**历史 W7900D H↔D cause UNPROVEN；no remediation；31 PER differences 仍在。** `V16-F05-01..16`
- **F07 已交：`R_B_PERFORMANCE_ABLATION=PASS`（76 pairs / 152 rows；152/152 dispatch；8/8 replay；48,888 timed steps）。** fixed_1024 **1.1632×** [1.1305,1.1807]、fixed_2048 **1.1817×** [1.1608,1.2225]、fixed_4096 **1.2006×** [1.1259,1.3238] 均 clear；**natural 1.0784× [0.9403,1.1999] includes 1.0 → no clear speedup**；overall stratified **1.1164×** [1.0190,1.1967]；fixed-trajectory replay **1.2115×** [1.2015,1.2268]（8/8 valid；48,888 steps；quant sub-stage 6.6567×；GEMV 1.0271×）。**`INT8_PRODUCTION_PERFORMANCE=PASS_WITH_SCOPE`** 已被 FINAL_ACCEPTANCE 接受（不是 plain PASS）。`V16-F07-01..16`
- **质量仍是继承的 v1.5 native-PER 四指标数据（未重生成）：** all-384 micro PER **17.755349%**（55,081/310,222）、SongBench 6.709830、MuQ-MuLan 0.501164、AllMusicCaps 0.405755；selected-192 micro PER **8.410751%**（13,046/155,111）、6.720979、0.503760、0.409897（`V16-WSB-01/02`）。**Q3O = 0/384 `CANCELLED_BY_USER`；只有四指标，没有五指标 WildSongBench。**
- **最终门快照（23 门；权威：FINAL_ACCEPTANCE.json）：** **17 PASS / 2 PASS_WITH_SCOPE / 1 PASS_WITH_DEVIATION / 1 FAIL_UNRESOLVED_REFERENCE_INCONSISTENCY / 1 NOT_CLEAN / 1 F06_V16_COMPLETE_NO_EVALUATOR_DEFECT**。`BLOG_CLAIMS_AUDITED=PASS`、`GITHUB_PUBLISHED=PASS`、`REMOTE_VERIFIED=PASS`；`INT8_PRODUCTION_PERFORMANCE=PASS_WITH_SCOPE` 已接受；没有 IN_PROGRESS 或 PENDING。`MISSION_STATUS.json` v3（as_of 21:22:42Z，provisional:false）与 `SCOREBOARD.md` 一致。
- **F09/F12 已完成：** FINAL_ACCEPTANCE.json（23 门、六项 judgement）、claim audit（BLOG_CLAIMS_AUDITED=PASS）、final commit/manifest/remote verification（GITHUB_PUBLISHED=PASS；REMOTE_VERIFIED=PASS）均见 §5 的最终 anchor 与发布记录。

## 1. 范围、阈值与不变量

- **四指标范围：** 只含 **PER、SongBench、MuQ-MuLan、AllMusicCaps**；candidate 分母 384×4 = **1536**，selected 192×4 = **768**。**不是五指标 WildSongBench**；不得写 1920/960 或任何 Q3O 数字（`V16-SCOPE-01`）。
- **VAE 验证范围：** F04 的 V0/V1 配对验证是 **24 prompts / 48 real latents / 96 arms**（+3 boundary inputs）；**不是全 384 的新质量表**；正式 384 四指标基线仍是继承的 v1.5 native-PER 数据；F04 未采用任何生产变更。
- **F06 范围：** F06 是对 frozen 1536-row native ASR 记录中 12 个异常槽的审计 + exploratory 敏感性；**不是新 evaluator、不是正式重跑、不改 384 四指标表**；异常仍保留。
- **F05 范围：** F05 是 single-machine ASR 因果诊断（16 conditions + focus8 batch matrix + 50-slot formal anomaly set），**不是 384×4 全量重评、不是 remediation**；31 个 cross-platform PER differences 仍在。
- **F07 范围：** F07 是 R_legacy vs B（B0 production fused quant）的预注册 performance ablation（76 pairs / 152 rows; 4 groups + fixed-trajectory replay；single host），**不是新 384 生成、不是 BF16 对照、不是 R_exact 计时**；natural 组 CI includes 1.0，不能写 blanket speedup。
- **Q3O：** 0/384，`CANCELLED_BY_USER`，`in_scope=false`；用户因显存不足取消，证据归档、不补零、不再进行 Q3O 工作（`V16-SCOPE-07`）。
- **固定不变量：** 无同机 BF16 arm、无新 listening study、无新 demo、WDDM shared 不算 dedicated VRAM（`V16-SCOPE-06`）。
- **阈值未改：** `kernel_tolerance.json` sha256 `c5624b49…`、`vae_tolerance.json` sha256 `87a29db3…` 逐字继承；任何阈值改动都会使比较失效（`V16-SCOPE-05`）。
- **参考语义（必须分别引用）：** R_legacy = v1.4 作者 Python bf16 matmul 路径（仅报告）；R_exact = v1.5 “corrected” 的**实际实现**（fp64 matmul → torch `.to(bfloat16)`，实际经 float32 double rounding）；R_oracle = F01 独立精确整数 Sylvester–Hadamard + true single RNE；B0 = 生产 fp32 butterfly；B1 = fp64 butterfly → float32 → bf16（与 R_exact 实现一致）；B2 = fp64 butterfly → 从 float64 true single RNE（与 R_oracle 一致）。
- **表述纪律：** tolerance PASS 不等于 lossless；通过修正参考不代表原 FAIL 被抹掉；B1 对 R_exact 逐位一致不等于对 R_oracle 通过；`INT8_FORCED_REPLAY=PASS_WITH_SCOPE` 仅指 R_exact-vs-B1（非生产候选），B0 生产对 R_exact 仍是 FAIL。

## 2. 环境与基线

- **设备 / 主机：** AMD Radeon RX 7900 XTX，gfx1100，48 CU，25,728,102,400 B（23.96 GiB）VRAM；Windows 11 Pro + WSL2 Ubuntu 24.04.3；13th Gen Intel Core i7-13700K；WSL RAM 23.0 GiB + 16 GiB swap；`/dev/dxg` only、无 `/dev/kfd`（`V16-ENV-01`；`HARDWARE_SNAPSHOT.json`）。
- **运行时：** ROCm 10.1.0，HIP 7.16.26385，torch 2.14.0+rocm10.1.0，torchaudio 2.11.0.3+rocm10.1.0，Triton 3.8.0+git669b31ac.rocm10.1.0，Python 3.12.3；native vLLM 0.36.0+rocm101（Python 3.14）（`V16-ENV-02`；`ENVIRONMENT_LOCK.json`）。
- **环境 identity 的边界：** `ENVIRONMENT_IDENTITY=PASS` 为 FINAL_ACCEPTANCE 最终门（basis 继承 v1.5 8/8）；`ENVIRONMENT_LOCK.json` 自述是 identity record、**不是 v1.6 fresh 8/8 recheck**，v1.5 8/8 复验为继承（`V16-ENV-02`）。不得写成 v1.6 重新跑了 8/8。
- **基线身份：** F 的六个核心 v1.5 ledger 与 E 字节相同（`candidate_scores_B.csv` 58b7a00c…、`generation_runs_B.jsonl` 5d2bfb54…、`selected_192_B.csv` 4a45a029…、`asr_repeats_native_B.jsonl` 51c00f91…、`metric_results_B.jsonl` f466504b…、`WSB_STATISTICS.json` 55cfa468…）；无新 384 生成（`V16-SCOPE-03`）。F00 冻结基线 470 tracked files（`RECOVERY_CHECKPOINT.json`）；`BASELINE_INTEGRITY=PASS` 为 FINAL_ACCEPTANCE 最终门。

## 3. 已完成的 v1.6 证据

### 3.1 F01 — B1 真执行、R_oracle、参考缺陷与残差

**B1 构建与执行（`V16-F01-01..03`）**：clean extension source `f4036ff9…`、`.so` `6f0f6a47…`、device code `bfa419f8…`；audit build source `72145cf4…`、`.so` `a0eb519f…`、device code `d6effd9f…`；B0 extension 从 `/proc/self/maps` 消失，B1 已加载；未 monkeypatch。静态 gfx1100 ISA 每个 GEMV kernel 16 条 `v_dot4_i32_i8`（静态，不是动态计数；不是 WMMA）。设备侧审计计数器（prefill 后 9,434 graph steps）：**quant blocks 24,000,096 = 2,544×9,434；quant launches 1,028,306 = 109×9,434；GEMV blocks 317,586,176；GEMV launches 1,556,610 = 165×9,434**，与程序推导完全一致。

**2310-call capture（6,164,480 codes / 48,160 blocks）核心比较：**

| 比较 | code mismatch | agreement | max diff | scale rel max | dequant rel L2 max | 冻结 activation 阈值 |
|---|---:|---:|---:|---:|---:|---|
| R_exact vs B1 | 0 | 1.0 | 0 | 0 | 0 | 4/4 PASS |
| R_oracle vs B1 | 25 | 0.999995944508 | 1 | 5.347590985e-3 | 7.68508e-4 | scale FAIL / dequant FAIL |
| R_oracle vs B0 | 25 | 0.999995944508 | 1 | 5.347590985e-3 | 7.68508e-4 | scale FAIL / dequant FAIL |
| R_oracle vs R_exact | 25 | 0.999995944508 | 1 | 5.347590985e-3 | 7.68508e-4 | scale FAIL / dequant FAIL |
| R_legacy vs B0 | 668 | 0.999891637251 | 1 | 1.05871e-7 | 1.51846e-3 | 原 FAIL 保留（dequant） |

此外：165/165 模块、每模块前 16 行同量化输入 GEMV 对 blockwise 参考 exact agreement 1.0、rel L2 0.0；126-case 合成矩阵（403,968 codes / 3,156 blocks）B1 对 R_exact 全部 0 差、638 exact ties 0 RNE 违规。`V16-F01-04`。

**extended 4-request capture（9,240 calls / 24,657,920 codes / 192,640 blocks）：** B_p031_c0、B_p022_c0、B_p120_c0、B_p101_c0；R_exact vs B1 = **0**；R_exact vs B0 = **1**（定位见下）；R_oracle vs R_exact **143**、vs B0 **144**、vs B1 **143**；R_legacy vs B0 3096。R_oracle-vs-exact 143 差：310 rotated values、3 scale blocks、72 code blocks、scale max rel **7.51879e-3**、dequant rel L2 max **2.21836e-3**（worst seq 5530, B_p120_c0 14.o）。`V16-F01-07`。

**1/24,657,920 残差：** `B_p031_c0`（zh_short）、step 3（abc）、seq 577、layer 13、module `13.down`、K=6144、block-in-call 8（global block 12024）、channel 126、flat 1150（global 1539198）；R_exact code 70，B0 code 71，B1/R_oracle code 70；scale 三边相同 0.0018992987461388111。exact Hadamard `147639492343/1099511627776 = 0.1342773360584033` 比 bf16 midpoint 0.13427734375 低 7.6915967e-9；R_exact/oracle → 0.1337890625（code 70），B0 fp32 butterfly 恰好落在 midpoint → ties-to-even → 0.134765625（code 71）。B1 消除该残差：**R_exact vs B1 = 0/24,657,920**。即时 GEMV 传播：199/2048 outputs 差（max abs 3.042e-4、rel L2 1.684e-4）。`V16-F01-08`。

**R_oracle 的独立验证（`V16-F01-05`）：** exact integer Sylvester–Hadamard（hcoeff=181/2048）、exact dyadic 值、true single RNE、correctly-rounded fp32 scale；float64 Hadamard 与 exact rational sum 在 6,164,480/6,164,480 values 一致；bf16 decode 100% 一致；18,210 个 exact float32 half-ties 0 RNE 违规；651 个 legacy reciprocal-scale 反事实 mismatch 精确复现。

**为什么没有 blanket PASS（`V16-F01-10`）：** 阈值未改；B0/B1 对 R_oracle 在 scale 与 dequant 上 FAIL；B2 对 R_exact 与 forced replay FAIL；**没有候选同时通过两套参考语义**。最终门 `INT8_ACTIVATION_NUMERICS = FAIL_UNRESOLVED_REFERENCE_INCONSISTENCY`。

### 3.2 F02 — step-27 首差、tie 修正、重复性、独立轨迹

- **首个非零 logit 差在 step 27：** layer-26 `down_proj`（K=6144）quant call 2938（step 27, ord 104），block 24、channel 11 amax：R_exact/B1 **2.28125** vs B0/R_oracle **2.265625**；scale `0.01796259917318821 → 0.017839567735791206`（0.6897%）；该 block **53/128 codes** 变。exact Hadamard sum `−2.2734374160063453`，比 midpoint −2.2734375 高 8.4e-8；R_exact 先经 float32 落中点→RNE 取 −2.28125；B0 fp32 butterfly pre-bf16 为 −2.273437261581421 → −2.265625。**不是 fp32 butterfly 的错**；该 call 上 R_oracle 与 B0 0/6144 差，与 R/B1 差 53 codes + 1 scale。`V16-F02-01`。
- **因果替换：** 仅把 B0 在 step 27 `26.down` 的 quant 结果换成 R_exact 的 (codes, scale)，logits 行 0..33 与 primary R_exact **逐位相同**；step 34 出现第二个独立 trigger。两个 intervention 作业在成功注入并写完 logits 后，因后处理 chunk-slice bug exit 1；数字从完整 logits 离线恢复（`result_recovered.json`），固定版未重跑。`V16-F02-02`。
- **Tie 修正（strict canonical `np.argmax`）：** R_exact vs B0 top1 = **0.9774244833**（213/9,435 mismatch）、首个 strict mismatch **step 728**；legacy `top_rows`/argpartition 的 **0.9617382088**（361/9,435，step 210）是 tie 排序 artefact。105 个 strict mismatch 是等 max 的 tie；tie-aware 0.9885533（仍 <0.99）；top1 max 值相等 5,601/9,435。step 210 两边 strict argmax 均为 91（22.0 与 96750 的 tie）；step 728 R top1=17（20.875，与 23 tie），B0 top1=23。`V16-F02-03`。
- **重复性：** R_exact、B0、B1 各自在独立新进程重放完整 9,435 步，logits array SHA-256 与 primary 相同（R/B1 `603dc0f8…c9d1dc`，B0 `bccde300…31607f`），max abs diff 0，top1 1.0，top5 1.0；step median 差 ≤0.4%。`V16-F02-04`。
- **独立轨迹：** B_p185_c1 3,564 步、B_p042_c0 12,583、B_p090_c0 13,098 — 合计 **29,245 步**，R_exact vs B1 top1 1.0、top5 1.0、relL2 max 0.0、max abs 0.0、无首差；每槽 logits array SHA 相同。**只有 R-vs-B1**；B0 独立 arm 未在该报告内。`V16-F02-05`。
- **已排除：** fp32 butterfly 数值错、attention 数值差、graph-vs-eager 差（0..30 逐位同）、hook/测量扰动、单一平滑累积漂移；确认参考不一致。`V16-F02-06`。

### 3.3 F03 — B2 与生产决定

| 项目 | 结果 |
|---|---|
| B2 vs R_oracle | 0 code diff / 0 scale / 0 dequant / 0 rot_u16 diff（6,164,480 codes, 2,310 calls）；126/126 合成 matrix；4/4 activation thresholds PASS |
| B2 vs R_exact | 25 code mismatch / 10 calls；scale 0.0053191464；dequant 0.0007684970 → FAIL |
| B2 forced replay vs R_exact（9,435 步） | top1 **0.9730789613**，relL2 max **0.0613188970**，first nonzero step 4，first top1 258，254 mismatches；greedy sequence 改变 → FAIL |
| B2 性能 | interleaved K=2048 B0/B1/B2 5.888/5.906/5.815 µs；K=6144 5.950/5.998/5.634 µs；AR step median 0.0192105 vs B1 0.0192085 s — 无回归 |
| 决定 | **NOT ADOPTED；B0 继续生产**；若采用需按 F09 全量 384 重生成与全部四指标 |

`V16-F03-01..04`。未做 B2 独立轨迹/重复性、B2 extended capture、B2 专属 GEMV。

### 3.4 F08 — HIP Graph 独立复算（warmup 口径）

**warmup-excluded 头条：18 requests；42,547 AR replays = 9,687 abc + 50 transition + 32,810 semantic；1,152 NAR velocity replays。** 全部 19 requests 的含 warmup 数：19 / 43,701 AR（9,814 + 53 + 33,834）/ 1,216 NAR——必须标注含 1 个 `f02_warmup`。warmup 自身贡献 AR 1,154（127 + 3 + 1,024）、NAR 64、topk 5、1 capture。`V16-F08-01`。

19/19 逐请求 accounting OK，sum(observed)=sum(expected)=43,701；topk 51/51 `fused_small_k`（19 eager first + 24 capture_warmup + 8 capture_body）；AR captures 8（warmup-excl AR captures 7）、NAR captures 9、recapture 0、eviction 15；cache acquire 8 miss / 9 capture / 21 hit；`ar_path=step_graph` 19/19；0 eager fallback。`V16-F08-02`。**证据为源级 in-worker hook（digest c090b684…, pid 567494），不是硬件计数器、不是 rocprof；无动态 DOT4 计数。** 这是继承 v1.5 instrumented worker、在 v1.6 独立复算的结果；因为生产路径未变（B0 保持），仍适用；若采用任何生产变更须重跑。`V16-F08-03`。

### 3.5 F10 — 指标数据修复、RTF cohort、第二独立 CPU validator

- **189 个错 fallback PER cells 已修复：** v1.5 `winner_changes.csv` 的 `fallback_c0_per` 和 `fallback_c1_per` 都是 winner PER；192 行中 189 行错（96 c0 + 93 c1；3 个真 tie 提示 p015/p118/p120）。384 fallback PER 从 `D/candidate_scores_B.csv`（F 内字节相同副本）重算，384 native PER 从 F `candidate_scores_B.csv` 重算；全部等于源字符串。`V16-F10-01`。p105 fallback c0 **6.354988399071925**、c1 **0.9891724671307038**。
- **55 个 flip 不变；** 55 flip prompt = 55 out + 55 in = **110 selected-slot identifiers**；intersection 137，union 247；`flip_v13_to_native` 79 也不变。`V16-F10-02`。**110 是对称差槽位数，不是 110 次 flip。**
- **RTF 重建：** all-384 weighted **0.938151952953704**、mean 0.921263719、P50 0.910882105、P95 1.106165932、min 0.726559479、max 1.223539562、RTF<1 **308/384**、sum wall 81,364.53792 s、sum audio 86,728.528 s。Selected cohorts：v14-fallback n=192 weighted **0.9312214195494926**、RTF<1 160/192；v15-native n=192 weighted **0.9274021938873768**、P50 0.904756406、P95 1.061446744、RTF<1 164/192；v16-final 同 v15-native（派生，不 hardcode）。`V16-F10-03`。
- **cohort 变化不是速度：** 0.93122142 → 0.92740219 只是 55 个 evaluator-driven flip 造成的组成变化；同一 `client_wall_s`。`V16-F10-04`。
- **RTF 公式：** `audio_seconds = frames/48000`；`rtf = client_wall_s/audio_seconds`；weighted = `sum(client_wall_s)/sum(audio_seconds)`；P50/P95 = numpy linear interpolation (type 7)；RTF<1 用未舍入 rtf；显式三列 cohort flags 取代旧 `selected` 列（共 20 列，行序不变）。`V16-F10-06`。
- **第二独立 CPU validator PASS — 100 checks / 0 errors**；**27/27 回归测试 PASS**（c0 win、c1 win、PER tie、tie-break、fixture recompute）。`V16-F10-05`。

### 3.6 F04 — VAE 完整配对、数值、重复性、timing、winner 稳定性（已交；V16-F04-01..12）

**已交付：** `F/V16_F04_VAE_REPORT.md`（generated 2026-12-27T11:23:23Z；owner f04-vae）— 24 prompts / 48 real latents 的 V0/V1 四臂配对验证（48 real + boundary3 = 51 inputs）。prereg `PREREGISTRATION_V16_F04.json` sha `73fd9446…`、addendum1 `e45f45ba…`、tolerance `87a29db3…`（未改）。**以下 gate 取自 F04 报告 §0 的 verdict（lead 确认）；磁盘上的 `MISSION_STATUS.json` 仍是 05:41:36Z 的 pre-F04 快照（VAE 四门 IN_PROGRESS）。** F04 不是新的 384 全量质量表。

| F04 gate / judgement | verdict | basis |
|---|---|---|
| VAE_COMPLETE_PAIRING | **PASS** | 24/24 prompts → 96/96 arms；每格 n=48：fallback PER 48、native PER 48、SongBench 48、MuQ-MuLan 48、AllMusicCaps 48；原 7 全四臂完成 |
| VAE_NUMERICS | **PASS** | 51/51 inputs 全部 8 项继承阈值 PASS；boundary 1023/1024/1025 pass |
| VAE_REPEATABILITY | **PASS_WITH_DEVIATION** | V1 51/51 两进程×5 steady 逐位相同；V0 两进程仅 17/51（8 anchors + boundary3 + 6-new）；34/51 单进程 unresolved deviation |
| VAE_WINNER_STABILITY | **NOT_CLEAN** | native 1/24 flip（prompt 12，由 V0-c1 新 4/4 trunc B_p012_c1）；fallback 6/24 flips（71,75,103,105,114,149） |
| VAE_NUMERICAL_QUALIFICATION | **NOT_CLEAN** | numeric PASS 但 PCM24 0/51 + new anomaly/winner flip → 继承 `pcm24_rule` 的 no-winner-flip 条款未干净满足 |

**配对与覆盖（V16-F04-01）。** 24 prompts = 原 7 `[5,25,59,105,115,164,185]` + anomaly_extra 10 + representative_extra 7；reporting 分组：history_anomaly **13** / representative **11**；zh 12 / en 12；15 genres；length 8/8/8；PER bands 4/11/9。每 prompt 四臂 V0-c0/V0-c1/V1-c0/V1-c1；每臂两 evaluator（各 4 real ASR repeats）+ 三指标。**96/96 arms complete**。

**数值、边界、identity、PCM24（V16-F04-02..03）。** 51/51 inputs 通过全部 8 项继承阈值（48 real worst：max_abs **1.908e-4** ≤5e-4；NRMSE **3.502e-6** ≤1e-5；SNR **109.11 dB** ≥80；multires_logmag 2.415e-6；peak_rel 1.174e-6；rms_rel 4.647e-9；silence_diff 5.378e-7；clip_diff 0）。Boundary 1023/1024/1025 全 PASS（max_abs 2.424e-5 / 2.296e-5 / 1.356e-5；SNR 113.67 / 113.84 / 115.57 dB）。V1 48/48 interleaved fp32 == v1.4 formal；FLAC/PCM24 0 mismatch；V1 identity check PASS。**但 V0↔V1 非 bit-identical：FP32 0/51、PCM24 0/51；PCM24 mismatch fraction median 0.651（0.457–0.742），max LSB24 1600；boundary PCM24 eq false。** 不得写 “bit-identical / lossless”。

**重复性（V16-F04-04）。** V1：51/51 两独立进程 ×5 steady 逐位相同（start1 51/51、start2 51/51、cross-process 51/51、all-5 51/51）。V0：51/51 ≥5 steady timing、process 内逐位相同（start1 43/43、start2 9/9）；**但只有 17/51 的两进程证据**（8 个 v1.5 anchors + boundary3 + 6-new subset），**34/51 单进程** → unresolved deviation。`VAE_REPEATABILITY=PASS_WITH_DEVIATION`；literal all-input two-process requirement 对 V0 **未满足**。V1 start2 cold-vs-steady 50/51（B_p029_c1）；steady 相等 51/51。

**Timing 与 MIOpen state（V16-F04-05..06）。** 48 real latents 的 steady median 和：V0 **1644.677 s** → V1 **112.619 s** = **14.60×**（paired median 14.59×，range 14.41–15.25×；audio 10,688.7 s）；cold 首调 sum V0 3529.3 s vs V1 156.2 s。同 Legacy VAE、fixed-latent steady-state；**不是 independent decoder，不是整曲加速**；v1.5 11-input 14.83× 已被 v1.6 F04 数据取代为 14.60×。V0 默认 find：user_db 280 records / 446 solver entries → 1,000 records；V1 FAST：0 records；cache 139,264 B vs 86,016 B。**actual per-launch solver names 未 trace**。

**质量（V16-F04-07..10）。** V0−V1 per-candidate PER delta（pp；正 = V0 更差）— native all n=48：mean **+0.11**、median 0、range −1.83..+5.26、绝对 Δ>1pp **4**、>5pp **1**、V0 worse 8；ASR selected text equal **21/48**（27 changed）。fallback all n=48：mean **−4.05**、median 0、range −587.32..+401.05、绝对 Δ>1pp **15**、>5pp **5**、V0 worse 14；text equal 16/48（32 changed）。Truncation：native V0 7 / V1 6，**new on V0 = B_p012_c1**，resolved none；empty 3/3。fallback V0 8 / V1 9，**new on V0 = B_p071_c0**，resolved B_p105_c0、B_p164_c0；empty 4/4。**Winner**：native **1/24 flip — prompt 12**（V0 31.35/33.45 → c0；V1 31.35/29.07 → c1；margin 2.10/2.28 pp；由 V0-c1 新 4/4 truncation 驱动）；fallback **6/24 flips — 71,75,103,105,114,149**；self-repeat noise 全臂 **0.000 pp**（4 repeats text 全同）→ flip 在噪声之外。4-metric Δ（V0−V1）：SongBench mean +0.00059（max 0.01318；>0.01:2）、MuQ-MuLan −0.00012（max 0.01011；>0.01:1）、AllMusicCaps −0.00008（max 0.00262；>0.01:0）。reporting group：history_anomaly 13/26 native mean +0.23 max 5.26、1 native flip / 4 fallback flips、16 native text changes、1 new native trunc；representative 11/22 native mean −0.03 max 0.73、0 native flip / 2 fallback flips、11 text changes、0 new native trunc。

**p105 RCA（V16-F04-11）。** V1-c0 fallback **635.50%**（8,217 edits，4/4 4096-token trunc）vs V0-c0 fallback **48.18%**（623 edits，0/4）；native V1-c0 28.77%（372 edits，0/4）vs V0-c0 29.47%（381，0/4）→ native 无 p105 异常、无 flip（+0.70 pp）。waveform 近同（max_abs 1.784e-5、NRMSE 1.515e-6、SNR 116.39 dB）但 PCM24 74.0% values 不同（max 150 LSB24）、mp3 sha 变。同一 V0 audio 的 fallback 在 v1.5 supplementary 为 19.799%（256 edits）vs v1.6 48.18%（623 edits）→ 3/8 anchors equal、5/8 differ（ASR numeric sensitivity）；**635.499% 是 fallback 4/4-truncation 离群**；两个 evaluator 不可互换。

**门结论（V16-F04-12）。** `VAE_NUMERICS=PASS` 是数值阈值 PASS；但 `VAE_WINNER_STABILITY=NOT_CLEAN` → **`VAE_NUMERICAL_QUALIFICATION=NOT_CLEAN`**（报告 code `NOT_CLEAN_NUMERIC_PASS_PCM24_RULE_NOT_SATISFIED`）；**不得写 “VAE 数值门 clean PASS / VAE lossless / winner stable”。** F04 未采用生产变更；正式 384 四指标基线不变；无全 384 rerun。

### 3.7 F06 — Native ROCm vLLM 截断/空输出异常审计与敏感性（已交；V16-F06-01..14）

**已交付：** `F/V16_F06_NATIVE_REPORT.md`（generated 2026-12-27T11:28:14Z；owner f06-native）。Machine verdict **`F06_V16_COMPLETE_NO_EVALUATOR_DEFECT`**；`evaluator_engineering_defect_found=false`；`formal_results_rerun_required=false`。**F06 是审计 + exploratory 敏感性；冻结 v1.5 native PER 记录不变，未做 384×4 rerun。**

| F06 项 | 结果 |
|---|---|
| anomaly 枚举 | 12 槽：**8 个 4/4 截断 + 4 个空**；selected = 2 截断（B_p103_c0、B_p139_c1）+ 1 空（B_p120_c0）；384/384 all-4-identical；无 partial truncation |
| 输入完整性 | 384/384 PASS；FLAC/npy/wav/manifest sha 相等；1 chunk per 384；max 359.999 s；total 86,728.7 s；12 anomaly normalize bit-equal 12/12；RMS −18.0..−14.7 dBFS（非静音） |
| context sanity | max prompt 4,695；max prompt+gen 8,791（16,384 的 53.7%）；0 over-context / 0 errors；1536/1536 complete；非截断最大 gen 794、p99 734；4096 ≈5× 最大合法输出 |
| E0 frozen replay | 48 calls，879.4 s；48/48 字段一致（token ids、text、finish_reason、generated_tokens、PER）；exact=true |
| root cause | 8× `MODEL_RECOGNITION_LOOP` + 4× `MODEL_EMPTY_LANGUAGE_NONE`；evaluator engineering defect 0/12 |
| 敏感性（exploratory） | S1 cap 8192 / context-fill: 8/8 仍 length，trunc8 micro 2.573→4.944→7.068；S2 seg30 all12 2.1785→0.3040（10/12 better），seg60 0.3260；S3 ctx30 0.4684；S4 repetition stop trunc8 0.6568（mixed）；S5 forced language empty4 1.0→0.1753（4/4 recovered）。**未采用。** |

**异常枚举（V16-F06-02）。** 1536 rows / 384 slots / 4 repeats；1504 stop + **32 length**。8 个 all-4-truncated 槽：`B_p012_c0`、`B_p053_c0`、`B_p090_c0`、`B_p101_c0`、`B_p103_c0`、`B_p105_c1`、`B_p135_c0`、`B_p139_c1`（每槽 4 repeats；eos=false）。4 个 empty 槽：`B_p120_c0`、`B_p120_c1`、`B_p125_c1`、`B_p188_c1`（16 repeats；finish_reason=stop、eos=true、generated_tokens=4、token ids [11528,2240,151704,151645]、raw `language None<asr_text>`）。384/384 all-4-identical text/token_ids/PER；无 partial truncation；selected = 2 截断 + 1 空。

**输入、context、E0（V16-F06-03..06）。** 输入完整性 384/384（FLAC sha==ledger；npy/wav/manifest sha 等；1 chunk per 384，max 359.999 s，total 86,728.7 s；12 anomaly normalize bit-equal 12/12；RMS −18.0..−14.7 dBFS；anomaly 3,072.9 s）。Context sanity：max_model_len 16,384，max_tokens 4,096；max prompt 4,695；max prompt+gen 8,791（53.7%）；0 over-context；0 errors；1536/1536 complete；非截断 max gen 794、p99 734 → 4,096 约为最大合法输出的 5×。8/8 截断输出 dataset language；4 empty 返回 language None；5 个全局语言不匹配均非异常槽；reference token 检查 384/384。**E0 frozen replay**（vLLM 0.36.0+rocm101，12 slots×4，48 calls，879.4 s）**48/48** 字段一致；`n_token_finish_equal=48`，`n_all_fields_equal=48`，`exact_reproduction_pass=true`。

**loop 机制（V16-F06-05）。** 8/8 截断槽都是 deterministic greedy token-repetition loops：onset 16–696 tokens、period 1–17、repeat count 200–3,889。frozen `detect_and_fix_repetitions(threshold=20)` 只 collapse 6/8；p090（period 72）与 p135（period 21）不 collapse，且 PER 最差（10.69、13.40）。5/8 的 loop phrase 在参考歌词里；loop-onset prefix 诊断 = 3634/7291 = **0.498** micro PER vs frozen 2.573（**diagnostic only，不是 evaluator，不替换正式值**）。

**敏感性（V16-F06-07..11；全部 exploratory，未改冻结记录）。** **S1/S1B cap**：8192 → 8/8 仍 length，trunc8 micro 2.573→**4.944**；context-fill（max_tokens 11,688–14,435）→ 8/8 length、prompt+generated=16,383、micro **7.068**；前 4096 tokens 与 frozen 逐位相同 8/8 → 4096 不是原因，更大 cap 不采用。**S2 分段**：30 s low-energy chunks → all12 2.1785→**0.3040**、trunc8 0.3389、empty4 0.1999；10/12 槽 >0.01 改善（10/12 >0.05）、103/110 chunks stop（7 length）；60 s → all12 0.3260、trunc8 0.3680、empty4 0.2007, 9/12 >0.01 改善、55/57 stop。**S3 context-conditioned 30 s**：all12 0.4684、trunc8 0.3620、empty4 0.7862；8/12 >0.01 改善、3 更差；mixed。**S4 repetition stop**：8/8 finish_reason=repetition（无 length fallback），trunc8 2.573→**0.6568**，3 better / 3 worse（mixed），不推荐 standalone；S4B min_count=3 未跑。**S5 forced language**：4/4 empty 恢复（PER 1.0→0.1212 / 0.0303 / 0.3643 / 0.0228；empty4 micro 1.0→**0.1753**；全 stop）。**这些是新的 evaluator 设计，不是对 frozen protocol 的实现错误修正；没有任何一个被采用。**

**根因与结论（V16-F06-12..14）。** 根因分类：8× MODEL_RECOGNITION_LOOP + 4× MODEL_EMPTY_LANGUAGE_NONE；evaluator engineering defect **0/12**；`formal_results_rerun_required=false`。内容只是 descriptor contributor（5/8 loop phrase 在参考歌词；p090 generation-truncated at 360 s；empty 非静音、RMS 正常；reference 非空），不是独立 cause。**冻结 384×4 native PER 身份保持不变，未改任何记录**；32 truncated + 16 empty repeats 仍计入；selected 含 2 截断 + 1 空 → 仍是 limitation。若 lead 采用新 evaluator identity，必须全 384×4 重跑（1536 slot-repeats）+ 重算 selection/aggregates；条件成本估计：seg30 8,490 s=2.36 h（3,105 chunks/pass；12,418 calls）、seg60 5,770 s=1.60 h、force-language 3,133 s=0.87 h、repetition stop 3,795 s=1.05 h、cap8192 5,428 s=1.51 h（不推荐）；均未发动。剩余限制：敏感性 1 repeat/variant（非重复性研究）、仅 12 槽、chunk 简单 space join、无听评/再生成、5 个非异常语言不匹配未查、无全局重算、报告无 transcript 文本。

### 3.8 F05 — ASR inner batch 1/2/4/8 与 environment isolation（已交；V16-F05-01..16）

**已交付：** `F/V16_F05_ASR_REPORT.md`；prereg sha `a47baa46…`（frozen 2026-12-27T04:05:34Z）；`GATE_VERDICTS_F05.json`（recorded 15:50:00Z）：**ASR_BATCH_CAUSAL_EXPERIMENT = PASS**，**ASR_ENVIRONMENT_ISOLATION = PASS**。F05 是 RX 7900 XTX 上的**单机诊断**：不重评 formal 384×4、不修复 31 个跨平台 PER differences；**历史 W7900D H↔D cause UNPROVEN**。

| F05 项 | 结果 |
|---|---|
| Stage R 身份 | D1 **1/1 exact**（B_p065_c1 51.2476%，edits 534，hyp 1111，gen 590，text sha 190b45e3…）；D2 **8/8 exact**；E1 **8/8 exact to E1 trial1**（per 36.9594–67.3077% 等） |
| ENV isolation | 16 fresh-process conditions；**OMP_NUM_THREADS** 是 B_p065_c1 上 E1→D1 的充分+必要单变量：E0 59.0211% → E_OMP8 51.2476% D_exact；FULL_NO_OMP 回到 59.0211%；5/16 D_exact；其他 env 变量无影响；sdpa all，threads 12→8 |
| holdout 验证 | pre-registered independent holdout8：probe_e1 env + OMP_NUM_THREADS=8 only → **8/8 D_exact**（288.2 s） |
| 机制 | OMP 改变 torch-CPU STFT log-mel（float32 max abs 1.19e-7；107,791/4,236,672 值不同；bf16 后 26/4,236,672 元素不同，max 4 int16）；prompt/mask/waveform hashes 相同；first greedy divergence 生成 index 101（margin 0.0 vs 0.25; tokens 50285 vs 95312）；CPU-only feature extraction 复现两哈希 |
| inner batch | focus8 full v1.4 env：B1 8/8 D exact；inner 2/4/8 各改变 **7/8**（只有 B_p085_c1 不变），mean Δper −1.73/−5.32/−5.03 pp，max abs 32.69/33.17/33.17，4/5/5 toward H；divergence 均小 margin（0–0.5）。**B8 不重现 H**（focus8/p065_orig8 h_metric 0/8，h_triple 0/8；仅 B_p065_c1 per+edits=H 但 hyp 986 vs 999）；B8 feasible（232 s，无 OOM） |
| outer vs inner | OUTER1_INNER8 == B1 **8/8**；OUTER4_INNER8 == B4 **8/8** → outer size 非独立 knob；只有 inner batch membership/padding 起作用。batch-mode generated_tokens 是 padded width（如 587），须用 valid_token_count；不能与 H 的 per-slot tokens 比较 |
| Stage A | **A_I1_full 50/50 D_exact**（4281.7 s；200 calls；31/50 对 H 的 PER 不同） |
| A_I8 / 偏差 | **pre-registered A_I8_full NOT_COMPLETED**（timeout；F05-DEV-01；无 claim）；A_I8_len_ordered_exploratory **OOM**、无 claim（F05-DEV-02）；A_I8_len_ordered_robust_exploratory：50 slots 完成，D_exact 4/50、changed 33/50、per==H 14/50、h_triple 13/50；anomaly31 changed 23/31、per==H 5/31、h_triple 4/31 → **不重现 H**，EXPLORATORY_DEVIATION F05-DEV-03，**不是 confirmatory** |

**Stage R（V16-F05-02）。** D1 1/1 exact：B_p065_c1 51.2476%（edits 534、hyp 1111、gen 590）；D2 8/8 exact；E1 8/8 exact to E1 trial1。**Stage E（V16-F05-03..04）。** 16 fresh-process single-variable/interaction conditions：E0 59.0211→E_OMP8 51.2476 D_exact；5/16 conditions D_exact（E_OMP8、E_OMP8_FLASH、FULL_NO_FLASH、FULL_DET、E_OMP8_FLASH_DET）；`FLASH_ATTENTION_TRITON_AMD_ENABLE`、HF_HOME、TRITON/INDUCTOR/MIOPEN caches、worker vars、torch deterministic 无影响；attn_implementation=sdpa 全部；torch threads 12→8。机制：CPU STFT log-mel float32 max abs 1.19e-7、107,791/4,236,672 值不同、bf16 后 26/4,236,672 元素不同（max 4 int16 units）；prompt/mask/decoded-waveform 一致；first token 101（margins 0.0/0.25，tokens 50285/95312）；CPU-only feature test 复现。**Stage V（V16-F05-05）。** 独立 holdout8：probe+OMP8 only → 8/8 D_exact，288.2 s。**Stage B（V16-F05-06..09）。** focus8：B1 8/8 D exact；inner 2/4/8 各改 7/8；mean Δper −1.73/−5.32/−5.03 pp；max abs 32.69/33.17/33.17；B8 focus8 232 s feasible；**B8 不重现 H**：0/8 h_metric、0/8 h_triple；只有 B_p065_c1 per+edits=H（42.8023%, 446）但 hyp 986≠999；p065_orig8 也 0/8；OUTER1_INNER8==B1 8/8、OUTER4_INNER8==B4 8/8；first divergence margins 0–0.5（near-tie）；batch generated_tokens 是 padded width 不可与 H tokens 比较。**Stage A（V16-F05-10..13）。** A_I1_full 50/50 D_exact（4281.7 s，200 calls）；A_I8_full NOT_COMPLETED（timeout，8451 s estimated vs ~48 min 剩余；13:52:22Z SIGTERM rc −15）无 claim；A_I8_len_ordered_exploratory OOM（10,718,543,872 B request vs 5,061,021,696 free，14:10:35Z；timeout exit 124 14:53:45Z）无 claim；lead-approved length-ordered robust v2：2754.0 s，32 calls，D_exact 4/50、changed 33/50、per==H 14/50、h_triple 13/50、h_metric 6/50、toward H 15/50；anomaly31 changed 23/31 / per==H 5/31 / h_triple 4/31 → 不重现 H；**exploratory deviation，非 confirmatory**。**局限与结论（V16-F05-14..16）。** 历史 W7900D 主机与 H evaluator state 不在；H↔D cause **UNPROVEN**；“batch8 alone→H”被 falsify（0/8）；OMP proven single-machine D↔E1-type 但 H 是否不同 OMP 未知；**no remediation**，31 个 PER 差异仍在，no full 384×4 re-score；OMP screen 仅 1 candidate + holdout8；batch matrix 仅 focus8 + p065_orig8；missing_conditions=[A_I8_full,A_I4_full,A_I2_full]；单 seed0、greedy、4 repeats、单 GPU。

### 3.9 F07 — 扩展 R/B HIP fused 量化消融（已交；V16-F07-01..16）

**已交付：** `F/V16_F07_ABLATION_REPORT.md`；`V16_F07_VERDICT.json`（created 2026-12-27T21:10:35Z）：**`R_B_PERFORMANCE_ABLATION=PASS`**；prereg sha `8aeed0f8…` / slot plan `be147794…`。76 pairs / 152 rows（fixed_1024 20、fixed_2048 20、fixed_4096 12、natural 24；8 trajectories；48,888 timed steps）；**152/152 dispatch**；38 sessions；0 failed attempts、0 session errors、0 exclusions。**PASS 是预注册设计被执行，速度方向/幅度是结果、不是通过条件。** **`INT8_PRODUCTION_PERFORMANCE=PASS_WITH_SCOPE`** 已被 FINAL_ACCEPTANCE 接受。

| group | n pairs | speedup | prompt-clustered 95% CI | 读法 |
|---|---:|---:|---|---|
| fixed_1024 | 20 | **1.1632×** | [1.1305, 1.1807] | excludes 1.0 → **clear speedup**；time reduction 14.03%，saved 76.47 s，paired median 1.1793×，19/20 pairs>1 |
| fixed_2048 | 20 | **1.1817×** | [1.1608, 1.2225] | excludes 1.0 → **clear speedup**；15.38% / 173.86 s / 1.1643× / 20/20 |
| fixed_4096 | 12 | **1.2006×** | [1.1259, 1.3238] | excludes 1.0 → **clear speedup**；16.71% / 213.59 s / 1.1538× / 11/12 |
| natural | 24 | **1.0784×** | [0.9403, 1.1999] | **includes 1.0 → no clear speedup demonstrated**；7.27% / 358.14 s / 1.1268× / 19/24 |
| overall stratified | 76 | **1.1164×** | [1.0190, 1.1967] | excludes 1.0；10.43% / 822.06 s / 1.1681× / 69/76；按组分层，不是四组端点的替代 |

**Primary 方法：** prompt-clustered bootstrap 20,000 resamples、seed 160726（cluster = prompt_index，携带该 prompt 的 pair/seed；overall 按组分层）；pair-level bootstrap 仅 sensitivity。**fixed-trajectory replay（length-controlled，独立于 primary CI）：** 8/8 trajectories 的 sequence/prefix/step hash 相同（49,024 sequence tokens；48,888 timed steps，每 trajectory 前 16 warmup step 排除）；ratio of sums **1.2115×**，trajectory-cluster bootstrap 95% CI **[1.2015,1.2268]**，time reduction 17.46%，saved 177.9 s；R P50/P95 20.37/26.68 ms，B 16.74/23.04 ms；paired median 1.2172。**Instrumented sub-stage（separate pass，非 timed latency；n=256）：** quant step 11.804→1.773 ms = **6.6567×**；int8 GEMV 5.959→5.802 ms = **1.0271×**（同 kernel path）；109 quant + 165 GEMV calls/step；top1 agreement 0.9769 仅 diagnostic。

**身份与设计（V16-F07-09..10）：** R_legacy = author Python activation quantization，B = HIP fused `quantize_act_h128`（B0 production kernel）；唯一实现差异是 activation quantization。同 prompt/seed、ODE32、graph+flash attention+deepselect、NAR、VAE、warmup；38 fresh sessions、AB/BA block order、warmup 排除；R_exact 未计时；v1.5 F10 不 pool。**152/152 rows dispatch proof：** 76 B（fused=true, quant_ref=exact, symbol=quantize_act_h128）与 76 R_legacy（fused=false, quant_ref=legacy, symbol=None）；extension 12c4e7fc6b19df56；38/38 identity PASS；165 modules。**偏离披露（V16-F07-11）：** tokens_equal 0/76；abc_equal 6/20、8/20、5/12、0/24；equal actual-token subset n=40 → 1.1657×、median 1.1702×；equal actual-sequence n=0；natural Δtokens +264.8、Δaudio +5.672 s；fixed-budget 不是 token-matched。**Memory/温度（V16-F07-12）：** server peak overall R 21035/25892 MB（mean/max）、B 20919/26436 MB；Windows counters 142/152（10 null，不补零）；dedicated peak means 21.02 vs 20.93 GB，shared peak max 4.78 GB（不算 dedicated）；**temperature/frequency NOT AVAILABLE（null）**。**描述性 RTF（V16-F07-16）：** mean RTF R→B：1024 0.6805→0.5719、2048 0.6963→0.5980、4096 0.7222→0.6217、natural 1.0167→0.9022；stage ratio 是 length-confounded，不能作 controlled 证据。

**Deviations/incidents（V16-F07-13）：** 0 design/scope deviations、0 exclusions、no optional stopping。**INC-F07-01**：最初 15 个 jobs 在零 row 时因 `${...}` placeholder bug 退出 1/2 → 修好并 resubmit；**INC-F07-02**：prompt-clustered bootstrap 对不等 cluster 修复（同 seed/estimand）；**INC-F07-03**：Windows sampler gap → 10 rows null（coverage 142/152）；**INC-F07-04**：R_a_r2 instrumented pass（capture=True）q/g calls=0 → R_a_r3 capture=False 重跑，timed pass 不变（例 T01 19.55 vs 19.59 ms）；**INC-F07-05**：host disk 仅 wall time。31 F07 jobs = 15 failed + 15 r2 + 1 r3；无数据丢失。

**Gate 处置（FINAL_ACCEPTANCE 已接受）：** F07 verdict 为 `R_B_PERFORMANCE_ABLATION=PASS`。**`INT8_PRODUCTION_PERFORMANCE=PASS_WITH_SCOPE` 已接受，不是 plain PASS**：fixed 1024/2048/4096、overall stratified、fixed-trajectory replay 的 CI 均排除 1.0；但 **natural CI [0.9403,1.1999] includes 1.0（无 clear speedup）**、single host、只 R_legacy-vs-B。最终门计数为 **17 PASS / 2 PASS_WITH_SCOPE / 1 PASS_WITH_DEVIATION / 1 FAIL_UNRESOLVED_REFERENCE_INCONSISTENCY / 1 NOT_CLEAN / 1 F06_V16_COMPLETE_NO_EVALUATOR_DEFECT = 23**；BLOG_CLAIMS_AUDITED=PASS、GITHUB_PUBLISHED=PASS、REMOTE_VERIFIED=PASS。

### 3.10 F11 图表（12/12；BLOG_CLAIMS_AUDITED=PASS）

12 张图要求；**12/12 已存在**（`FIGURES_MANIFEST.json` 更新于 2026-12-27T15:58:18Z：12 对 PNG/SVG、86 个 manifest 文件、58 个 chart_data 文件、3 个 plot 脚本；round 2 加 1,5,6,7,8，round 3 加 9,10,11/F04 VAE）。`FIGURES_MANIFEST.json` 记录每张图的问题、n、source CSV 与 hash；chart_data README 写明分母与 caveat。图表数据来自冻结的 F01/F02/F03/F04/F08/F10 与 v1.5 native-PER ledger，无新 GPU 测量（`V16-F11-01/02`）。**`BLOG_CLAIMS_AUDITED=PASS` 已接受最终 claim ledger（106 claims）；12/12 图是 manifest 事实。**

## 4. 继承的 v1.5 native-PER 四指标与 RTF 基线（v1.6 已复算）

**范围提示：** 本节是继承的 384 全量四指标/RTF 基线。F04 另有 24 prompts / 48 latents 的 V0/V1 配对验证（§3.6），不是全量 384 的替代。

**不是 v1.6 新生成。** 六个核心 ledger F↔E SHA-256 相同（`V16-SCOPE-03`）；这里是“继承 + 复算”并保留为当前唯一正式质量数据。

| 范围 | n | micro PER | SongBench | MuQ-MuLan | AllMusicCaps | Q3O |
|---|---:|---:|---:|---:|---:|---|
| all-384 | 384 | **17.755349%** (55,081/310,222) | 6.709830 | 0.501164 | 0.405755 | 0/384 CANCELLED_BY_USER |
| selected-192（native-PER 四指标选优） | 192 | **8.410751%** (13,046/155,111) | 6.720979 | 0.503760 | 0.409897 | 0/384 CANCELLED_BY_USER |

95% CI（20,000 prompt 级、language-stratified bootstrap，seed 74074）：all-384 PER [11.550348, 26.787221]、SB [6.663082, 6.753326]、MuLan [0.487813, 0.514299]、AMC [0.385694, 0.426166]；selected-192 PER [6.906316, 10.120847]、SB [6.669672, 6.769483]、MuLan [0.490327, 0.517345]、AMC [0.388748, 0.431144]。`V16-WSB-03`。

**必须同写的诊断：** native 8 个候选 4/4 截断（32 repeats）、4 个候选空转写（16 repeats）、3 个 PER>100%（最大 B_p135_c0 1339.6%）、selected 中 2 个 4/4 截断（B_p103_c0、B_p139_c1）；生成侧 376/384 ABC、378/384 semantic 自然 EOS；10 个候选命中至少一个 cap；selected 中 2 个（B_p113_c1、B_p164_c1）。全部保留、未过滤。`V16-WSB-04`。**all-384 micro PER 不是质量估计；selected-192 也是单 campaign 描述性。**

**RTF 表（重建后）：**

| cohort | n | weighted RTF | mean RTF | P50 | P95 | RTF<1 |
|---|---:|---:|---:|---:|---:|---:|
| all_384 | 384 | 0.938151952953704 | 0.921263718994 | 0.910882104663 | 1.106165931880 | 308/384 |
| selected_v14_fallback | 192 | 0.9312214195494926 | 0.916179891006 | 0.906276204385 | 1.097198489101 | 160/192 |
| selected_v15_native | 192 | 0.9274021938873768 | 0.913346606338 | 0.904756406256 | 1.061446744478 | 164/192 |
| selected_v16_final | 192 | 0.9274021938873768 | 0.913346606338 | 0.904756406256 | 1.061446744478 | 164/192 |

**分母纪律（F10 C1）：** VAE decode 3,067.982410 s = **3.54% of audio**（86,728.528 s）= **3.77% of client wall**（81,364.53792 s）；decode+write 3,124.608480 s = **3.84% of client wall**（3.60% of audio）。RTF excl VAE 0.902119；VAE contribution 0.036033。**v1.6 F04 的 fixed-latent steady-state 为 14.60×（48 real latents；V16-F04-05）；v1.5 的 14.83× 是 11-input 历史值。二者都不是 independent decoder、不是整曲加速。**

## 5. F09 / F12 最终验收、claim audit 与发布（FINAL）

**FINAL:** `FINAL_ACCEPTANCE.json` 已由 lead 写入（`snapshot_utc 2026-12-27T21:22:42Z`）；`FINAL_FREEZE_DATE=2026-12-27T21:50:00Z`；`MISSION_STATUS.json` v3 与 `SCOREBOARD.md` 同为 final。没有 PENDING gate，也不再有待填占位符。`FINAL_ACCEPTANCE.json` 是 23 门、gate counts 与六项 judgement 的权威来源。

- **最终门计数（23 门）: 17 PASS / 2 PASS_WITH_SCOPE / 1 PASS_WITH_DEVIATION / 1 FAIL_UNRESOLVED_REFERENCE_INCONSISTENCY / 1 NOT_CLEAN / 1 F06_V16_COMPLETE_NO_EVALUATOR_DEFECT.** `BLOG_CLAIMS_AUDITED=PASS`；`GITHUB_PUBLISHED=PASS`；`REMOTE_VERIFIED=PASS`（`REMOTE_VERIFICATION.json`）。
- **六项最终 judgement:** `ENGINEERING_BLOG_READY=YES_WITH_SCOPE`；`FOUR_METRIC_SCIENTIFIC_VALIDATION=PASS_WITH_SCOPE`；`INT8_NUMERICAL_QUALIFICATION=NO_GO`；`VAE_NUMERICAL_QUALIFICATION=NOT_CLEAN`；`AMD_EDITORIAL_REVIEW_READY=NO`；`FULL_FIVE_METRIC_WSB=NOT_COMPLETED`。**Overall:** engineering blog `GO_WITH_SCOPE`; full scientific qualification `NO_GO`.
- **PUBLIC_DATA_SHA:** `f3e53b90f7a5350ce46adf1db0200e234e84d93b` · **PR_URL:** https://github.com/AIwork4me/YuE2-ROCm-Research/pull/58 · **PR head:** see PR #58 · **MANIFEST_ENTRY_COUNT:** 1395 · **FINAL_FREEZE_DATE:** 2026-12-27T21:50:00Z.
- **FIXED_PATH_PREFIX:** `https://github.com/AIwork4me/YuE2-ROCm-Research/tree/f3e53b90f7a5350ce46adf1db0200e234e84d93b/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final`
- **MANIFEST_SHA256:** recorded in REMOTE_VERIFICATION.json.manifest_sha256 · **REMOTE_VERIFICATION_SHA:** REMOTE_VERIFICATION.json.expected_sha · **REMOTE_VERIFICATION:** REMOTE_VERIFICATION.json · **PUBLICATION:** PR #58 + final manifest/REMOTE_VERIFICATION.json.

## 6. 最终门状态（23 门；`FINAL_ACCEPTANCE.json`）

**来源：** `F/FINAL_ACCEPTANCE.json`（snapshot_utc 2026-12-27T21:22:42Z）；与 `MISSION_STATUS.json` v3、`SCOREBOARD.md` 一致。下述 23 门及计数即最终记录（无 IN_PROGRESS、无 PENDING）。

| 门 | 状态 | 依据 |
|---|---|---|
| BASELINE_INTEGRITY | PASS | F00 baseline; F10 file/hash checks |
| ENVIRONMENT_IDENTITY | PASS | ENVIRONMENT_LOCK / HARDWARE_SNAPSHOT；v1.5 8/8 继承（无 v1.6 fresh 8/8） |
| B1_GPU_EXECUTED | PASS | V16-F01-01..02 |
| INT8_REFERENCE_VALIDATED | PASS | V16-F01-05 |
| INT8_FIRST_DIVERGENCE_IDENTIFIED | PASS | V16-F02-01..02 |
| INT8_ACTIVATION_NUMERICS | **FAIL_UNRESOLVED_REFERENCE_INCONSISTENCY** | V16-F01-06/07/10 |
| INT8_FORCED_REPLAY | **PASS_WITH_SCOPE** | V16-F01-04；**仅 R_exact-vs-B1**；B0 仍 FAIL |
| INT8_PRODUCTION_PERFORMANCE | **PASS_WITH_SCOPE** | FINAL_ACCEPTANCE；F07 §3.9；fixed 1024/2048/4096+overall+replay clear，**natural CI includes 1.0**；single host；R_legacy-vs-B only |
| VAE_COMPLETE_PAIRING | **PASS** | V16-F04-01；F04 §0 |
| VAE_NUMERICS | **PASS** | V16-F04-02；F04 §0 |
| VAE_REPEATABILITY | **PASS_WITH_DEVIATION** | V16-F04-04；V0 2-process 17/51 |
| VAE_WINNER_STABILITY | **NOT_CLEAN** | V16-F04-07；native 1/24 flip + fallback 6/24 |
| ASR_BATCH_CAUSAL_EXPERIMENT | **PASS** | V16-F05-01..16；GATE_VERDICTS_F05 |
| ASR_ENVIRONMENT_ISOLATION | **PASS** | V16-F05-01..16；GATE_VERDICTS_F05 |
| NATIVE_PER_ANOMALY_AUDIT | **F06_V16_COMPLETE_NO_EVALUATOR_DEFECT** | V16-F06-01；evaluator defect=false；rerun=false |
| R_B_PERFORMANCE_ABLATION | **PASS** | V16-F07-01..16；`V16_F07_VERDICT.json`（76 pairs/152 rows；152/152 dispatch；8/8 replay） |
| HIP_GRAPH_REGRESSION | PASS | V16-F08-01..03 |
| FOUR_METRIC_COVERAGE | PASS | V16-WSB-01/02；F10 |
| WINNER_SELECTION_CORRECTNESS | PASS | V16-F10-01/02 |
| RTF_COHORT_CORRECTNESS | PASS | V16-F10-03/04 |
| BLOG_CLAIMS_AUDITED | **PASS** | final claim ledger audit accepted; FINAL_ACCEPTANCE |
| GITHUB_PUBLISHED | **PASS** | PR #58；content anchor `f3e53b90f7a5350ce46adf1db0200e234e84d93b`；manifest entries 1395 |
| REMOTE_VERIFIED | **PASS** | `REMOTE_VERIFICATION.json`；expected_sha `REMOTE_VERIFICATION.json.expected_sha` |

**最终门计数（23 门）：17 PASS / 2 PASS_WITH_SCOPE / 1 PASS_WITH_DEVIATION / 1 FAIL_UNRESOLVED_REFERENCE_INCONSISTENCY / 1 NOT_CLEAN / 1 F06_V16_COMPLETE_NO_EVALUATOR_DEFECT。** `BLOG_CLAIMS_AUDITED=PASS`；`GITHUB_PUBLISHED=PASS`；`REMOTE_VERIFIED=PASS`。

**六项最终 judgement（FINAL_ACCEPTANCE）：** `ENGINEERING_BLOG_READY=YES_WITH_SCOPE`；`FOUR_METRIC_SCIENTIFIC_VALIDATION=PASS_WITH_SCOPE`；`INT8_NUMERICAL_QUALIFICATION=NO_GO`；`VAE_NUMERICAL_QUALIFICATION=NOT_CLEAN`；`AMD_EDITORIAL_REVIEW_READY=NO`；`FULL_FIVE_METRIC_WSB=NOT_COMPLETED`。**Overall:** engineering blog `GO_WITH_SCOPE`; full scientific qualification `NO_GO`.

## 7. 最终 20 问答案

**Q01 — v1.6 的一句话裁决？** 生产 B0 未变；B1 已实际执行并对 R_exact 逐位一致，但独立 R_oracle 暴露 R_exact double-rounding；B2 对 oracle 精确但对 R_exact/forced replay 失败，不采用；无候选同时通过两套参考，**没有 blanket INT8 numerical PASS**；`INT8_NUMERICAL_QUALIFICATION=NO_GO`（最终）；四指标、Q3O CANCELLED_BY_USER；**F04 VAE 已交但 `VAE_NUMERICAL_QUALIFICATION=NOT_CLEAN`**；**F05 已交：两门 PASS（OMP 单机机制；B8 不重现 H；H↔D UNPROVEN；no remediation）**；**F06 已交：`F06_V16_COMPLETE_NO_EVALUATOR_DEFECT`**；**F07 已交：`R_B_PERFORMANCE_ABLATION=PASS`；fixed 1024/2048/4096 clear，natural CI includes 1.0，`INT8_PRODUCTION_PERFORMANCE=PASS_WITH_SCOPE` 已被 FINAL_ACCEPTANCE 接受**。`[V16-F01-06/10, V16-F03-04, V16-F04-12, V16-F05-01, V16-F06-01, V16-F07-01..16, V16-SCOPE-01]`

**Q02 — 相比 v1.5 新增/推翻了什么？** B1 真执行（推翻“B1 未获得 GPU 锁”）；R_oracle 与 double-rounding 发现；残差定位/消除；B2 构建与否定；step-27 根因改判（非 fp32 butterfly）；top1 tie 修正；F10 数据修复；Graph warmup 口径；**F04 VAE 完整配对已交（NOT_CLEAN）**；**F05 ASR：OMP single-machine 机制、inner batch 因果、B8 不重现 H、A_I8_full 未完成、H↔D UNPROVEN、no remediation**；**F06 异常审计已完成：8 loops + 4 empty 是 decoder 结果，不是 evaluator defect，无需 rerun**；**F07 已交：`R_B_PERFORMANCE_ABLATION=PASS`；fixed 1024/2048/4096 clear；natural includes 1.0 → no clear speedup；overall 1.1164×；replay 1.2115×**。`[V16-F01-01..10, V16-F02-01..06, V16-F03-01..04, V16-F04-01..12, V16-F05-01..16, V16-F06-01..14, V16-F07-01..16, V16-F08-01, V16-F10-01..07]`

**Q03 — 有新的 384 生成或生产变更吗？** 没有。六个核心 ledger F↔E SHA-256 相同；无 v1.6 全量生成；B0 生产；`selected_v16_final` 派生等于 `selected_v15_native`。`[V16-SCOPE-03, V16-F03-04, V16-F10-03]`

**Q04 — 为什么生产仍是 B0，B1/B2 为什么没采用？** B1 与 R_exact 逐位一致但对我 R_oracle FAIL（25 codes / scale 5.3476e-3 / dequant 7.6851e-4）；B2 对 R_oracle 精确但对 R_exact / replay FAIL；没有候选两边都过；采用需按 F09 全量重生成。`[V16-F01-06, V16-F03-01..04]`

**Q05 — B1 真的在 GPU 上执行了吗？如何证明 dispatch？** 是。clean/audit build；B0 extension 不在 `/proc/self/maps`；设备侧 audit counters 精确匹配：quant blocks 24,000,096 = 2,544×9,434；quant launches 1,028,306 = 109×9,434；GEMV 1,556,610 launches = 165×9,434；静态 16 dot4。`[V16-F01-01..03]`

**Q06 — B1 与 R_exact、R_oracle 的关系及 forced replay？** B1 == R_exact：2310 capture 0/6,164,480；9,435 步 replay top1 1.0 / relL2 0；3 条独立轨迹 29,245 步逐位一致。B1 vs R_oracle FAIL：25 codes（main）/143（extended）、scale 5.35e-3/7.52e-3、dequant 7.69e-4/2.22e-3。`INT8_FORCED_REPLAY=PASS_WITH_SCOPE` 仅 R_exact-vs-B1；B0 vs R_exact 仍 FAIL（0.977424 / 0.059733）。`[V16-F01-04, V16-F01-06/07, V16-F02-03/05]`

**Q07 — R_oracle 是什么？它发现了什么？** 独立精确参考（不 import torch、不调 HIP）：exact integer Sylvester–Hadamard、hcoeff 181/2048、true single RNE、correctly-rounded fp32 scale。它发现 R_exact 的 torch float64→float32→bfloat16 double rounding：2310 capture 上 64 rotated 值 → 25 code 差 / 10 blocks；extended 143 差 / 310 rot / 3 scale blocks。`[V16-F01-05..07]`

**Q08 — double rounding 的规模/影响/根因？** 2310：25/6,164,480 code 差（agreement 0.9999959445，max diff 1）；scale max rel 5.3476e-3，dequant 7.6851e-4 → 2 项 FAIL。extended：143 差，scale 7.51879e-3，dequant 2.21836e-3。例：block 31765（seq 1523, 6.o, transition）一值改 amax，scale 0.0007189653→0.0007228100，16 个 code 变；step 27 的 26.down 也是该机制。`[V16-F01-06/07, V16-F02-01]`

**Q09 — 1/24,657,920 残差是什么？如何定位与消除？** B_p031_c0 / step 3 / 13.down / K=6144 / block 8 / ch 126：R_exact 70、B0 71、B1/oracle 70。exact 0.1342773360584033 距 midpoint 0.13427734375 低 7.69e-9；B0 fp32 butterfly 恰落 midpoint → tie-to-even 取上。B1 消除残差（R_exact vs B1 0/24,657,920）；immediate GEMV 199/2048 差；logits 影响未测。`[V16-F01-08]`

**Q10 — 首个 logit 差是 step 27，是 fp32 butterfly 吗？** 否。step 27 的 layer-26 down_proj block 24 ch 11：exact sum −2.2734374160063453；R_exact 的 f64→f32→bf16 落到 midpoint −2.2734375 → −2.28125；B0 fp32 butterfly 得到 −2.273437261581421 → −2.265625 = R_oracle；scale 0.6897% 变、53/128 codes 变。因果替换恢复 rows 0..33；step 34 第二 trigger。`[V16-F02-01..02]`

**Q11 — B2 的结果与不采用？** 对 R_oracle 0/6,164,480、0 rot diff、126/126；对 R_exact 25 差 / scale 0.005319 / dequant 7.685e-4；vs R_exact forced replay top1 0.973079 / relL2 max 0.061319 / 254 mismatch / 首个 top1 258；性能无回归（interleaved 5.815/5.634 µs 等）→ **NOT ADOPTED**。`[V16-F03-01..04]`

**Q12 — tie correction 是什么？旧 0.961738/step 210 还能用吗？** strict canonical np.argmax：0.9774244833（213/9,435），first 728；旧 0.9617382088（361/9,435）/210 是 top_rows/argpartition tie 排序 artefact，只能作历史值。105 个 equal-max tie；tie-aware 0.9885533 仍 <0.99。`[V16-F02-03]`

**Q13 — 重复性与独立轨迹？** 独立新进程 R/B0/B1 完整 9,435 步 logits SHA 与 primary 同，max abs 0。3 条预注册轨迹（B_p185_c1 3,564；B_p042_c0 12,583；B_p090_c0 13,098）合计 29,245 步，R-vs-B1 top1 1.0、relL2 0.0；只有 R-vs-B1，B0 独立 arm 未跑。`[V16-F02-04/05]`

**Q14 — F10 修了什么？189 / 110 / 55 分别是什么？** 189 = 错误 fallback PER cells（96 c0 + 93 c1；涉及 189/192 行；3 个真 tie）；55 = fallback→native winner flips（不变）；110 = 选择集合对称差的 selected-slot identifiers（55 out + 55 in；交集 137，union 247）。384 fallback + 384 native PER 全部重算；p105 c0 6.354988399071925 / c1 0.9891724671307038。`[V16-F10-01/02]`

**Q15 — RTF cohort 与新数字？cohort 变化是加速吗？** all-384 weighted **0.93815195**、P50 0.910882、P95 1.106166、RTF<1 308/384；v14 selected 0.93122142（160/192）；v15-native 0.92740219（P50 0.904756、P95 1.061447、164/192）；v16-final=v15-native。0.9312→0.9274 是 cohort composition，不是速度。`[V16-F10-03/04]`

**Q16 — Graph 数字（warmup 口径）与边界？** warmup 排除：18 requests / 42,547 AR（9,687+50+32,810）/ 1,152 NAR。19 / 43,701 / 1,216 含 1 warmup，须标注。topk 51/51；AR cap 8/NAR 9；0 eager fallback；hook 级，非硬件计数器；继承 v1.5 instrumented worker（因 B0 未变）。`[V16-F08-01..03]`

**Q17 — 当前正式四指标数值与 Q3O？** all-384：PER 17.755349%、SB 6.709830、MuLan 0.501164、AMC 0.405755；selected-192：8.410751%、6.720979、0.503760、0.409897；CI 见 §4。Q3O 0/384 CANCELLED_BY_USER；只有四指标，`WSB_1920_PASS` / `SELECTED_960_PASS` 的历史 FAIL 保留，不能称五指标。`[V16-WSB-01..03, V16-SCOPE-01/07]`

**Q18 — F04 VAE 的补齐结果？** 已交：24 prompts / 48 real latents（+3 boundary）/ 96 arms；原 7 全四臂完成，`VAE_COMPLETE_PAIRING=PASS`；`VAE_NUMERICS=PASS`（51/51；worst max_abs 1.908e-4、NRMSE 3.502e-6、SNR 109.11 dB）；`VAE_REPEATABILITY=PASS_WITH_DEVIATION`（V1 51/51 两进程×5；V0 两进程 17/51，34/51 单进程）；`VAE_WINNER_STABILITY=NOT_CLEAN`（native 1/24 flip = prompt 12，由 V0-c1 新 4/4 truncation B_p012_c1；fallback 6/24 flips）；`VAE_NUMERICAL_QUALIFICATION=NOT_CLEAN`（numeric PASS 但 PCM24 0/51 + new anomaly/winner flip，pcm24_rule no-winner-flip 未满足）；timing 14.60×（V0 1644.7 → V1 112.6 s）；p105 635.499% 是 fallback 4/4-truncation 离群。`[V16-F04-01..12]`

**Q19 — F05 ASR batch/环境隔离结果？** **两门 PASS**：`ASR_BATCH_CAUSAL_EXPERIMENT=PASS`；`ASR_ENVIRONMENT_ISOLATION=PASS`。`OMP_NUM_THREADS` 是 single-machine E1→D1 的充分+必要变量（16 conditions，5/16 D_exact；E0 59.0211%→E_OMP8 51.2476%；独立 holdout8 8/8 D_exact）。inner 2/4/8 改变 7/8 focus8 槽（near-tie），但 **B8 不重现 H**（h_metric 0/8；h_triple 0/8）；**A_I1_full 50/50 D_exact**；**A_I8_full NOT_COMPLETED（timeout，无 claim）**，OOM v1 无 claim；length-ordered robust v2 仅 exploratory（D_exact 4/50；anomaly31 h_triple 4/31；不重现 H）。历史 W7900D H↔D cause **UNPROVEN**；**no remediation**；31 PER differences 仍在。`[V16-F05-01..16]`

**Q20 — F06 异常审计、F07 消融与最终门判定/发布记录？** **F06（§3.7）: `F06_V16_COMPLETE_NO_EVALUATOR_DEFECT`；`evaluator_engineering_defect_found=false`；`formal_results_rerun_required=false`；12 anomaly 保留，不重跑。** **F05（§3.8）: 两门 PASS；OMP 机制 + batch 因果；B8 不重现 H；H↔D UNPROVEN；no remediation。** **F07（§3.9）: `R_B_PERFORMANCE_ABLATION=PASS`；fixed_1024 1.1632× [1.1305,1.1807]、2048 1.1817× [1.1608,1.2225]、4096 1.2006× [1.1259,1.3238] clear；natural 1.0784× [0.9403,1.1999] includes 1.0 → no clear speedup；overall 1.1164× [1.0190,1.1967]；replay 1.2115× [1.2015,1.2268]。** F04（§3.6，`VAE_NUMERICAL_QUALIFICATION=NOT_CLEAN`）。**最终门见 §6（FINAL_ACCEPTANCE.json）：17 PASS / 2 PASS_WITH_SCOPE / 1 PASS_WITH_DEVIATION / 1 FAIL_UNRESOLVED_REFERENCE_INCONSISTENCY / 1 NOT_CLEAN / 1 F06_V16_COMPLETE_NO_EVALUATOR_DEFECT；** `ENGINEERING_BLOG_READY=YES_WITH_SCOPE`；`FOUR_METRIC_SCIENTIFIC_VALIDATION=PASS_WITH_SCOPE`；`INT8_NUMERICAL_QUALIFICATION=NO_GO`；`VAE_NUMERICAL_QUALIFICATION=NOT_CLEAN`；`AMD_EDITORIAL_REVIEW_READY=NO`；`FULL_FIVE_METRIC_WSB=NOT_COMPLETED`。** Overall: engineering blog `GO_WITH_SCOPE`; full scientific qualification `NO_GO`。`BLOG_CLAIMS_AUDITED=PASS`；`GITHUB_PUBLISHED=PASS`；`REMOTE_VERIFIED=PASS`。**

## 8. 最终冻结记录与残余 caveats（历史审计：`analysis/f11_v16/drafts/v16_pending_inputs.md`）

- **最终记录已写定：** `FINAL_ACCEPTANCE.json`（snapshot 2026-12-27T21:22:42Z）是权威 23 门最终验收；`MISSION_STATUS.json` v3（`provisional:false`）与 `SCOREBOARD.md` 与之相同；`FINAL_FREEZE_DATE=2026-12-27T21:50:00Z`。此前“05:41:36Z 快照/ F09/F12 尚待”的语句已被取代，不再适用。
- **最终门计数 17 PASS / 2 PASS_WITH_SCOPE / 1 PASS_WITH_DEVIATION / 1 FAIL_UNRESOLVED_REFERENCE_INCONSISTENCY / 1 NOT_CLEAN / 1 F06_V16_COMPLETE_NO_EVALUATOR_DEFECT；** `BLOG_CLAIMS_AUDITED=PASS`、`GITHUB_PUBLISHED=PASS`、`REMOTE_VERIFIED=PASS`；`INT8_PRODUCTION_PERFORMANCE=PASS_WITH_SCOPE` 已接受（不是 F07 verdict JSON 字段，而是 FINAL_ACCEPTANCE 门）。无 IN_PROGRESS/PENDING。
- **最终六项 judgement：** `ENGINEERING_BLOG_READY=YES_WITH_SCOPE`；`FOUR_METRIC_SCIENTIFIC_VALIDATION=PASS_WITH_SCOPE`；`INT8_NUMERICAL_QUALIFICATION=NO_GO`；`VAE_NUMERICAL_QUALIFICATION=NOT_CLEAN`；`AMD_EDITORIAL_REVIEW_READY=NO`；`FULL_FIVE_METRIC_WSB=NOT_COMPLETED`。**Overall:** engineering blog `GO_WITH_SCOPE`; full scientific qualification `NO_GO`。
- **anchor / publication：** PUBLIC_DATA_SHA `f3e53b90f7a5350ce46adf1db0200e234e84d93b`；PR #58；manifest entries 1395；FINAL_FREEZE_DATE `2026-12-27T21:50:00Z`；MANIFEST_SHA256 recorded in REMOTE_VERIFICATION.json.manifest_sha256；REMOTE_VERIFICATION_SHA is REMOTE_VERIFICATION.json.expected_sha；PUBLICATION = PR #58 + final manifest/REMOTE_VERIFICATION.json。
- 门词汇从 v1.5（18 门）换到 v1.6（23 门）；不要把两套混在同一表。v1.5 旧句（B1 未跑、0.961738/step 210、1/24.66M 未定位、旧 fallback PER 单元格、旧 RTF selected 列、旧 VAE 11-input 14.83×）已被 V16 claim 取代，只作历史引用。
- `INT8_FORCED_REPLAY=PASS_WITH_SCOPE` 仅 R_exact-vs-B1；不得写成 B0 通过。`INT8_ACTIVATION_NUMERICS` 不是普通 FAIL 文案，而是 `FAIL_UNRESOLVED_REFERENCE_INCONSISTENCY`。
- `ENVIRONMENT_IDENTITY=PASS` 的 basis 仍是继承 v1.5 8/8；`ENVIRONMENT_LOCK.json` 未做 v1.6 fresh 8/8 recheck。
- `FIGURES_MANIFEST.json` 为 12/12（15:58Z）；`BLOG_CLAIMS_AUDITED=PASS` 已接受最终 claim ledger（106 claims，13 families，45 blocklist）。F06 的 cap8192/contextfill no fix 已由 F06 报告确认（V16-F06-07）。
- F10 `selected_v16_final` 派生等于 v15-native；如生产变更须重导。F08 继承证据要求“若生产变更则重跑”。
- F04 有未解决偏差（V0 两进程 17/51；V1 start2 cold-vs-steady 50/51；fallback PER 非确定）与新的 native 截断异常（B_p012_c1）；不得写 “VAE 全过/稳定”。
- **F06 的 verdict 不是普通 PASS**：必须写 `F06_V16_COMPLETE_NO_EVALUATOR_DEFECT`，`evaluator_engineering_defect_found=false`，`formal_results_rerun_required=false`；12 anomaly 仍保留、无 rerun；sensitivity 是 exploratory 新 evaluator 设计，未采用、非正式结果。不得写 “evaluator defect / 已修复 / 已排除异常”。
- **F05 两门 PASS 不是 remediation、不是 A_I8_full 已完成、也不是跨平台根因证明：** A_I8_full **NOT_COMPLETED**（timeout，F05-DEV-01）；A8 OOM 无 claim（F05-DEV-02）；只 length-ordered robust v2 exploratory 完成（F05-DEV-03；D_exact 4/50；anomaly31 h_triple 4/31 → 不重现 H）；历史 W7900D H↔D cause **UNPROVEN**；31 PER differences 仍在。不得写 “已修复 / batch8 重现 H / OMP 解释 H”。
- **F05 的验证范围窄：** OMP screen 1 candidate + holdout8；batch matrix focus8 + p065_orig8；missing_conditions = A_I8_full, A_I4_full, A_I2_full；无 50-slot batch2/4；单 seed0 greedy、单 GPU；batch-mode generated_tokens padded（用 valid_token_count）。
- **F07 的 PASS 不是 blanket speedup：** fixed_1024/2048/4096 与 overall/replay 的 CI 排除 1.0，但 **natural 1.0784× CI [0.9403,1.1999] includes 1.0 → no clear speedup**；fixed-budget groups 可 token/length divergence（equal-sequence n=0；equal-token subset n=40 描述性）；quant sub-stage 6.6567× 不是 end-to-end；single host；R_exact 未计时；无 BF16 对照；v1.5 F10 不 pool。`INT8_PRODUCTION_PERFORMANCE=PASS_WITH_SCOPE` 按 FINAL_ACCEPTANCE 已接受，但上述 scope 必须保留。
- **F07 的 incidents 已记录：** 0 design/scope deviations、0 exclusions；INC-F07-01 launch placeholder、INC-F07-02 bootstrap 不等 cluster、INC-F07-03 sampler gap、INC-F07-04 R_a_r2 zeros→r3 capture=False、INC-F07-05 host disk；31 jobs = 15 failed +15 r2 +1 r3；不得隐去 incidents，也不得把它们当数据丢失。

## 9. 证据入口（F 相对路径）

| 证据 | 内容 |
|---|---|
| `V16_F01_B1_RESULTS.md` | B1 构建/执行/数值/重放/计数器 |
| `V16_F01_REFERENCE_REPORT.md` | R_oracle 设计、2310 capture、126 matrix、残差 |
| `V16_F01_REFERENCE_EXTENDED.md` | 24.66M extended、残差定位、传播 |
| `V16_F02_DIVERGENCE_REPORT.md` | step 27、tie 修正、repeatability、3 条轨迹 |
| `V16_F03_B2_REPORT.md` | B2 与 NOT ADOPTED 决定 |
| `V16_F04_VAE_REPORT.md` | F04 完整配对、数值、重复性、timing、winner 稳定性、p105 RCA |
| `V16_F05_ASR_REPORT.md` | F05 ASR batch 1/2/4/8、OMP 环境隔离、holdout8、A_I1/A_I8/exploratory |
| `V16_F07_ABLATION_REPORT.md` | F07 R/B 消融、四组 speedup CI、replay、incidents、verdict |
| `V16_F06_NATIVE_REPORT.md` | F06 异常枚举、输入完整性、E0、敏感性、根因、verdict |
| `V16_F08_GRAPH_REPORT.md` | warmup-excluded graph 复算 |
| `V16_F10_REPORT.md` | F10 修复、cohort、validator、C1–C8 |
| `analysis/f01_v16/`, `analysis/f01_ref_v16/`, `analysis/f02_v16/`, `analysis/f03_v16/`, `analysis/f04_vae_v16/`, `analysis/f05_v16/`, `analysis/f06_v16/`, `analysis/f07_v16/`, `analysis/f08_v16/`, `analysis/f10_v16/`, `analysis/f11_v16/figures/`, `analysis/f11_v16/chart_data/` | 原始/汇总数据、脚本、图 |
| `BLOG_CLAIMS.md` | V16-* claim ledger |
| `FINAL_ACCEPTANCE.json` | 最终 23 门验收、counts、六项 judgement |
| `REMOTE_VERIFICATION.json` | 最终 remote verification 记录 |
| `analysis/f11_v16/drafts/v16_pending_inputs.md` | 已关闭的 pending 记录与不一致审计 |

*本文件是 FINAL / FROZEN 的 F11 最终报告（F04+F05+F06+F07 已集成；F09/F12 已完成）；不是 AMD 或作者背书；`FINAL_ACCEPTANCE.json` 为权威最终验收。*
