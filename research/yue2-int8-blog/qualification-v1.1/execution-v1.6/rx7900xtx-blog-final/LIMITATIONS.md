# LIMITATIONS — v1.6 残留不确定性、最终门与不可越界的结论（FINAL；F04–F07 已集成；F09/F12 已完成）

> **联合评测更新**　[RX 7900 XTX 生成与 8060S 评分的五项结果](../blog-review/README.md)已覆盖 384 个候选和 192 个选优。下文的四项范围与 Q3O 取消状态仅指 RX 单机任务。
> The [joint review](../blog-review/README.md) adds Windows-native R3 Q3O scores. The original RX-only acceptance decisions below remain unchanged.

> [公开复核说明](PUBLIC_REVIEW_ZH.md) · [中文工程稿](BLOG_DRAFT_ZH.md) · [当前验收](FINAL_ACCEPTANCE.json) · [复验回执](REMOTE_VERIFICATION.json)
> The 2026-12-27 freeze describes the GPU experiment. Public file hashes and CPU verification are versioned separately. Use the linked review for scope and read-only commands.

**Status: FINAL / FROZEN（2026-12-27T21:50:00Z）— F04、F05、F06、F07 已交并集成；证据 workstream 全部完成；F09/F12 已完成；`FINAL_ACCEPTANCE.json` 是最终验收。** **Campaign:** `YUE2-INT8-1.6-RX7900XTX-BLOG-FINAL` · **Evidence root:** F = `execution-v1.6/rx7900xtx-blog-final` · **Final freeze:** 2026-12-27T21:50:00Z.
**Gate source:** `F/FINAL_ACCEPTANCE.json`（snapshot 2026-12-27T21:22:42Z；23 gates、counts、六项 final judgements）为权威；与 `MISSION_STATUS.json` v3（provisional:false）、`SCOREBOARD.md` 一致。F04 verdicts 取 `V16_F04_VAE_REPORT.md` §0；F06 取 `F06_V16_VERDICT.json`；F05 取 `GATE_VERDICTS_F05.json`；F07 取 `V16_F07_VERDICT.json`。** `F/FINAL_ACCEPTANCE.json` 是 v1.6 最终验收；最终 anchor 为 `f3e53b90f7a5350ce46adf1db0200e234e84d93b`（PR #58，manifest entries 1395）。

本文件列出审阅者应看到的所有限制。`BLOG_CLAIMS.md` 给出可写 claim；`analysis/f11_v16/drafts/v16_pending_inputs.md` §7 给出不一致清单。

## 1. 证据基础与适用边界

- **v1.6 没有新的 384 全量生成。** 六个核心 F ledger 与 v1.5 E 字节相同（`V16-SCOPE-03`）；384 条 B0 生成、native-PER 四指标、RTF 都来自继承的 v1.5 数据并复算。B1/B2 没有任何 384 生成/质量结果；不得把 384 音频/评分归给 B1/B2。
- **单机、单 campaign。** 一张 RX 7900 XTX 24 GB、一个 Windows/WSL2 主机、一个 ROCm 10.1 栈、一组冻结协议；没有第二台机器复现，没有跨 GPU 等价性。
- **没有同机 BF16 对照、没有新的 listening study、没有新 demo。** 不能作 INT8 vs BF16 的速度、质量、非劣判断。
- **不是 AMD 认证，不是作者认可，没有 upstream merge。** PR #58 是最终验证稿（content anchor `f3e53b90f7a5350ce46adf1db0200e234e84d93b`），不是 AMD/作者背书。
- **四指标范围。** PER、SongBench、MuQ-MuLan、AllMusicCaps，候选 384×4=1536、选优 192×4=768；**Q3O 0/384 `CANCELLED_BY_USER`**；不是五指标 WildSongBench。
- **F04、F05、F06、F07 均已交；证据 workstream 全部完成，只余 F09/F12。** F04 是 24 prompts / 48 real latents / 96 arms 的配对验证，**不是全 384 的新质量表**；正式 384 四指标基线仍是继承的 v1.5 native-PER 数据。F05 是 single-machine ASR 诊断（16 env conditions + focus8 batch matrix + 50-slot anomaly set），**不是 384×4 重评、不是 remediation**。F06 是 12 个 native ASR 异常槽的审计 + exploratory 敏感性，**不是新 evaluator、不是重跑**。F07 是 single-host R_legacy-vs-B 消融（76 pairs / 152 rows；不是 384 生成、不是 BF16、不 time R_exact）。
- **F04/F05/F06/F07 未带来生产变更，也无 remediation。** B0 生产保持；VAE 的 V0/V1 是审计对照；F05 未改 frozen PER、31 个 PER differences 仍在；F06 未改 native PER 记录、未改选优；F07 未改 B0 kernel、未新生成 384 首歌曲。

## 2. 最终门状态（23 门；FINAL_ACCEPTANCE.json）

| 项 | 状态 | 影响 |
|---|---|---|
| F04 VAE | **已交付**：`VAE_COMPLETE_PAIRING=PASS`；`VAE_NUMERICS=PASS`；`VAE_REPEATABILITY=PASS_WITH_DEVIATION`（V0 两进程 17/51）；`VAE_WINNER_STABILITY=NOT_CLEAN`；`VAE_NUMERICAL_QUALIFICATION=NOT_CLEAN`（PCM24 0/51 + new anomaly/winner flip）。`V16_F04_VAE_REPORT.md` 已交 | 数值阈值 PASS 但不是 clean qualification；V0 两进程覆盖仅 17/51；native 1/24 flip (prompt 12) + fallback 6/24；详见 §7 与 V16-F04-01..12 |
| F05 ASR | **已交付**：`ASR_BATCH_CAUSAL_EXPERIMENT=PASS`；`ASR_ENVIRONMENT_ISOLATION=PASS`（GATE_VERDICTS_F05；15:50Z） | 两门 PASS 是单机诊断证据，**不是 remediation、不是 A_I8_full 完成、不是 H↔D 跨平台根因证明**；A_I8_full NOT_COMPLETED；见 §9 与 V16-F05-01..16 |
| F06 native anomaly | **已交付**：`NATIVE_PER_ANOMALY_AUDIT = F06_V16_COMPLETE_NO_EVALUATOR_DEFECT`；`evaluator_engineering_defect_found=false`；`formal_results_rerun_required=false`；12 anomaly slots（8 截断 + 4 空） | **不是 evaluator engineering defect；冻结 384×4 native PER 记录不变；无 384×4 rerun；异常保留、未过滤**；详见 §8 与 V16-F06-01..14 |
| F07 R/B ablation | **已交付**：`R_B_PERFORMANCE_ABLATION=PASS`（V16_F07_VERDICT.json；21:10Z）；76 pairs / 152 rows；152/152 dispatch | fixed 1024/2048/4096 clear；**natural CI includes 1.0 → no clear speedup**；overall 1.1164×；replay 1.2115×；详见 §10 与 V16-F07-01..16 |
| INT8_PRODUCTION_PERFORMANCE | **PASS_WITH_SCOPE**（FINAL_ACCEPTANCE 已接受） | F07 fixed 1024/2048/4096 + overall + replay clear；**natural CI includes 1.0**；single host；R_legacy-vs-B only |
| F09/F11/F12 | **已完成**：FINAL_ACCEPTANCE（23 门）、claim audit（BLOG_CLAIMS_AUDITED=PASS）、publish（GITHUB_PUBLISHED=PASS）、remote verify（REMOTE_VERIFIED=PASS）；**12 图 12/12 已存在**（manifest 15:58:18Z） | 最终 23 门快照、最终 gate counts、content anchor `f3e53b90f7a5350ce46adf1db0200e234e84d93b`、manifest entries 1395 |

**最终门计数（23 门）：17 PASS / 2 PASS_WITH_SCOPE / 1 PASS_WITH_DEVIATION / 1 FAIL_UNRESOLVED_REFERENCE_INCONSISTENCY / 1 NOT_CLEAN / 1 F06_V16_COMPLETE_NO_EVALUATOR_DEFECT。** `INT8_NUMERICAL_QUALIFICATION=NO_GO`；`VAE_NUMERICAL_QUALIFICATION=NOT_CLEAN`；`FOUR_METRIC_SCIENTIFIC_VALIDATION=PASS_WITH_SCOPE`；`ENGINEERING_BLOG_READY=YES_WITH_SCOPE`；`AMD_EDITORIAL_REVIEW_READY=NO`；`FULL_FIVE_METRIC_WSB=NOT_COMPLETED`。** Overall:** engineering blog `GO_WITH_SCOPE`; full scientific qualification `NO_GO`。

## 3. 数值验证限制（F01–F03）

- **没有 blanket INT8 numerical PASS。** 阈值不变；没有候选同时通过 R_exact 与 R_oracle：B0/B1 对 R_oracle 的 scale 与 dequant FAIL（25 codes main / 143 extended；scale 5.3476e-3 / 7.51879e-3；dequant 7.6851e-4 / 2.21836e-3），B2 对 R_exact 与 forced replay FAIL。最终门 `INT8_ACTIVATION_NUMERICS=FAIL_UNRESOLVED_REFERENCE_INCONSISTENCY`。数字是**参考语义冲突**，不是已修复。
- **R_exact 作为 “single-RNE contract” 不成立。** 它的 torch `float64→float32→bfloat16` double rounding 在 2310 capture 上 64 rotated values → 25 code 差；R_oracle 才是独立 single-RNE 参考。不得用 “修正参考 0/6.16M” 的旧句掩盖这点；旧 FAIL 仍然保留。
- **B1 的 PASS 仅对 R_exact-as-implemented。** B1 == R_exact 在 2310 capture、extended 24.66M、126 matrix、9,435-step replay（1.0 / 0.0）以及 3 条独立轨迹（29,245 步）成立；但它对 R_oracle 不通过。**不得写 “B1 数值精确”、“B1 通过 oracle”、“B1 采用”。**
- **B1 未采用、B2 未采用；B0 生产保留。** B1 只作为候选证据；B2 虽对 R_oracle 精确，但对 R_exact 25 code / scale 0.005319 / dequant 7.685e-4，forced replay top1 0.973079、relL2 0.061319、254 mismatch；两者均未采用。
- **R_oracle 的边界：** 它不 import torch、不调 HIP，只做 CPU exact math；**没有 R_oracle 的 logits 全轨迹 replay**（对 full forced replay 的 oracle 判定 unmeasured）；B1 对 oracle 的 GEMV/forced replay 也 unmeasured。B2 没跑 independent trajectories/repeatability，没跑 extended capture。
- **残差定位的边界：** 1/24,657,920 的 module/element 已定位（`V16-F01-08`）；但 propagation 只测到 immediate module GEMV 输出（199/2048），没测 logits；extended capture 没有独立 repeat capture（只复现了 v1.5 aggregate 与 kernel emulation 的全码）。
- **step 27 的边界：** diagnostic capture 只覆盖 steps 0..30 与 726..730，不是完整 per-layer 全轨迹；step 34 第二 trigger 未定位；反向 intervention（R 加 B0 的 step27）没跑；两个 intervention 作业 exit 1（成功注入后 post-run bug），数字是从完整 logits 离线恢复；修好的路径没重跑。
- **126-case synthetic matrix 只覆盖给定固定 seed 的 126 个 case / 403,968 codes / 3,156 blocks**；2 个 code 差（随机 stress），dequant 5.8045e-4 FAIL；不是全覆盖证明。
- **动态 per-instruction DOT4 计数未测**；只有静态 16 条 `v_dot4_i32_i8` 与设备 kernel launch/block 计数。不得叫 WMMA；不得把静态计数当动态。
- **B1/B0/B2 的对比不是全 384 的数值验证**；forced replay 只在 9,435 步 B_p187_c0 与 3 条指定独立轨迹上；不代表输出质量。

## 4. 重复性、轨迹与 tie 的限制（F02）

- **重复性只在同一条 9,435 步序列、同一配置**：三个独立进程 R/B0/B1 与 primary 逐位相同；没有多 seed / 多温度 / 多数据集的重复性研究。
- **独立轨迹的 B0 臂没有跑**（F02 报告时 B0 arms 仅以 priority 850 排在 F04 后）；独立结论只有 R_exact-vs-B1。
- **tie 语义**：strict canonical `np.argmax` 是 primary；tie-aware 0.9885533 只是描述性，仍 <0.99；526/9,435 步 ref margin=0；105 个 strict mismatch 是等 max 的 tie。旧 0.961738/step 210 是 top_rows/argpartition 排序 artefact，只能作历史。不能把 tie-aware 替代 strict gate。
- **step time medians 不是 benchmark**：单个 worker、单一轨迹；B1 是 audit build，没做 clean-build timing repeat；不得把 step median 当端到端性能结论。

## 5. F08 Graph 的限制

- **hook 级，不是硬件计数器。** 源级 in-worker hook（digest c090b684…, pid 567494），不是 device-side hardware counter，也不是 rocprof trace；无 kernel 级 topk 计数；无动态 DOT4 计数。
- **warmup 口径必须说清：** 19 requests / 43,701 AR / 1,216 NAR 含 1 个 `f02_warmup`；正式 headline = **18 / 42,547 AR / 1,152 NAR**。不要把含 warmup 数当 formal。
- **继承 v1.5 instrumented worker、v1.6 只 CPU 复算**，因为生产路径未变（B0 保持）；如果 F09 有任何生产变更，必须重跑 F08 回归。F04/F05/F06/F07 已交付且无生产变更。
- **不重置生产决定：** 图计数证明的是执行路径与 replay 数，不证明“质量更好”或“全模型无损”。

## 6. F10 数据修复与 RTF 限制

- **189 vs 110 vs 55 不可混：** 189 = 错误 fallback PER cells（96 c0 + 93 c1；189/192 行；3 个真 tie）；55 = fallback→native winner flip prompts（不变）；110 = selected-slot identifiers 对称差（55 out + 55 in；交集 137、union 247）。**110 不是 110 次 flip；189 不是 189 次 flip。**
- **`winner_v13_w7900d` 只从 v1.5 继承**，F 无 v13 candidate-score ledger，未重算；其余 winner 列从 source 表推导。
- **`selected_v16_final` 是派生的，当前等于 `selected_v15_native`**（因为没有采用生产变更）；若改变生产/候选表必须重新推导；不得当成“v1.6 独立选优”新结果。
- **F10 没有新的计时**：RTF 来自继承的 v1.4/v1.5 单次生成 ledger（每槽 1 行）；无 pre-registered RTF CI。F11 的 RTF CI 是 prompt-cluster bootstrap 的 descriptive 派生区间，不是预注册 WSB CI。
- **RTF 是离线 `client_wall_s/audio_seconds`**（请求提交→响应完成），不是 streaming、TTFA、全双工或稳态 SLA；包含 HTTP 传输。
- **cohort 变化不是速度：** 0.93122142→0.92740219 是 55 个 evaluator-driven flip 的组成变化；同一 client_wall_s 台账。
- **calibration 摘要量：** 旧 v1.5 manifest 与 SHA（`MANIFEST_SHA256.txt`, `PUBLICATION_MANIFEST.json`）是 v1.5-path，未覆盖 v1.6 新文件；旧 hash `b3aaf4…`/`88fe4a…` 已被 F10 新值取代。**F12 需要重建 manifest 并 re-verify。**
- **分母纪律（C1）：** 3.54% 是 audio 分母，3.77% 是 client wall，decode+write 3.84% 是 client wall；不能把 3.84% 写成 audio。VAE 计时：v1.6 F04 是 **14.60×**（48 real latents；V0 1644.677 s → V1 112.619 s；V16-F04-05）；v1.5 11-input 14.83× 仅历史。二者都是同一 Legacy VAE 的 fixed-latent steady-state，不是 independent decoder、不是整曲加速。

## 7. F04 VAE 限制（已交付；V16-F04-01..12）

- **范围限制：** F04 的 V0/V1 配对是 24 prompts / 48 real latents（+3 boundary = 51 inputs）/ 96 arms，**不是全 384**；selected 来自 pre-v1.6 证据、解码前冻结；不得把 F04 的 PER delta 当 population 质量估计。
- **数值阈值 PASS 不是 clean qualification：** 51/51 通过 8 项继承阈值（worst max_abs 1.908e-4、NRMSE 3.502e-6、SNR 109.11 dB），但 **V0↔V1 PCM24 bit-equal 0/51、FP32 0/51**；PCM24 mismatch fraction median 0.651（0.457–0.742），max LSB24 1600；boundary PCM24 eq false。**不能写 bit-identical / lossless / non-inferior。**
- **重复性偏差：** V1 51/51 两进程×5 steady 逐位一致；**V0 只有 17/51 有两进程证据**（8 v1.5 anchors + boundary3 + 6-new），**34/51 单进程**，literal all-input two-process requirement **未满足** → `VAE_REPEATABILITY=PASS_WITH_DEVIATION`。V1 start2 cold-vs-steady 50/51（B_p029_c1）；8 anchors 在 sha 相等后复用；addendum1 把 V0 start1 reps 1→5（+94 min）。
- **winner 不稳定：** native 1/24 flip（prompt 12：V0 31.35/33.45 → c0；V1 31.35/29.07 → c1；margins 2.10/2.28 pp），由 V0-c1 **新的 4/4 4096-token truncation B_p012_c1** 驱动；fallback 6/24 flips（71,75,103,105,114,149），新 truncation B_p071_c0。self-repeat noise 0.000 pp（4 repeats text 全同）→ flips **超出 repeat noise** → `VAE_WINNER_STABILITY=NOT_CLEAN`。
- **p105 RCA：** 635.499% 是 v1.4 fallback 的 4/4-truncation 离群（V1-c0 fallback 8,217 edits）；V0 fallback 48.18%（623 edits）无截断；native 无 p105 异常、无 flip（28.77% → 29.47%，+0.70 pp）。同一 V0 audio 的 fallback 在 v1.5 supplement 为 19.799%、v1.6 为 48.18%（3/8 anchors 相等、5/8 不同）→ fallback PER 跨 run/batch 组成不稳定；不能把 635.499% 当质量变化，也不能在 evaluator 之间混比。
- **4-metric 差异很小但不是等价证明：** SongBench mean Δ +0.00059（max 0.01318）、MuQ-MuLan −0.00012（max 0.01011）、AllMusicCaps −0.00008（max 0.00262）；无同机 BF16/non-inferiority 设计。
- **timing 边界：** 14.60× 是同一 Legacy VAE 的 fixed-latent steady-state（48 real latents；V0 1644.677 s → V1 112.619 s）；V0 cold sum 3529.3 s vs V1 156.2 s；不是 independent decoder、不是整曲加速，不是 384 重跑。V0 user_db 280→1000 records；V1 0；actual per-launch solver names 未 trace。
- **未测/缺口：** 剩余 34/51 V0 输入的第二独立进程（估计 +75–90 min，未跑）；WDDM 未重新采样（v1.5 证据沿用）；V1 fallback 未独立重评（以 identity proof 复用 frozen v1.4 fallback）；V2、default VAE out of scope；无 driver-level solver trace。
- **incident/偏差：** disk-full 重启、fallback_per 3600s timeout 后 `_r2` 继续、orphan probe 被杀、native_per exit_code=1 仅为 wrapper `tail | cut` artifact（输出 192 行完整）；无科学数据丢失；见报告 §8。
- **门结论：** `VAE_NUMERICS=PASS`（阈值）、`VAE_WINNER_STABILITY=NOT_CLEAN` → `VAE_NUMERICAL_QUALIFICATION=NOT_CLEAN`（报告 code `NOT_CLEAN_NUMERIC_PASS_PCM24_RULE_NOT_SATISFIED`）。

## 8. F06 native ASR 异常审计限制（已交付；V16-F06-01..14）

- **范围：** F06 是 frozen 1536-row / 384-slot native PER ledger 中 **12 个异常槽**（8 个 4/4 截断 + 4 个空）的审计 + exploratory 敏感性；**只覆盖 12 槽**（其余 372 槽不在敏感性实验），不是全局重评，不是新 evaluator，不是正式 384×4 重跑；未重算 4 指标表。
- **异常保留：** 32 truncated repeats + 16 empty repeats 仍在 frozen native PER 中；selected 含 2 个 4/4 截断（B_p103_c0、B_p139_c1）+ 1 个 empty（B_p120_c0）；**all-384/selected-192 的 native 均值仍不是质量估计**。不得写 “已修复 / 已排除异常 / 质量提升”。
- **verdict 的准确写法：** `F06_V16_COMPLETE_NO_EVALUATOR_DEFECT`，`evaluator_engineering_defect_found=false`，`formal_results_rerun_required=false`；**不是通用 PASS**，不是 “F06 证明 native PER 没问题”。审计通过的是 frozen 输入/预处理/prompt/归一化/音素/评分路径 384/384 + 48/48 E0 重放；这些对已测试路径成立，不是对所有可能 evaluator 行为的证明。
- **因果归类的边界：** 8 个是 deterministic greedy repetition loops，4 个是 4-token `language None<asr_text>` 空回答（非静音，RMS −18.0..−14.7 dBFS）；内容只是 descriptor contributor（5/8 loop phrase 在参考歌词；p090 generation-truncated at 360 s），不是独立 cause；5 个非异常全局语言不匹配**未调查**；无听评/再生成内容分析。
- **E0/敏感性重复性：** E0 48/48 字段一致（deterministic greedy，seed 0）。敏感性每 variant 只 **1 repeat**，不是 repeatability 研究；seg30/seg60/ctx30 的 chunk 拼接是简单 space join；只测 12 槽；无 384×4 global rerun；外推的成本估计基于单次测量（seg30 2.36 h、seg60 1.60 h、force-language 0.87 h、repetition stop 1.05 h、cap8192 1.51 h），未发动。
- **敏感性不是修好的 evaluator：** 30 s chunking（all12 2.1785→0.3040；10/12 better）、forced language（4/4 empties 恢复）、repetition stop（trunc8 2.573→0.657，mixed）都是**新的 evaluator design**，会改输出/选优；没有采用；采用必须全 384×4 rerun + 选优与下游重算。cap 8192/contextfill 不修（8/8 仍 length；micro 2.573→4.944→7.068）→ 不要采用。
- **未做/未测：** 无 full 384×4 重测；无 WDDM 重新采样（F06 不需）；无 full transcript 发布；无 `S4B min_count=3`（因为没有 fallback 到 length）；实际 per-launch solver not traced（F04）。

## 9. F05 ASR inner batch 与环境隔离限制（已交付；V16-F05-01..16）

- **范围：** F05 是 RX 7900 XTX 上的 single-machine 诊断：16 个 fresh-process env conditions（screen 仅为 B_p065_c1）、focus8 的 inner batch matrix（8 slots）与 50-slot formal anomaly set（A_I1_full）；**不是 384×4 全量重评，不是 remediation**。31 个 cross-platform PER differences 仍在，frozen 数字未改。
- **OMP 证据的边界：** `OMP_NUM_THREADS` 的充分+必要是在 1 个 candidate（B_p065_c1）+ pre-registered independent holdout8 上验证的（8/8 D_exact），**不是 31/50 全异常集**；holdout8 没有 probe-env counterfactual（不需要以过判据）；无 W7900D host，**H↔D 的 historical cause 仍 UNPROVEN**；不能写 “OMP 解释 H”。
- **机制是一个已测观察：** OMP 使 torch-CPU STFT log-mel float32 max abs 1.19e-7 级差、bf16 后 26/4,236,672 元素差（max 4 int16），prompt/mask/waveform 相同；first greedy divergence index 101（margin 0.0 vs 0.25）；只在这一个 candidate 上直接展示；不是对所有槽或所有 env 的完整因果图。
- **inner batch 证据的边界：** 2/4/8 各改变 7/8 focus8 槽（mean Δper −1.73/−5.32/−5.03 pp；max abs 32.69/33.17/33.17；near-tie margins 0–0.5）；focus8 不是全 50 槽；B8 只额外测 p065_orig8；**无 50-slot batch2/4 矩阵，A_I2_full/A_I4_full/A_I8_full 均缺失（missing_conditions）**；outer size 仅在两个对照条件中被证明不独立（OUTER1_INNER8==B1；OUTER4_INNER8==B4）。
- **B8 不重现 H：** focus8 与 p065_orig8 的 h_metric_exact 0/8、h_triple_exact 0/8；只有 B_p065_c1 的 per+edits 与 H 相同（42.8023%, 446）但 hyp_phonemes 986≠999；B8 是 feasible（232 s、无 OOM）但 outcome 是第三个结果。**不得写 “batch8→H” 或 “H 已复现”。**
- **A_I8_full 无结果：** pre-registered-order A_I8_full **NOT_COMPLETED**（timeout budget；F05-DEV-01）；A_I8_len_ordered_exploratory **OOM**，无 claim（F05-DEV-02）；只有 lead-approved length-ordered robust v2 exploratory 完成（F05-DEV-03）：D_exact 4/50、changed 33/50、per==H 14/50、h_triple 13/50、h_metric 6/50；anomaly31 h_triple 4/31、per==H 5/31、changed 23/31。**exploratory，非 confirmatory；不能当作预注册 A_I8_full 的结果。**
- **A_I1_full：** 50/50 D_exact、4281.7 s、200 calls，是 formal anomaly set 的完整复现；但它只是 50 槽（含 anomaly31 与 controls），**不是全部 384**；31/50 对 H 的 PER 仍不同。
- **语义与统计边界：** 全部 greedy seed0、4 repeats；单 GPU、单机；batch-mode generated_tokens 是 padded batch 宽度（如 587），必须用 valid_token_count，不能与 H per-slot tokens 比较；无新 seed sweep / CUBLAS_WORKSPACE_CONFIG 全矩阵；无跨机器重复。
- **没有 remediation：** 无 full 384×4 PER rerun；31 differences 保留；v1.5 ASR_REPRODUCIBILITY_RESOLVED=PASS_WITH_SCOPE 不是已修复；没有新 production change。

## 10. F07 R/B 消融限制（已交付；V16-F07-01..16）

- **范围：** F07 是 single-host、单 RX 7900 XTX 的 R_legacy→B（B0 production fused `quantize_act_h128`）预注册 performance ablation；76 pairs / 152 rows；固定预算 1024/2048/4096、natural 24、fixed-trajectory replay 8。**不是新 384 全量生成、不是 BF16 对照、不是 R_exact 计时、不是 production change。**
- **不能把 F07 PASS 写成 blanket speedup：** fixed_1024/2048/4096 与 overall stratified/replay 的 CI excludes 1.0；但 **natural 1.0784× CI [0.9403,1.1999] includes 1.0 → no clear natural-length speedup demonstrated**；overall 是 group-stratified，不是 pooled primary endpoint。任何「always faster / 全部场景加速」的表述都违反 pre-registered rule。
- **token/length comparability：** fixed-budget groups 可 token/audio divergence（tokens_equal 0/76；abc_equal 6/20,8/20,5/12,0/24；natural Δtokens +264.8、Δaudio +5.672 s）；equal actual-token subset 仅 n=40 descriptive（1.1657×）；equal actual-sequence n=0；fixed-trajectory replay 是唯一的 length-controlled isolation。不得把 fixed-budget ratio 写成 token-matched。
- **instrumented sub-stage 不是 end-to-end：** quant step 6.6567×（11.804→1.773 ms）, GEMV 1.0271×（5.959→5.802 ms）来自 separate instrumented pass（n=256）；timed latency 来自 uninstrumented pass；quant 6.66× 不能当整模型/RTF 加速；top1 agreement 0.9769 仅 diagnostic，numerics 由 F01/F02 负责。
- **semantics/caches：** cache state 被记录、未 equalise（ar cache hit inferred 40/152；capacity 随 prompt prefix+budget 变）；warmup 是 1024 形状对所有 session；prefill_seconds 服务端报 0.0（含在 phase seconds）；`R_exact` 未计时；v1.5 F10 23-pair 未 pool；新数据全部 v1.6。
- **memory/温频：** server peak mean/max R 21035/25892 MB、B 20919/26436 MB；Windows counter coverage 142/152（10 null，不补零；1s 粒度）；dedicated peak means 21.02 vs 20.93 GB、shared peak max 4.78 GB（不算 VRAM）；**temperature/frequency NOT AVAILABLE（null）**；无温度/功耗 claim。
- **deviations/incidents：** design/scope deviations **0**，pairs/rows excluded **0**，no optional stopping/replacements。5 记录：INC-F07-01 初 15 jobs 因 `${...}` placeholder bug 0 rows（已修/resubmit）；INC-F07-02 bootstrap unequal clusters 修复（同 seed/estimand）；INC-F07-03 sampler gap 10 rows null；INC-F07-04 R_a_r2 capture=True 的 instr q/g=0，R_a_r3 capture=False 重跑，timed pass 不变；INC-F07-05 host disk wall only。31 jobs=15 failed+15 r2+1 r3；**不得隐去，也不得说数据丢失**。
- **`INT8_PRODUCTION_PERFORMANCE` 已被 FINAL_ACCEPTANCE 接受为 PASS_WITH_SCOPE，不是 `V16_F07_VERDICT.json` 的字段。** 不得写 plain PASS/all-green；必须带 natural CI includes 1.0、single host、R_legacy-vs-B only 的 scope。

## 11. 质量数字的统计与测量限制（继承 v1.5 native-PER 四指标）

- **单 campaign、单数据集**：192 prompts（94 zh / 98 en）×2 = 384；没有外部验证集、没有第二机器重复。
- **全 384 micro PER 不是质量估计**：包含保留的 native ASR 截断循环（最高 B_p135_c0 1339.6%）、4 个空转写候选、3 个 PER>100%；选优 192 也只是描述性。
- **native ASR 异常：** 8 个候选 4/4 截断（32 repeats）、4 个候选空转写（16 repeats）、selected 中 2 个 4/4 截断（B_p103_c0、B_p139_c1）；全部保留、未过滤。
- **生成侧：** 376/384 ABC、378/384 semantic 自然 EOS；10 个候选命中至少一个 cap；selected 2 个（B_p113_c1, B_p164_c1）；不得写 “all 384 EOS/EOS”。
- **选优是四指标选优**（Q3O 缺）；描述性均值/CI 不外推为 population estimate；bootstrap 不是显著性/非劣检验；未做多重比较校正。
- **无人工听评、无 BF16 对照、无偏好 claim。**
- **winner flip：** 55/192 fallback→native（79/192 vs v1.3）；这是 PER evaluator 协议差异的后果，不是音频变好；不能当质量提升。
- **native vs fallback 非 transcript-equivalent**：text exact 4/384；native better 360, worse 17, equal 7；PER exact 7/384。不能混用、不能叫 evaluator 等价。
- **Q3O 缺失**：0/384；不得做五指标、1920/960 或任何 Q3O 均值；`WSB_1920_PASS` / `SELECTED_960_PASS` 的 v1.5 FAIL 保留。
- **隐私：** 公开包不含 transcript 文本、歌词、音频、token；只给 hash/长度/计数。

## 12. ASR/native 与 v1.5 历史边界（F05 已交付）

- v1.5 的 native PER 是 **vLLM 0.36.0+rocm101**（Py3.14），不是 0.19.1；0.19.1 在 ROCm 10.1 无 wheel；sequential max_num_seqs=1，kv cap 2.5e9，sdk prompt，greedy 4096。
- v1.5 ASR 跨平台归因（patch 0011 batch 8→1 + near-tie）只是 v1.5 结论，**未被 F05 证实**：F05 证明 OMP_NUM_THREADS 是单机 D↔E1-type 的充分+必要变量（16 conditions；holdout8 8/8 D_exact），inner batch 是真实 causal knob（2/4/8 改 7/8 focus8），但 **B8 不重现 H**（h_metric 0/8; h_triple 0/8），**A_I8_full NOT_COMPLETED**（timeout），A_I8_len_ordered_robust 仅 exploratory 且不重现 H；**历史 W7900D H↔D cause UNPROVEN**；**no remediation**；v1.5 没有完成 env 逐变量隔离 / 单配置 384×4 重跑。
- v1.5 的 `ASR_REPRODUCIBILITY_RESOLVED=PASS_WITH_SCOPE` 不是 remediated；不是“两个 ledger 可比”。
- v1.5 native PER PASS 的 scope 是 1536/1536，384/384 all-4-identical；但它不是 transcript-equivalent 于 fallback。
- **F06 已交付（原未决解除，V16-F06-01..14）：** `F06_V16_COMPLETE_NO_EVALUATOR_DEFECT`；`evaluator_engineering_defect_found=false`；`formal_results_rerun_required=false`。8 个 4/4 截断是 deterministic greedy repetition loops，4 个空是 4-token `language None<asr_text>`（非静音）；输入 384/384 PASS，E0 48/48 字段一致；无 evaluator engineering defect，**无 384×4 rerun**；异常仍保留在 frozen native PER 中。**F05 已交付（§9）；F07 已交付（§10）；F09/F12 已完成（FINAL_ACCEPTANCE.json）。**

## 13. Q3O 限制（CANCELLED_BY_USER）

- 用户决定（2026-12-27T02:38:51Z）：因显存不足取消全部 Q3O 工作；`CANCELLED_BY_USER`；0/384；证据归档、不补零、不再进行 Q3O 工作。
- 不得给 Q3O 分数、均值、选优或五指标结论；不得借 W7900D Q3O 分数。
- 容量证据（13/35 load、disk store 等）是 v1.5 历史；不是 Q3O 完成证据。

## 14. 溯源、版本与复现限制

- **v1.6 FINAL_ACCEPTANCE 已存在（`FINAL_ACCEPTANCE.json`，snapshot 2026-12-27T21:22:42Z）；`MISSION_STATUS.json` v3（provisional:false）与 `SCOREBOARD.md` 同为 final。** 顶层最终稿（`FINAL_REPORT_ZH.md` 等）已交付；本文件是 F11 FINAL 文档集的 limitations。
- **MISSION_STATUS 05:41:36Z 旧快照已被 v3 最终状态取代**：最终计数 17 PASS / 2 PASS_WITH_SCOPE / 1 PASS_WITH_DEVIATION / 1 FAIL_UNRESOLVED_REFERENCE_INCONSISTENCY / 1 NOT_CLEAN / 1 F06_V16_COMPLETE_NO_EVALUATOR_DEFECT 已写入 `FINAL_ACCEPTANCE.json` 与 `MISSION_STATUS.json`。
- `ENVIRONMENT_IDENTITY=PASS` 的 basis 是继承 v1.5 8/8；`ENVIRONMENT_LOCK.json` 自述不是 v1.6 fresh 8/8 recheck。无 v1.6 fresh 8/8 主张。
- F 图 **12/12** 已存在（`FIGURES_MANIFEST.json` updated 2026-12-27T15:58:18Z；86 files；58 chart_data；3 plot scripts）；`BLOG_CLAIMS_AUDITED=PASS`、`GITHUB_PUBLISHED=PASS`、`REMOTE_VERIFIED=PASS`；`FINAL_ACCEPTANCE.json` 与 `REMOTE_VERIFICATION.json` 记录 final。
- 状态文字有 stale 项（“F11 figures2/3/4/12”；F04/F05/F06 in progress）；实际 12/12（15:58Z）、F07 已交（21:10Z）；F06 的 cap8192/contextfill no fix 已由报告确认（V16-F06-07）；以文件系统与报告为准。
- 部分数据（完整音频、latent、token、日志、模型权重、runtime）只在本地；公开包仅 hash/manifest/汇总；不能逐位重跑生成。
- 权重 CC BY-NC 4.0（非商用）；不是法律意见；联合发布前需作者/AMD 法务确认；官方 demo 是作者 demo，不是本机测量。

## 15. 审阅者可能提出的反对意见（预先列出）

1. **“数值门 FAIL 了，为什么还叫 qualification？”** → 这是最终工程评审文档，不是 full scientific qualification；`INT8_NUMERICAL_QUALIFICATION=NO_GO`；四指标 `FOUR_METRIC_SCIENTIFIC_VALIDATION=PASS_WITH_SCOPE` 仅限继承数据。
2. **“R_oracle 是不是把参考改成自己的了？”** → R_oracle 是独立 exact 实现（不 import torch、不调 HIP），有 Fraction/整数验证；阈值未改；旧 FAIL 保留；语义冲突公开报告。
3. **“B1 不是通过了吗？”** → B1 只对 R_exact-as-implemented 逐位一致；对 R_oracle 不通过；B1 未采用，B0 仍是生产。
4. **“B2 对 oracle 精确，那是不是更对？”** → 是 oracle-exact，但它对 R_exact 与 forced replay 失败；不能改写已冻结的判定；未采用；采用需全量 384 重生成。
5. **“F04 不是通过了吗？为什么 VAE_NUMERICAL_QUALIFICATION=NOT_CLEAN？”** → F04 numeric thresholds PASS 51/51，但 PCM24 0/51、native winner flip prompt 12 → `VAE_WINNER_STABILITY=NOT_CLEAN`；`VAE_REPEATABILITY=PASS_WITH_DEVIATION`（V0 两进程 17/51）。numeric PASS 不是 clean PASS。
5b. **“F04 能替代 384 全量质量表吗？”** → 不能：F04 是 24 prompts / 48 real latents 的配对验证（96 arms），不是 384 新生成/新质量基线。
5c. **“F09/F12 后来怎样了？”** → F09/F12 已完成：`FINAL_ACCEPTANCE.json` 与 `REMOTE_VERIFICATION.json` 记录最终验收与 remote verification；F07 已交。
5h. **“F07 PASS 是不是所有场景都加速？”** → 否：fixed 1024/2048/4096 与 overall/replay 的 CI excludes 1.0，但 **natural 1.0784× CI [0.9403,1.1999] includes 1.0 → no clear speedup**；fixed-budget 非 token-matched；single host；R_legacy-vs-B only（V16-F07-05/06/14）。
5i. **“F07 的 quant 6.66× 不就是整机加速吗？”** → 否：6.6567× 是独立 instrumented sub-stage 的 quant step ratio；timed end-to-end 是 1.1632–1.2006×（fixed）/1.1164×（overall）/1.2115×（replay）；不是 RTF/whole-model claim（V16-F07-07/08/16）。
5j. **“F07 改了生产吗？”** → 没有：R_legacy vs B（B0 production quantize_act_h128）；R_exact 未计时；无 384 重生成、无 BF16（V16-F07-09）。
5e. **“F05 两门 PASS，是不是 ASR 问题解决了？”** → 否：只是 single-machine 诊断；31 个跨平台 PER 差异仍在；H↔D cause UNPROVEN；A_I8_full NOT_COMPLETED；no remediation（V16-F05-14/15）。
5f. **“OMP_NUM_THREADS 找到了，是不是根因？”** → 它只是在 single-machine 单 candidate + holdout8 上的充分+必要变量；H 的 env 不明；B8 不重现 H；不能升级为跨平台因果（V16-F05-03/14）。
5g. **“A_I8_len_ordered_robust 已跑 50 槽，是否预注册结果？”** → 否：EXPLORATORY_DEVIATION（F05-DEV-03）；A_I8_full NOT_COMPLETED（F05-DEV-01）；D_exact 4/50，anomaly31 h_triple 4/31，不重现 H。
5d. **“F06 说没有 evaluator defect，是不是 native PER 的异常就解决了？”** → 否：F06 审计证明输入/评分路径完整、异常是 8 个 greedy loop + 4 个 language-None 空回答；frozen native PER 记录不变，32 截断 + 16 空 repeats 仍计入，选优含 2 截断 +1 空；no rerun；sensitivity 只是 exploratory 新 evaluator 设计，未采用。
6. **“19 请求 43,701 次不是图 replay 吗？”** → 含 1 warmup；正式 18 / 42,547 / 1,152；hook 级非硬件计数器。
7. **“VAE 加速 14.60×，整曲不也快？”** → 不是：fixed-latent steady-state；VAE decode 3.77% client wall；整曲 RTF 0.9382；没有 384 重跑；v1.5 的 14.83× 只作 11-input 历史。
8. **“选优换了 55 个，RTF 又降了，不是更快？”** → 不是；是 cohort composition，同一 client_wall_s。
9. **“Q3O 还能补吗？”** → 用户已取消，不再进行；0/384；四指标 only。
10. **“作者/AMD 同意了吗？”** → 没有；AUTHOR_REVIEW 列出待确认；不是背书；最终 commit 未验证。

## 16. F09/F12 交付后必须重审的条款

- F04 已交付：`VAE_COMPLETE_PAIRING=PASS`、`VAE_NUMERICS=PASS`、`VAE_REPEATABILITY=PASS_WITH_DEVIATION`、`VAE_WINNER_STABILITY=NOT_CLEAN`、`VAE_NUMERICAL_QUALIFICATION=NOT_CLEAN`；未采用生产变更。若未来复核改变 VAE 输出/性能结论，需新前置注册与重跑。
- F05 已交付：`ASR_BATCH_CAUSAL_EXPERIMENT=PASS`、`ASR_ENVIRONMENT_ISOLATION=PASS`；OMP 单机机制；inner batch 因果；B8 不重现 H；A_I8_full NOT_COMPLETED；H↔D UNPROVEN；no remediation。若未来补 A_I2/A_I4/A_I8_full 或新 env 条件 → 更新 ASR 章节，不能从 v1.5 旧因果继承。
- F06 已交付：`F06_V16_COMPLETE_NO_EVALUATOR_DEFECT`（evaluator_engineering_defect_found=false；formal_results_rerun_required=false；12 anomaly 保留，无 rerun）。若未来采用新的 evaluator identity（seg30/force-language 等 sensitivity），必须全 384×4 重跑 + 重算选优；不得 cherry-pick。
- F07 已交付：`R_B_PERFORMANCE_ABLATION=PASS`；fixed 1024/2048/4096、overall、replay clear；**natural CI includes 1.0 → no clear speedup**；`INT8_PRODUCTION_PERFORMANCE=PASS_WITH_SCOPE` 已在 FINAL_ACCEPTANCE 被接受；single host；R_legacy-vs-B；no production change。若补充/复核改变结论，需新 prereg 或新 claim，不得从 v1.5 F10 照抄。
- 任何生产变更（B1/B2/VAE） → 需新 384 generation / F08 重跑 / RTF cohort 重派生；当前 B0 保留。
- 最终：F09 重写 `FINAL_ACCEPTANCE`（23 门）；F11 12 图已存在（manifest 15:58Z），余 claim audit；F12 重建 manifest 并 remote verify。

*本文件与 `BLOG_CLAIMS.md`、`analysis/f11_v16/drafts/v16_pending_inputs.md` 同步；冲突时以原始数据和 claim 状态为准。*
