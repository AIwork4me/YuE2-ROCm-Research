# LIMITATIONS — v1.6 残留不确定性、未完成门与不可越界的结论（F04+F06 已集成；F05/F07 前草稿）

**Status: DRAFT — F04 与 F06 已交并集成；F05/F07 报告尚未交付；不是最终验收。** **Campaign:** `YUE2-INT8-1.6-RX7900XTX-BLOG-FINAL` · **Evidence root:** F = `execution-v1.6/rx7900xtx-blog-final` · **Draft cut:** 2026-12-27 ~11:45Z (19:45 CST).
**Gate source:** F04 verdicts from `V16_F04_VAE_REPORT.md` §0；F06 verdict from `V16_F06_NATIVE_REPORT.md` §0 / `F06_V16_VERDICT.json`（lead 确认）；其余门来自 `F/MISSION_STATUS.json`（`as_of_utc 2026-12-27T05:41:36Z`，`provisional: true`，仍是 F04/F06 前快照）。**没有 v1.6 FINAL_ACCEPTANCE。** `F/FINAL_ACCEPTANCE.json` 是 v1.5 基线（18 门，11 PASS / 5 FAIL / 1 PASS_WITH_SCOPE / 1 CANCELLED_BY_USER），不能当 v1.6 表。

本文件列出审阅者应看到的所有限制。`v16_blog_claims_draft.md` 给出可写 claim；`v16_pending_inputs.md` §7 给出不一致清单。

## 1. 证据基础与适用边界

- **v1.6 没有新的 384 全量生成。** 六个核心 F ledger 与 v1.5 E 字节相同（`V16-SCOPE-03`）；384 条 B0 生成、native-PER 四指标、RTF 都来自继承的 v1.5 数据并复算。B1/B2 没有任何 384 生成/质量结果；不得把 384 音频/评分归给 B1/B2。
- **单机、单 campaign。** 一张 RX 7900 XTX 24 GB、一个 Windows/WSL2 主机、一个 ROCm 10.1 栈、一组冻结协议；没有第二台机器复现，没有跨 GPU 等价性。
- **没有同机 BF16 对照、没有新的 listening study、没有新 demo。** 不能作 INT8 vs BF16 的速度、质量、非劣判断。
- **不是 AMD 认证，不是作者认可，没有 upstream merge。** PR #57 是 draft。
- **四指标范围。** PER、SongBench、MuQ-MuLan、AllMusicCaps，候选 384×4=1536、选优 192×4=768；**Q3O 0/384 `CANCELLED_BY_USER`**；不是五指标 WildSongBench。
- **F04、F06 已交，F05/F07 未交。** F04 是 24 prompts / 48 real latents / 96 arms 的配对验证，**不是全 384 的新质量表**；正式 384 四指标基线仍是继承的 v1.5 native-PER 数据。F06 是 12 个 native ASR 异常槽的审计 + exploratory 敏感性，**不是新 evaluator、不是重跑**。F05/F07 的 `[[PENDING-...]]` 不是结果；不得用进行中的日志/部分文件填补。
- **F04/F06 未带来生产变更。** B0 生产保持；VAE 的 V0/V1 是审计对照；F06 未改 native PER 记录、未改选优、未新生成 384 首歌曲。

## 2. 门状态与缺失数据（草稿截止）

| 项 | 状态 | 影响 |
|---|---|---|
| F04 VAE | **已交付**：`VAE_COMPLETE_PAIRING=PASS`；`VAE_NUMERICS=PASS`；`VAE_REPEATABILITY=PASS_WITH_DEVIATION`（V0 两进程 17/51）；`VAE_WINNER_STABILITY=NOT_CLEAN`；`VAE_NUMERICAL_QUALIFICATION=NOT_CLEAN`（PCM24 0/51 + new anomaly/winner flip）。`V16_F04_VAE_REPORT.md` 已交 | 数值阈值 PASS 但不是 clean qualification；V0 两进程覆盖仅 17/51；native 1/24 flip (prompt 12) + fallback 6/24；详见 §7 与 V16-F04-01..12 |
| F05 ASR | `ASR_BATCH_CAUSAL_EXPERIMENT`, `ASR_ENVIRONMENT_ISOLATION` = **PENDING** | batch 1/2/4/8 与 env 隔离未证；不得写机理已证实。v1.5 的 ASR_REPRODUCIBILITY_RESOLVED=PASS_WITH_SCOPE 是 v1.5 历史 |
| F06 native anomaly | **已交付**：`NATIVE_PER_ANOMALY_AUDIT = F06_V16_COMPLETE_NO_EVALUATOR_DEFECT`；`evaluator_engineering_defect_found=false`；`formal_results_rerun_required=false`；12 anomaly slots（8 截断 + 4 空） | **不是 evaluator engineering defect；冻结 384×4 native PER 记录不变；无 384×4 rerun；异常保留、未过滤**；详见 §8 与 V16-F06-01..14 |
| F07 R/B ablation | `R_B_PERFORMANCE_ABLATION` = **PENDING**；无 F07 结果 | 扩展的 1024/2048/4096/natural/fixed-trajectory 结果 unknown；不得把 v1.5 F10 23-pair 结果当 v1.6 |
| INT8_PRODUCTION_PERFORMANCE | **IN_PROGRESS** | 不能把 v1.5 的 F10 或 v1.6 F01/F03 的单点数字当最终生产性能门 |
| F09/F11/F12 | FINAL_ACCEPTANCE、12 图、claim audit、publish、remote verify = **PENDING** | 没有最终 23 门快照、没有最终 gate counts、没有最终 commit SHA；当前仅 provisional |

**门计数（F06 更新后，23 门）：11 PASS / 1 PASS_WITH_SCOPE / 1 PASS_WITH_DEVIATION / 1 FAIL_UNRESOLVED_REFERENCE_INCONSISTENCY / 1 NOT_CLEAN / 1 F06_V16_COMPLETE_NO_EVALUATOR_DEFECT / 1 IN_PROGRESS / 6 PENDING。** `INT8_NUMERICAL_QUALIFICATION=NO_GO`；`VAE_NUMERICAL_QUALIFICATION=NOT_CLEAN`；`FOUR_METRIC_SCIENTIFIC_VALIDATION=PASS_WITH_SCOPE`；`ENGINEERING_BLOG_READY=PENDING`；`AMD_EDITORIAL_REVIEW_READY=PENDING`；`FULL_FIVE_METRIC_WSB=NOT_COMPLETED`。`MISSION_STATUS.json` 仍是 05:41:36Z 的 F04 前快照（4 个 VAE 门 IN_PROGRESS）；以 F04 报告 §0 verdict 为准。

## 3. 数值验证限制（F01–F03）

- **没有 blanket INT8 numerical PASS。** 阈值不变；没有候选同时通过 R_exact 与 R_oracle：B0/B1 对 R_oracle 的 scale 与 dequant FAIL（25 codes main / 143 extended；scale 5.3476e-3 / 7.51879e-3；dequant 7.6851e-4 / 2.21836e-3），B2 对 R_exact 与 forced replay FAIL。临时门 `INT8_ACTIVATION_NUMERICS=FAIL_UNRESOLVED_REFERENCE_INCONSISTENCY`。数字是**参考语义冲突**，不是已修复。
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
- **继承 v1.5 instrumented worker、v1.6 只 CPU 复算**，因为生产路径未变（B0 保持）；如果 F05/F07/F09 有任何生产变更，必须重跑 F08 回归。F04/F06 已交付且无生产变更。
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

## 9. 质量数字的统计与测量限制（继承 v1.5 native-PER 四指标）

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

## 10. ASR/native 与 v1.5 历史边界（在 F05 完成前）

- v1.5 的 native PER 是 **vLLM 0.36.0+rocm101**（Py3.14），不是 0.19.1；0.19.1 在 ROCm 10.1 无 wheel；sequential max_num_seqs=1，kv cap 2.5e9，sdk prompt，greedy 4096。
- v1.5 ASR 跨平台归因（patch 0011 batch 8→1 + near-tie）只是 v1.5 结论；F05 未交付，不得当 v1.6 因果已证。v1.5 没有完成 env 逐变量隔离 / batch8 直接回放 / 单配置 384×4 重跑。
- v1.5 的 `ASR_REPRODUCIBILITY_RESOLVED=PASS_WITH_SCOPE` 不是 remediated；不是“两个 ledger 可比”。
- v1.5 native PER PASS 的 scope 是 1536/1536，384/384 all-4-identical；但它不是 transcript-equivalent 于 fallback。
- **F06 已交付（原未决解除，V16-F06-01..14）：** `F06_V16_COMPLETE_NO_EVALUATOR_DEFECT`；`evaluator_engineering_defect_found=false`；`formal_results_rerun_required=false`。8 个 4/4 截断是 deterministic greedy repetition loops，4 个空是 4-token `language None<asr_text>`（非静音）；输入 384/384 PASS，E0 48/48 字段一致；无 evaluator engineering defect，**无 384×4 rerun**；异常仍保留在 frozen native PER 中。F05 尚未交付，**不得对 F05 的 ASR batch/env 因果下结论**。

## 11. Q3O 限制（CANCELLED_BY_USER）

- 用户决定（2026-12-27T02:38:51Z）：因显存不足取消全部 Q3O 工作；`CANCELLED_BY_USER`；0/384；证据归档、不补零、不再进行 Q3O 工作。
- 不得给 Q3O 分数、均值、选优或五指标结论；不得借 W7900D Q3O 分数。
- 容量证据（13/35 load、disk store 等）是 v1.5 历史；不是 Q3O 完成证据。

## 12. 溯源、版本与复现限制

- **v1.6 FINAL_ACCEPTANCE 不存在**；当前仅 provisional `MISSION_STATUS.json`。F 根顶层 docs 仍是 v1.5 快照（`FINAL_REPORT_ZH.md` 等）；本稿只是 `analysis/f11_v16/drafts/` 的草稿，不覆盖。
- **F04、F06 已交但 `MISSION_STATUS.json` 仍是 05:41:36Z 的 pre-F04/F06 快照**（VAE 四门与 NATIVE_PER_ANOMALY_AUDIT 仍 IN_PROGRESS）；本稿的 VAE 四门 verdict 取 `V16_F04_VAE_REPORT.md` §0；`NATIVE_PER_ANOMALY_AUDIT` 取 `F06_V16_VERDICT.json`；需 lead/F09 刷新状态与 v1.6 acceptance。F04/F06 更新计数 11/1/1/1/1/1/1/6 尚未进 gate JSON。
- `ENVIRONMENT_IDENTITY=PASS` 是 provisional 依据继承 v1.5 8/8；`ENVIRONMENT_LOCK.json` 自述不是 v1.6 fresh 8/8 recheck。无 v1.6 fresh 8/8 主张。
- F 图 9/12：fig09–fig11 未出（`V16-F11-01`）；`BLOG_CLAIMS_AUDITED`、`GITHUB_PUBLISHED`、`REMOTE_VERIFIED` 均 PENDING；MANIFEST/PUBLICATION_MANIFEST 是继承 v1.5-path。
- 状态文字有 stale 项（“F11 figures2/3/4/12”；F04/F06 in progress）；F06 的 cap8192/contextfill no fix 已由报告确认（V16-F06-07）；以文件系统与报告为准。
- 部分数据（完整音频、latent、token、日志、模型权重、runtime）只在本地；公开包仅 hash/manifest/汇总；不能逐位重跑生成。
- 权重 CC BY-NC 4.0（非商用）；不是法律意见；联合发布前需作者/AMD 法务确认；官方 demo 是作者 demo，不是本机测量。

## 13. 审阅者可能提出的反对意见（预先列出）

1. **“数值门 FAIL 了，为什么还叫 qualification？”** → 这是工程评审草稿，不是 full scientific qualification；`INT8_NUMERICAL_QUALIFICATION=NO_GO`；四指标 `FOUR_METRIC_SCIENTIFIC_VALIDATION=PASS_WITH_SCOPE` 仅限继承数据。
2. **“R_oracle 是不是把参考改成自己的了？”** → R_oracle 是独立 exact 实现（不 import torch、不调 HIP），有 Fraction/整数验证；阈值未改；旧 FAIL 保留；语义冲突公开报告。
3. **“B1 不是通过了吗？”** → B1 只对 R_exact-as-implemented 逐位一致；对 R_oracle 不通过；B1 未采用，B0 仍是生产。
4. **“B2 对 oracle 精确，那是不是更对？”** → 是 oracle-exact，但它对 R_exact 与 forced replay 失败；不能改写已冻结的判定；未采用；采用需全量 384 重生成。
5. **“F04 不是通过了吗？为什么 VAE_NUMERICAL_QUALIFICATION=NOT_CLEAN？”** → F04 numeric thresholds PASS 51/51，但 PCM24 0/51、native winner flip prompt 12 → `VAE_WINNER_STABILITY=NOT_CLEAN`；`VAE_REPEATABILITY=PASS_WITH_DEVIATION`（V0 两进程 17/51）。numeric PASS 不是 clean PASS。
5b. **“F04 能替代 384 全量质量表吗？”** → 不能：F04 是 24 prompts / 48 real latents 的配对验证（96 arms），不是 384 新生成/新质量基线。
5c. **“F05/F07 还没出，为什么写报告？”** → 这是 F11 的 **draft**，明确占位；F05/F07 不能填数字，最终要等报告。
5d. **“F06 说没有 evaluator defect，是不是 native PER 的异常就解决了？”** → 否：F06 审计证明输入/评分路径完整、异常是 8 个 greedy loop + 4 个 language-None 空回答；frozen native PER 记录不变，32 截断 + 16 空 repeats 仍计入，选优含 2 截断 +1 空；no rerun；sensitivity 只是 exploratory 新 evaluator 设计，未采用。
6. **“19 请求 43,701 次不是图 replay 吗？”** → 含 1 warmup；正式 18 / 42,547 / 1,152；hook 级非硬件计数器。
7. **“VAE 加速 14.60×，整曲不也快？”** → 不是：fixed-latent steady-state；VAE decode 3.77% client wall；整曲 RTF 0.9382；没有 384 重跑；v1.5 的 14.83× 只作 11-input 历史。
8. **“选优换了 55 个，RTF 又降了，不是更快？”** → 不是；是 cohort composition，同一 client_wall_s。
9. **“Q3O 还能补吗？”** → 用户已取消，不再进行；0/384；四指标 only。
10. **“作者/AMD 同意了吗？”** → 没有；AUTHOR_REVIEW 列出待确认；不是背书；最终 commit 未验证。

## 14. F05/F07 交付后必须重审的条款

- F04 已交付：`VAE_COMPLETE_PAIRING=PASS`、`VAE_NUMERICS=PASS`、`VAE_REPEATABILITY=PASS_WITH_DEVIATION`、`VAE_WINNER_STABILITY=NOT_CLEAN`、`VAE_NUMERICAL_QUALIFICATION=NOT_CLEAN`；未采用生产变更。若未来复核改变 VAE 输出/性能结论，需新前置注册与重跑。
- 若 F05 显示 ASR batch/env 能复现或不能复现 → 更新 ASR 章节与结论；不得从 v1.5 旧因果继承。
- F06 已交付：`F06_V16_COMPLETE_NO_EVALUATOR_DEFECT`（evaluator_engineering_defect_found=false；formal_results_rerun_required=false；12 anomaly 保留，无 rerun）。若未来采用新的 evaluator identity（seg30/force-language 等 sensitivity），必须全 384×4 重跑 + 重算选优；不得 cherry-pick。
- 若 F07 显示显著/不显著各分组、inconclusive → 更新 `INT8_PRODUCTION_PERFORMANCE` 与 `R_B_PERFORMANCE_ABLATION`；不能把 v1.5 F10 的数字照抄。
- 任何生产变更（B1/B2/VAE） → 需新 384 generation / F08 重跑 / RTF cohort 重派生；当前 B0 保留。
- 最终：F09 重写 `FINAL_ACCEPTANCE`（23 门），F11 填 12 图与 claim ledger，F12 重建 manifest 并 remote verify。

*本文件与 `v16_blog_claims_draft.md`、`v16_pending_inputs.md` 同步；冲突时以原始数据和 claim 状态为准。*
