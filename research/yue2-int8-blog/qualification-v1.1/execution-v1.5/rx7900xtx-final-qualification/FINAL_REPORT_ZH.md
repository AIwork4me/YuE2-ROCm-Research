# FINAL_REPORT_ZH — YuE2 INT8 H128 v1.5 资格验证最终报告（送审快照）

**Campaign:** `YUE2-INT8-1.5-RX7900XTX-FINAL-QUALIFICATION`  
**Branch:** `validation/yue2-int8-v15-final-qualification`（base `2e3b348`，PR #57 draft；锚点 PR #55 `d09fc2a`、PR #56 `2e3b348`）  
**Evidence root:** `research/yue2-int8-blog/qualification-v1.1/execution-v1.5/rx7900xtx-final-qualification/`（E）  
**Snapshot:** 2026-12-26T23:25Z（F02 addendum；初稿 23:00Z；2026-12-27 07:25 CST）  
**Status:** 送审快照，**不是**最终通过、不是 AMD 或作者背书、不是已发布稿。

配套文件：`BLOG_CLAIMS.md`（逐条状态）、`EVIDENCE_INDEX.md`（claim → 数据 → 复算 → SHA）、`FINAL_ACCEPTANCE.json`（18 门 + 3 个独立判断）、`WSB_FULL_RESULTS.md`（全量质量表）、`TECHNICAL_BRIEF_EN.md`（英文简版）、`TECHNICAL_BRIEF_EN.md` / `BLOG_EN.md` / `BLOG_ZH.md` / `AUTHOR_REVIEW.md` / `LIMITATIONS.md` / `REPRODUCE.md`。

## 0. 一页裁决

- **工程可行性成立（有范围）**：RX 7900 XTX 24 GB + WSL2 + ROCm 10.1.0 上，v1.4 继承的 B0 ledger 有 **384/384** 正式候选（192 prompt × 2，94 zh / 98 en），每槽 `status=success`、`attempts_used=1`。[V15-GEN-01] 384 条合计 **离线加权 RTF 0.93815195**（1.066× 实时），P50 0.910882，P95 1.106166，308/384 RTF<1。[V15-GEN-03]
- **质量只在四指标、描述性层面成立**：1536 次 ASR repeats（全部 `transformers-rocm-fallback`）、1536/1920 候选指标值、192 选优、768/960 选优指标值。选优 192 描述性均值：micro PER 17.406889%、SongBench 6.716364、MuQ-MuLan 0.504464、AllMusicCaps 0.410076。**Q3O 0/384**。[V15-WSB-02..04]
- **科学门未过**：`INT8_NUMERICS_PASS` = FAIL（原 dequant 0.00151846 > 1e-4 保留）、`FORCED_REPLAY_PASS` = FAIL（0.961738 / 0.059733）、`NATIVE_PER_PASS` = PENDING、`Q3O_FULL_PASS` = BLOCKED、`WSB_1920_PASS` = FAIL、`SELECTED_960_PASS` = FAIL。
- **F02 已于 23:25Z 通过（hook 级）**：19 条 instrumented 请求，AR 43,701/43,701 replay，NAR 1,216/1,216，51/51 topk 调用，15/15 hook 站点，0 eager fallback；输出与 uninstrumented 逐位相同。**F10 部分**：1024 预算组 10 对完成（ratio 1.186345）；2048/natural 仍缺 → gate PENDING。**F03 VAE** 仍仅 smoke。F12 已有 interim 远端验证 PASS（commit 072621e1…，401 entries，0 mismatch），后续更新需重验。
- **不可写**："无损 / 非劣"、"数值门通过"、"native vLLM PER"、"五指标齐 / 1920 / 960 / Q3O 分"、"384 条全 EOS/EOS"、"纯 24 GB 驻留"、"W7900D 加速比是整曲加速"、"B4-Safe rows=1 已启用"、"作者/AMD 背书"。清单见 `BLOG_CLAIMS.md` §2。

## 1. 18 门状态（快照）

| gate | 状态 | 依据 |
|---|---|---|
| ENVIRONMENT_PASS | **PASS** | `evidence/v15_environment_verification.json` 8/8；`F01_ENVIRONMENT_HISTORY_AUDIT.md` |
| DATA_INTEGRITY_PASS | **PASS** | `INDEPENDENT_RECOMPUTE.json`：0 errors，counts/hash/slots/selection 全一致（4-of-5 状态） |
| HIP_GRAPH_PASS | **PASS** | F02：19 请求；43,701/43,701 AR replay；1,216/1,216 NAR；15/15 hook 站点；0 eager fallback；hook 级 |
| DEEPSELECT_PASS | **PASS**（hook 级） | 51/51 topk 调用（fused_small_k）；19/19 step_graph；无 kernel 级计数 |
| VAE_NUMERICS_PASS | **PENDING** | F03 在跑；仅 smoke |
| VAE_PERFORMANCE_MEASURED | **PENDING** | F03 在跑；仅 smoke |
| INT8_HARDWARE_PASS | **PASS** | `INT8_ISA_VERIFICATION.json`：16× `v_dot4_i32_i8`、两个 kernel、extension `12c4e7fc…` |
| INT8_NUMERICS_PASS | **FAIL** | 旧参考 dequant 0.00151846 > 1e-4；修正参考 6 项 PASS 但 forced replay FAIL、门仍 FAIL |
| FORCED_REPLAY_PASS | **FAIL** | top-1 0.961738 < 0.99；rel-L2 max 0.059733 > 0.01 |
| NATIVE_PER_PASS | **PENDING** | 单音频 native 证明（kv cap 2.5e9 后）：B_p108_c1 215 tokens、native PER 0.02075 vs fallback 0.06415（非逐字一致）；0/1536 native PER；0.19.1 无 ROCm 10.1 wheel |
| ASR_REPRODUCIBILITY_RESOLVED | **PASS_WITH_SCOPE** | 归因 + D1/D2 精确复现；未修复；env 隔离/batch8 回放 pending |
| Q3O_FULL_PASS | **BLOCKED** | 0/384；容量阻塞 |
| WSB_1920_PASS | **FAIL** | 1536/1920 |
| SELECTED_960_PASS | **FAIL** | 768/960 |
| PERFORMANCE_ATTRIBUTION_COMPLETE | **PENDING** | F10 1024 预算组完成 10 对（ratio 1.186345；CI [1.184537, 1.188321]）；2048/natural 缺；RTF 复算已完成 |
| BLOG_CLAIMS_AUDITED | **PASS** | `BLOG_CLAIMS.md` + 本交付集 |
| GITHUB_PUBLISHED | **PASS**（interim） | 远端验证 commit 072621e1…；PR #57 draft；401 manifest entries |
| REMOTE_VERIFIED | **PASS**（interim） | `REMOTE_VERIFICATION.json`：401 entries，0 mismatch，recompute equal，doc links 0 broken |

三个独立判断见 `FINAL_ACCEPTANCE.json::independent_judgements`：`ENGINEERING_BLOG_READY`（有范围地可进入送审/发布流程）、`FULL_SCIENTIFIC_QUALIFICATION`（NO）、`AMD_PUBLICATION_REVIEW_READY`（NO，需先约定范围与未决门）。

## 2. 环境与来源（F01）

- 设备：**AMD Radeon RX 7900 XTX**，gfx1100，48 CU，25,728,102,400 B（23.96 GiB）VRAM；Windows 11 + WSL2 Ubuntu 24.04；`/dev/dxg` 只有，无 `/dev/kfd`。
- 运行时：ROCm 10.1.0 / HIP 7.16.26385 / torch 2.14.0+rocm10.1.0 / torchaudio 2.11.0.3+rocm10.1.0 / Triton 3.8.0+git669b31ac.rocm10.1.0 / Python 3.12.3 / Transformers 5.17.0；WSL RAM 23.47 GiB + swap 16 GiB。
- v1.5 WSL 重启后复验：**8/8 PASS**（库来源、全新 hipcc 编译、GPU 分配+matmul、HIP graph capture/replay、identity gfx1100、MIOpen 卷积、native flash `seqused_k`、Triton compile/execute）；135 个 .so 里 0 个旧环境库、102 个来自 runtime-rocm101。
- 分支：v1.5 独立分支基于 2e3b348（PR #56 head），锚点 PR #55 d09fc2a（W7900D 48 GB）；审计时无更新远端有效提交，PR #55/#56 OPEN、0 review。v1.5 所有新输出在 E，v1.3/v1.4 只读。最终 v1.5 commit 由 lead 在发布时设置（最后 scaffold a60e2d2）。

关键边界：**v1.5 没有新的全量生成**。384 条 ledger 是继承的 v1.4 B0 文件（同 sha256，`5d2bfb54…`）；v1.5 的新工作是复算与验证实验。**没有同机 BF16 臂**，所以不作 INT8 vs BF16 的加速/质量/非劣声明。

## 3. 质量：全 384 与选优 192（四指标，Q3O 缺）

| 范围 | n | micro PER | SongBench | MuQ-MuLan | AllMusicCaps | Q3O |
|---|---:|---:|---:|---:|---:|---:|
| 全 384 候选 | 384 | 37.616932% | 6.709830 | 0.501164 | 0.405755 | PENDING（0/384） |
| 选优 192（四指标选优） | 192 | 17.406889% | 6.716364 | 0.504464 | 0.410076 | PENDING（0/384） |

- 全 384 micro PER 被保留的 ASR 截断循环抬高（最高 B_p088_c1 2838.1%），**不是质量估计**；选优 192 是描述性单 campaign 结果，不外推、不是 BF16 对照。
- 分语言：全 384 zh n=188 PER 22.4934%、SB 6.772019、MuLan 0.515401、AMC 0.396300；en n=196 PER 50.9373%、SB 6.650179、MuLan 0.487507、AMC 0.414823。选优 192 zh n=94：17.0707% / 6.765433 / 0.518182 / 0.401280；en n=98：17.7030% / 6.669298 / 0.491305 / 0.418512。
- Bootstrap：20,000 次、prompt 为单位、按语言分层、seed 74074、双侧 95% percentile。全 384：PER [23.666126, 56.184803]、SB [6.663082, 6.753326]、MuLan [0.487813, 0.514299]、AMC [0.385694, 0.426166]；选优 192：PER [15.071965, 20.030327]、SB [6.665590, 6.764781]、MuLan [0.489988, 0.518847]、AMC [0.388918, 0.431169]。
- 选优规则冻结：候选级 `min(PER, edits, |hyp−ref|, repeat_index)`；prompt 级 `min(PER, edits, |hyp−ref|, candidate_index)`；胜者带全部五项指标。Q3O 缺失，所以这只是**四指标选优**。
- 异常保留：20 个候选 4/4 ASR 截断（80 repeat）；9 个空转写（36 repeat）；5 个 PER>100%；5 个选优候选 4/4 截断（B_p012_c0, B_p090_c1, B_p103_c1, B_p105_c1, B_p173_c0）。
- 胜者变化：192 prompt 中 56 个相对 v1.3 W7900D 改选；57 个双候选音频相同的 prompt 中 2 个翻转（v1.4 D 胜者 → v1.3 H 胜者：p075 c1→c0；p114 c0→c1），归因为 evaluator 配置差异。
- **审计更正**：生成侧并非 384 条全自然 EOS。ABC EOS 376/384（8 条 cap），semantic EOS 378/384（6 条 cap），并集 10 个候选命中至少一个 cap，其中 3 个被选优（B_p118_c0, B_p113_c0, B_p164_c1）。全部保留。
- 1920 门：1536/1920 → **FAIL**；960 门：768/960 → **FAIL**；Q3O 0/384 → **BLOCKED**。

## 4. 性能：离线 RTF 与阶段分解

| 统计（全 384） | 值 |
|---|---:|
| 加权 RTF | **0.93815195** |
| mean / P50 / P95 | 0.921264 / 0.910882 / 1.106166 |
| min / max | 0.726559 / 1.223540 |
| RTF<1 | 308/384（80.2%） |
| Σ wall / Σ audio | 81,364.538 s / 86,728.528 s |

- 阶段（device-reported 秒）：ABC 11,815.1（14.5%）、semantic 42,853.4（52.7%）、NAR 23,494.8（28.9%）、VAE decode 3,068.0（3.8%）、VAE write 56.6；server inference 81,356.3 s。VAE decode 占 client wall 3.77%。
- 监督口径：成功请求 client wall 22.60 h；batch wall 和 28.27 h；监督窗口 43.68 h（扣除 7.24 h 暂停后 35.92 h）；35 次 supervisor 启动；245 batch 启动 / 248 记录；17 blocked-slot 事件；2 个隔离 partial run。是开发期 campaign 的墙钟，不是稳态吞吐承诺。
- 内存：`peak_memory_mb`（torch max reserved）中位 23,919，P95 25,686，最大 26,406 MiB；157/384 > 24,576 MiB。v1.4 Windows 1Hz 计数：B_p187 c0 23,170 MiB reserved / 23.42 GiB dedicated / 2.54 GiB shared；c1 25,790 MiB reserved / 28.66 GiB committed / 5.88 GiB shared。**WDDM shared 不是 dedicated VRAM，不写纯 24 GB 驻留。**
- RTF 是**离线**请求到响应，不是 streaming、不是 TTFA、不是全双工。F10 只有 1024 预算组部分结果（10 对，ratio-of-sums 1.186345，CI [1.184537, 1.188321]，10/10>1；但 2048/natural 缺、semantic tokens 10/10 不同、forced replay 为 null），**gate 仍 PENDING**，不给整曲 R/B 加速结论；历史 W7900D 1.2326×/1.1217× 只作历史背景。

## 5. INT8 数值与硬件（F04）

- 旧参考 vs B0（原门槛）：scale rel diff 1.0587e-7 PASS；quant code agreement 0.99989164 PASS；max code diff 1 PASS；**dequant rel L2 max 0.00151846 FAIL（>1e-4）**；GEMV same-quant exact 1.0 PASS；GEMV relL2 0.0 PASS。**F04 门 FAIL，保留。**
- 根因：668/6,164,480 不匹配 = 651 个来自旧参考的 scale 倒数乘法（`amax*float32(1/127)` vs 正确舍入 `amax/127`）+ 17 个来自 bf16-matmul vs fp64-butterfly 旋转舍入。kernel 本身更接近精确变换。
- 修正精确参考（fp64 旋转 → 一次 bf16 舍入 → amax → 正确舍入 fp32 scale → RNE → clamp；冻结于 `analysis/f04/REFERENCE_CORRECTION_PREREG.md`，只改参考路径）：0/6,164,480 码不匹配、dequant L2 0、六个 kernel_tolerance 项全 PASS。扩展 4 请求：1/24,657,920 不匹配（B_p031_c0），合并 1/30,822,400（0.9999999676）——扩展 run 部分完成，边界探针未做。
- **强制回放 R/B（B_p187_c0，9435 步）FAIL**：top-1 0.961738 < 0.99，rel L2 max 0.059733 > 0.01（median 0.006754）；首次 top-1 分叉 step 210（abc）、首次非零 logit 差 step 27；分阶段 top-1：abc 0.99548 / transition 1.0 / semantic 0.94999。old-R vs B：0.961314 / 0.125342。
- B1 fp64-butterfly 候选：曾尝试，但 GPU 锁队列超时未完成（waiter 22:54Z terminated）；无 B1 数字；生产 B0 kernel 未改（sha 07270eb5…，extension 12c4e7fc6b19df56，.so 37dacb4b…，device 62b4d39c…），故 384 B0 ledger 仍适用。
- ISA：gfx1100 device code 16 条 `v_dot4_i32_i8`，gemv 与 quant kernel 都在；不是 WMMA 证据，也不是动态 per-step 调用计数。

## 6. 跨平台 ASR 差异与可复现性（F06）

- 223/384 槽位 FLAC/PCM24/prepared MP3 三个哈希全同；其中 31 个 PER 不同、12 个 >1pp、5 个 >5pp、最大 +72.3935pp（B_p085_c1：D 100.00% vs H 27.606%）。57 个 prompt 双候选音频相同，其中 2 个 winner flip。
- 归因：唯一打分相关改动是 evaluator patch 0011（inner ASR batch 8→1；H 的 batch8 是从 pre-0011 代码状态推断，H 没记录该字段）+ greedy Qwen3-ASR 近平分敏感性；不是音频、公式、截断、模型或选优规则。截断只解释 31 个中的 1 个。
- 复现：完整 v1.4 worker env 下 D1（p065_c1 单独）与 D2（原 8 候选 batch）8/8 槽逐项复现 v1.4（含 text）；E1 缺 env extras → 8 个中 7 个与 v1.4 不同但两次完全相同。batch context 不是决定因素；env 是复现条件。
- 未做：逐变量 env 隔离、H 侧直接 batch8 回放；**未修复**——两个 ledger 是不同 evaluator 配置，不能混用；单配置 384×4 重跑约 5.72 h。
- 结论：`ASR_REPRODUCIBILITY_RESOLVED` = PASS_WITH_SCOPE（归因+复现）；若按"已修复/单配置重跑"理解，则为 NOT DONE。

## 7. F02 PASS（hook 级）；F10 1024 组完成（gate PENDING）；F03 仍待

- **F02 HIP Graph — PASS。** 真实 worker（hook digest c090b684…，15/15 必需站点，worker pid 567494 == worker identity pid；fail-loud 测试会抛错）上做了 19 条 instrumented 请求：warmup、fixed short、zh full、en full、long song、4 条 shape switch（1024→2048→512→1024）、8 条连续 fixed-short、2 条小 trace 探针。观测 == 期望：**43,701/43,701 次 AR 主图 replay**（9,814 abc + 53 transition + 33,834 semantic）、**1,216/1,216 次 NAR velocity replay**（每条 64 = 2×32 ODE）、8 次 AR capture 8/8 成功、0 次 eager fallback；19/19 请求对账。与 uninstrumented 会话比对：token 数组、latent、音频样本数据逐位相同（short、zh_full）；墙钟 22.17 vs 21.80 s（+1.7%）、158.03 vs 157.48 s（+0.35%）。限制：同一 worker 内的源码级 hook（不是外部硬件计数器）；无 kernel 级 topk 计数。响应标签不是证据。[V15-GRAPH-01, V15-GRAPH-02]
- **F02 DeepSelect — PASS（hook 级）。** step-graph 分支 19/19 进入；51/51 次 topk 调用有账（19 eager first sample + 24 capture warmup + 8 capture body；topk_calls = 1 + 4×captures，19/19），全部在 fused small-k AMDGPU 路径（rows=1, width=184832, k=100, k_pad=512），无 fallback 路径。torch.profiler 仅记录 CPU ops（0 kernel events）：hook 级、非 kernel 级计数。不是 NVIDIA DeepSelect；ROCm 路径是 flash-float AMDGPU adapter。[V15-DS-01]
- **F03 VAE**：仍仅 smoke（V1 boundary1024：first call 4.136 s，steady 0.412 s，write 0.063 s，torch peak reserved 9.026 GB）；完整 V0/V1 数值 + 边界 + 计时 + PCM24 比较尚未完成。
- **F10 R/B 消融 — PARTIAL（gate PENDING）**：1024 预算组已完成（10 对；ΣT_R 258.828 s，ΣT_B 218.173 s；ratio-of-sums **1.186345**，时间减少 15.7075%，省 40.655 s；95% bootstrap CI [1.184537, 1.188321]；paired median 1.185646；10/10 >1）。但 2048 组 0/5、natural 组 0/8（整体 `incomplete_groups`），forced replay 为 null，semantic token 数组 10/10 不同（abc token 10/10 相同）：这是有预算的端到端墙钟结果，不是 equal-output 或整曲结论。

## 8. native vLLM（PENDING）与 Q3O（BLOCKED）

- **native ROCm vLLM（PENDING）**：0/1536 native PER。vLLM 0.19.1 只有 ROCm 7.2.x / Python 3.12 wheel；ROCm 10.1 上能装的是 0.36.0+rocm101（另立 addendum，不叫 0.19.1）。隔离 Py3.14 env 254 包；`Qwen3ASRForConditionalGeneration` 加载 Qwen3-ASR-1.7B 用 83.17 s。第一条真实音频最初在 audio encoder `F.conv2d`（qwen3_omni_moe_thinker.py:569）报 `hipErrorInvalidValue`（20/20 探针；独立 conv2d 全 PASS）；根因是 KV 内存压力，用 `kv_cache_memory_bytes=2,500,000,000` 修复。随后单条 native 转写成功：B_p108_c1（132.24 s，EN），215 tokens，finish=stop，5.037 s，native PER 0.02075（11/530）vs v1.4 fallback 0.06415；二者并非逐字一致（text/phoneme/PER exact 均 False）。这是单音频证明，不是门：正式 1536/1536 native PER 未跑（0/1536）→ `NATIVE_PER_PASS` = PENDING。所有四指标表后的 ASR repeat 是 `transformers-rocm-fallback`。
- **Q3O**：0/384 PENDING，绝不补零。23.48 GiB free VRAM → 13 resident / 35 streamed；35 层专家权重 39.38 GiB vs 23.47 GiB host RAM 和 64 MiB memlock → 原版 pinned hybrid 不可行。新测：13/35 layered load 成功（76 s，17.46 GiB allocated / 17.52 reserved，VmHWM 9.46 GiB，streamed 层留在 meta）；磁盘 mmap expert store 张量级相等；单音频端到端等价探针 pending。

## 9. MISSION §15 的 14 个问题 — 逐条回答

1. **HIP Graph 是否真的启用了？真实 replay 数？** 是，F02 PASS（hook 级）：19 条 instrumented 请求中，AR 主图 replay 43,701 次 observed == expected（9,814 abc + 53 transition + 33,834 semantic），NAR 1,216/1,216，15/15 hook 站点，0 eager fallback，输出与 uninstrumented 逐位一致。是同一 worker 内源码级 hook，不是硬件计数器；无 kernel 级 topk 计数。不能引用 W7900D 的 1154/64 作为本机结果。
2. **优化 VAE 是否通过数值门槛？bit-identical？加速？** 尚无 v1.5 完整结果（F03 in-flight）。smoke 只有 V1 boundary1024 的计时。不宣称 PASS、bit-identical 或 speedup。
3. **INT8 数值误差根因？修了吗？原门槛过了吗？** 根因：651 个旧参考 scale 倒数乘法 + 17 个 rotation 舍入（共 668 / 6,164,480）。修正参考后 0/6,164,480、六项 activation-level PASS，但 forced replay 仍 FAIL（0.961738 / 0.059733）；生产 kernel B0 未改。**F04 门按原阈值 FAIL。**
4. **AMD INT8 DOT4 硬件指令真的用了吗？** 是：gfx1100 device code 16 条 `v_dot4_i32_i8`（静态），两个 kernel 存在，extension 与 dispatch 匹配。不是 WMMA；不是动态计数。
5. **HIP 融合激活量化相对原 INT8 的加速（固定请求/整曲）？** 只有 F10 的 1024 预算组部分结果（10 对，ratio-of-sums 1.186345，CI [1.184537, 1.188321]）；2048/natural 缺、semantic tokens 不同、forced replay 无 → gate PENDING，不能作整曲结论；不允许引用历史 W7900D 1.2326×/1.1217× 作为本机结论。
6. **384 首加权 RTF、P50、P95？** 0.93815195 / 0.910882 / 1.106166；mean 0.921264；RTF<1 308/384；Σwall 81,364.538 s，Σaudio 86,728.528 s。**离线，不是 streaming。**
7. **native ROCm vLLM PER 完成了吗？在哪台机器上？** 尚未完成（0/1536 正式行，NATIVE_PER_PASS=PENDING）。在 RX 7900 XTX 上：vLLM 0.36.0+rocm101（隔离 Py3.14）加载 Qwen3-ASR 83.17 s；第一次真实音频 conv2d `hipErrorInvalidValue`（20/20 探针）经 `kv_cache_memory_bytes=2.5e9` 修复后，单条 native 转写成功（B_p108_c1，215 tokens，PER 0.02075 vs fallback 0.06415，非逐字一致）。0.19.1 在 ROCm 10.1 无 wheel；所有 ledger ASR 仍是 transformers-rocm-fallback。
8. **同音频不同 PER 的根因？31 个差异和 2 个 flip 解决了吗？** 归因：evaluator patch 0011 inner batch 8→1 + greedy near-tie 敏感；不是音频/公式/截断/模型/选择。D1/D2 在完整 v1.4 env 下 8/8 精确复现 v1.4。**未修复**：没有单配置 384×4 重跑（约 5.72 h）；两个 ledger 不可混用。
9. **Q3O 384/384？** 否，0/384，BLOCKED；容量 39.38 GiB streamed experts vs 23.47 GiB RAM；13/35 load 可跑；单音频 disk-hybrid 探针 pending；不补零。
10. **WildSongBench 最终五指标 all-384 / selected-192 表？** 只有四指标（PER / SongBench / MuQ-MuLan / AllMusicCaps）；表见 §3 与 `WSB_FULL_RESULTS.md`。Q3O 全缺。全 384: 37.616932 / 6.709830 / 0.501164 / 0.405755；选优 192: 17.406889 / 6.716364 / 0.504464 / 0.410076。**五指标不完整。**
11. **哪些数值/性能结论可以直接进 AMD 博客？** 环境 8/8、384/384 覆盖、离线 RTF 0.93815、四指标表（带 n、四指标、描述性、CI）、ASR 差异披露与复现、数值门 FAIL 及根因/修正参考解释、ISA 16 dot4、Q3O 阻塞、native vLLM 单音频证明（formal 1536 pending）、24 GB WDDM shared 边界、贡献边界与许可。详见 `BLOG_CLAIMS.md` §1 和 §4。
12. **还缺什么证据？对发布影响？** F03、F10、F04 B1/extended 细节、F06 env 隔离/batch8、F05 formal 1536 native、F07 Q3O；F12 interim 已 PASS（final re-verify 待后续更新）。影响：`FULL_SCIENTIFIC_QUALIFICATION` = NO；`AMD_PUBLICATION_REVIEW_READY` = NO/条件性；工程博客只能按四指标 + 负面结果范围发布，须删除 blocklist 句子。
13. **GitHub PR URL、最终 commit SHA、evidence index、远端验证？** PR #57（draft，base = PR #56 head branch）https://github.com/AIwork4me/YuE2-ROCm-Research/pull/57；锚点 d09fc2a / 2e3b348；interim 远端验证 commit **072621e1bbd0e9052c74d68fc9cdf415906d9da2**（`REMOTE_VERIFICATION.json`，23:27:12Z：401 entries，0 mismatch，recompute equal，doc links 0 broken）；证据入口 `EVIDENCE_INDEX.md`。这是 interim snapshot，F05/VAE/F10 更新后需 lead 重新 commit/manifest/verify。
14. **是否建议开始正式联合起草和发布审阅？** 建议以"有范围、含负面结果的 engineering review draft"进入联合审阅（`ENGINEERING_BLOG_READY` 判断见 FINAL_ACCEPTANCE）；不建议宣称 `FULL_SCIENTIFIC_QUALIFICATION` 或 AMD 已批准。是否以现在这份四指标稿单独发布，请 lead 与作者/AMD 在审阅后决定；F03/F10 若在发布前完成，应更新相关段落。

## 10. 需在发布前决定的事项

- F03/F10 若在本快照之后完成，必须更新 `FINAL_ACCEPTANCE.json` 与博客有关段落，并重新生成 manifest/hash；不要把未完成当 PASS。F02 的 PASS 证据已写入（23:25Z）。
- F12 interim 已完成：commit 072621e1…，clean clone 远端验证 PASS；F05/VAE/F10 更新后 lead 需重新 commit、manifest、verify。本报告不把未提交工作树说成 remote verified。
- 引用的官方 demo 是作者 demo，不是本机测量；标题需 AMD/作者确认 "near-real-time" 与 "AMD Radeon" 的用法。
- 所有 license/署名按 `AUTHOR_REVIEW.md` §3 与各模型卡；CC BY-NC 4.0 是非商用。

*本文件是 v1.5 送审稿，不是最终验收、不是 AMD 或作者背书。*
