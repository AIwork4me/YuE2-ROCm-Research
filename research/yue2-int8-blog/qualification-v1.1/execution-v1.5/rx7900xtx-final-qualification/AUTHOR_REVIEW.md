# AUTHOR_REVIEW — 贡献边界、许可/引用与需要作者、AMD 确认的问题

**送审稿 — v1.5 证据快照，2026-12-27T03:00Z（F03 VAE supplementary executed: VAE_NUMERICS_PASS=FAIL；Q3O 由用户取消；F10 complete；native-PER switch；F02/F05/F12 保留）。** 本文面向 YuE2 作者与 AMD 审阅者，不是 AMD 或作者的名义发布；没有上游合并、没有 AMD 认证、没有作者签字。数字与证据入口见 `BLOG_CLAIMS.md` / `EVIDENCE_INDEX.md`；本文件只讨论**归属与审阅问题**。

**Campaign:** `YUE2-INT8-1.5-RX7900XTX-FINAL-QUALIFICATION`；branch `validation/yue2-int8-v15-final-qualification`；锚点 v1.4 `2e3b34817af7a717ad1c84b81440eb70cf425c8a`（PR #56）、v1.3 `d09fc2a2fa4bee129b5c9b1243ccd59e6dd6204f`（PR #55）。v1.5 的最终 commit 由 lead 在发布时设置（最后已发布的 v1.5 scaffold 为 `a60e2d233f239a6a568c12a30ee66bf6c7f296b0`）。

## 1. 一句话边界

**YuE2 的模型架构、权重、VAE、训练与 H128 INT8 delta 的量化设计来自公开的 YuE2 项目与 `yiakwy-xpu-team` 模型发布；作者 fork 与 Flash Float 提供 SGLang/YuE2 运行时、图捕获/采样与 kernel 基础；本资格验证线（v1.3 → v1.4 → v1.5）负责 ROCm 10.1 / WSL2 适配、gfx1100 兼容与融合激活量化补丁、24 GB 池控制、评测器补丁，以及独立的性能/质量/数值验证。上述均未获作者或 AMD 的事先认可。**

## 2. 贡献边界（逐项 source + commit）

| # | 组件 | 来源 / 固定引用 | 归属（我们理解） | 本资格验证线做了什么 |
|---|---|---|---|---|
| 1 | YuE2-3B 基础模型与架构（ABC → semantic → NAR → 解码接口） | `m-a-p/YuE2-3B` @ `8f24312f187763b9854adeec87e437e2b03bbff1`；论文 arXiv:2609.33757；本地模型卡 `license: cc-by-nc-4.0` | YuE2 作者（m-a-p）；权重 CC BY-NC 4.0 | 未修改权重/架构；只做固定引用与身份核验（base sha 1d55c42c…） |
| 2 | legacy VAE（48 kHz stereo，FP32） | `m-a-p/YuE2-Vae-legacy` @ `b54118f0fc462f08999d1ec07e88817f4ee3f770`；权重 sha `b6d28362…`；模型卡 `license: cc-by-nc-4.0` | YuE2 作者；权重 CC BY-NC 4.0 | F03 的 V0/V1 数值+性能复验（**数值阈值 PASS 但 VAE_NUMERICS_PASS=FAIL（严格）；性能 PASS，见 §5**）；v1.4 的 VAE 用量与身份复核 |
| 3 | INT8 H128 AR delta（165 个 decode linear；165 weight_int8 + 165 weight_scale = 330 tensors） | `yiakwy-xpu-team/YuE2-3B-INT8-H128` @ `039ec60a5fafdef914b47962234648cc12e81611`；`ar_int8.safetensors` sha `20a95c25…`；delta 模型卡 `license: cc-by-nc-4.0`、`base_model: m-a-p/YuE2-3B` | **HF 发布方 yiakwy-xpu-team**（不是 m-a-p 组织）；delta 为 YuE2-3B 的 quantized derivative，模型卡写明沿用非商用权重许可 | 复算 165 个 weight_int8 + 165 个 scale；确认 `keep_bf16=*.v,16.down,17.down,9.down`、lm_head BF16、prefill BF16；不改量化语义 |
| 4 | Hadamard-128 旋转、per-row weight scale、per-token per-128-channel activation scale、`max(amax,1e-8)/127` | delta 的 `quant_config.json` / README、`int8_h128.py`（fork 5a105f03 源树）；scale 契约与 delta 头可从模型文件直接读出 | **设计归属需确认**：模型卡只指 publishing repo，没有写明 Hadamard 设计与 calibration 的具体作者；我们把它记作 delta/ fork 的发布内容，不自行归给 YuE2 论文作者 | 原始参考 vs kernel 的 668 不匹配 RCA（651 scale 倒数 + 17 rotation 舍入）；修正参考只改 reference path |
| 5 | SGLang 运行时 fork（`experimental/yue2`、`int8_h128.py`、图/采样路径） | `yiakwy-xpu-ml-framework-team/AMD-sglang-benchmark-fork` @ `5a105f03787dd0e6cea184fcff3353afa9857534`；应用补丁后源树 commit `169e03ccba5af964ba833bb466d4ecab1c3f17c6`（D `ACCELERATION_AUDIT.md` §0）；Apache-2.0 | fork 维护方 yiakwy-xpu-ml-framework-team；**未核实该 fork 维护者是否等于 YuE2 论文作者**，不能默认 | 加 0001/0002/0003 补丁；记录 source digest 55f85be4…；v1.5 只读复验，无生产改动 |
| 6 | Flash Float（ROCm top-k / FlashAttention 相关） | `yiakwy-xpu-ml-framework-team/flash-float-jit-kernels` @ `ce4bdb51fa4361591cbd7c6a3552cfe352c2d5e0`；仓库 License 为 Apache-2.0 | fork 维护方 | v1.4 patch 0002（gfx1100 适配）；v1.5 F02 独立记录 DeepSelect/top-k（pending） |
| 7 | gfx1100 兼容、融合 H128 激活量化 `quantize_act_h128`、`gemv_int8_block_kernel`、server identity | v1.3 H 起的补丁 0001：`0001-sglang-gfx1100-compat-fused-int8-quant-server-identity.patch`，sha `7c7de790…`（v1.3/v1.4 相同）；含 `block_int8_gemv.cu`；device code `62b4d39c…`、extension `12c4e7fc6b19df56` | **本资格验证线（Q）编写的研究补丁**；不是已发布的 YuE2 上游代码；作者是否愿意上游化待确认 | v1.5 重验 ISA（16× `v_dot4_i32_i8`）、extension、dispatch；数值 RCA 与 forced replay |
| 8 | 24 GB 容量控制（NAR active velocity shape ≤1、全局 idle AR session ≤1、pool-full fallback 修正 `query_chunk_size`） | v1.4 D 补丁 0003：`0003-v14-24gb-memory-controls.patch`，sha `479a184f…`；v1.4 `VRAM_24GB.md` | **本资格验证线（v1.4）**；未获作者/AMD 审阅 | v1.5 重新审计其声明；不重新生成，不把 WDDM shared 当 dedicated |
| 9 | WSL2 / ROCm 10.1 隔离 runtime、SONAME 链接修复、preflight 与 8/8 验证 | v1.4 D `env_v14.sh`、`runtime-rocm101/sdk_links`（对照 `librocdxg.so.1` 缺 unversioned 名称的加载回退问题）；v1.5 `evidence/v15_environment_verification.json` | **本资格验证线（v1.3→v1.4）** | v1.5 重启后复验 8/8；0 个旧 ROCm 库；不冒充 ROCm 官方支持 |
| 10 | HIP Graph / DeepSelect step graph / 快速 NAR / legacy VAE fast path 等运行时优化 | fork `5a105f03` 的 `cuda_graph.py`、`song.py`、`fastpath.py` 等；见 D `ACCELERATION_AUDIT.md` §4–6 | fork 维护方已有的实现；**不是我们发明的算法**；v1.5 只做独立验证（F02；VAE F03） | F02 在真实 worker 装 PyTorch capture/replay hooks（digest c090b684…）；不引用 W7900D 的 1154/64 作为本机证据 |
| 11 | 评测器补丁 0006/0007/0009/0010/0011（ROCM 分支、torch eager allowlist、**0011 inner ASR batch 1**） | D `patches/evaluator/`：`0006-0007-wsb-evaluator-rocm.patch`、`0011-wsb-per-rocm-batch1.patch` 等；evaluator bundle 2026.09.09.2 sha `bd550b36…` | **本资格验证线（v1.4）**；0011 引起 v1.3→v1.4 的 31 个 PER 差异，属于配置差异（见 `ASR_DIFFERENCE_RCA.md`） | v1.5 归因、D1/D2 可复现性探针；未做 384×4 修复性重跑 |
| 12 | WildSongBench 数据、五个指标、ASR 模型与 Q3O judge | WildSongBench（192 prompts：94 zh / 98 en；评估器 release 2026.09.09.2）；Qwen3-ASR-1.7B @ `7278e1e7…`（license apache-2.0）；Qwen3-Omni-30B-A3B-Instruct @ `26291f79…`（model card: other / apache-2.0） | WildSongBench / Qwen 各自作者；各自许可与引用要求保留 | v1.5 独立 CPU 复算、bootstrap、ASR 审计、Q3O 容量分析；没有改评测集或数学 |
| 13 | 官方试听 demo | https://yiakwy-xpu-ml-framework-team.github.io/AMD-sglang-yue2/ | 作者/项目官方材料 | **不**作为本机 RX 7900 XTX 的测量或输出（V15-DEMO-01） |
| 14 | v1.5 验证、RCA、报告 | E 的 `NUMERICAL_QUALIFICATION.md`、`ASR_DIFFERENCE_RCA.md`、`Q3O_CAPACITY_RCA.md`、`VLLM_ROCM_BUILD.md`、`WSB_FULL_RESULTS.md`、`FINAL_ACCEPTANCE.json` 等 | **本资格验证线（v1.5）** | 见 `EVIDENCE_INDEX.md` 的 claim → 数据 → 复算脚本映射 |

**没有做的事（避免归属误会）：** 没有训练/微调模型；没有修改 bf16 权重、INT8 delta、VAE、NAR、tokenizer；没有新的 BF16 全量生成或 BF16 质量评分；没有新的 listening study；没有上游合并；没有 AMD 认证；没有给“作者/AMD 已批准”的任何暗示。

## 3. 模型许可与引用要求

### 3.1 许可（本地模型卡/许可文件的直接读取）

- **YuE2-3B**：`license: cc-by-nc-4.0`（`models/YuE2-3B/README.md` 顶部 YAML）。权重非商用；引用时须标识 YuE2、模型名和源仓库。
- **YuE2-Vae-legacy**：`license: cc-by-nc-4.0`；使用 YuE2-3B 的同一 weights license 与署名要求。
- **YuE2-3B-INT8-H128（delta）**：`license: cc-by-nc-4.0`、`base_model: m-a-p/YuE2-3B`、`base_model_relation: quantized`；模型卡写明 "The base model weights are licensed CC BY-NC 4.0. This derivative follows the same non-commercial weight license."；delta `LICENSE` 明确范围是 checkpoint 权重，不替代代码/数据等其他许可。**不要写“可商用”。**
- **代码**：本仓库根 `LICENSE` 是 MIT（Copyright 2026 AIwork4me）；SGLang 与 Flash Float 为 Apache-2.0；评测器资产保留其自带许可与第三方 notices（`assets/wsb_eval_rocm/licenses/`、`THIRD_PARTY_NOTICES.md`）。SGLang 的许可不自动覆盖模型权重。
- **评测模型**：Qwen3-ASR-1.7B = apache-2.0；Qwen3-Omni-30B-A3B-Instruct 的 card 是 `license: other` 且 `license_name: apache-2.0`；以各自 model card 为准。
- **数据**：WildSongBench 的 dataset card 与评测器许可须在发布旁保留；公开包里不要重新分发受限歌词/原始音频/ASR 转写。
- 本文不提供法律意见；联合发布前请作者/AMD 法务确认署名与 reused asset 的展示范围。

### 3.2 引用要求（来自模型卡）

- 使用 YuE2-3B 必须引用 YuE2 论文：Yuan et al., *YuE2: Unifying Symbolic and Audio Music Generation at Frontier Quality*, arXiv:2609.33757（BibTeX key `yuan2026yue2`）。若用 SheetSage2 相关功能，再引用 arXiv:2610.05336（`jiang2026sheetsage2`）；原文模型引文为 arXiv:2503.08638（`yuan2025yue`）。完整 BibTeX 在本地 `models/YuE2-3B/README.md` 的 "Citation" 段。
- 使用 INT8 delta 时，模型卡要求 "cite YuE2 and this repository"：即 YuE2 论文 + `yiakwy-xpu-team/YuE2-3B-INT8-H128`（@039ec60a…）。
- 还应在方法/致谢中引用：WildSongBench 与评估器 release 2026.09.09.2、Qwen3-ASR-1.7B、Qwen3-Omni-30B-A3B-Instruct、SGLang、Flash Float（按其仓库要求）。具体格式由作者/AMD 最终确认。
- 归因用语建议：在首次出现处写 "YuE2-3B (m-a-p/YuE2-3B)"; "INT8 H128 delta (yiakwy-xpu-team/YuE2-3B-INT8-H128)"; "SGLang fork (yiakwy-xpu-ml-framework-team/AMD-sglang-benchmark-fork @ 5a105f03)"; "qualification harness: this repository"。不要把这些合并成 "our model"。

## 4. 需要作者 / AMD 确认的最小清单

1. **H128 规格**：Hadamard-128（Sylvester、归一化方式、符号/转置约定）、weight per-output-row scale、activation per-token per-128-block scale、`max(amax,1e-8)/127` 是否就是发布版预期？`keep_bf16 = *.v,16.down,17.down,9.down`、prefill BF16 与 `x.numel()==x.shape[-1]` 的 decode-only 条件是否正确？
2. **贡献归属**：H128 delta 与 Hadamard 设计归谁？`yiakwy-xpu-team` 与 m-a-p/YuE2 作者是什么关系？fork 的维护者是否就是论文作者？请确认公开署名与 "author" 指代。
3. **激活复用 vs 融合量化**：fork 的 `_act_cache` 激活复用（同一 x 共享 q/k/v、gate/up 的量化）与研究补丁的 `quantize_act_h128`+`gemv_int8_block_kernel` 是可分别归因的两层；正式路径两者同时使用。作者是否认可这种区分与归因？是否愿意把融合路径上游化？
4. **B4-Safe rows=1 更正**：B4-Safe 是不同 runtime 的 BF16-only rows=1/fused 投影实验；锁定的 INT8 `block_int8_gemv.cu` 与 BF16 `gemv.cu` 都是 `kRowsPerWarp=4`，锁定树里没有 rows1 符号/env。请确认更正措辞，以及是否要对保留 BF16 的 linear 做单独 dispatch 计数。
5. **24 GB / WDDM shared**：v1.4 的 B_p187 c1 达到 25,790 MiB torch reserved、Windows shared 5.88 GiB、28.66 GiB committed；157/384 候选 `peak_memory_mb`>24,576 MiB。这是否算 24 GB 卡的可接受部署故事？是否有更优的分阶段 offload 策略？我们拒写 "纯 24 GB 驻留"。
6. **评测器与 evaluator 身份**：v1.5 最终 1536 条 ASR repeat 是 native ROCm vLLM（vLLM 0.36.0+rocm101，非 0.19.1；1536/1536，0 errors，all-4-identical 384/384；NATIVE_PER_PASS=PASS），配 sdk prompt、sequential max_num_seqs=1、kv_cache_memory_bytes=2.5e9、greedy 4096。native transcripts 与 v1.4 fallback 并非逐字一致（text exact 4/384；native better 360 / worse 17 / equal 7）→ 新独立 PER 协议，不作 evaluator 等价；fallback ledger 保留 `v14_fallback_inherited/`。是否接受在联合稿中写 "native vLLM PER PASS (vLLM 0.36.0+rocm101; not 0.19.1; new independent PER protocol)"？
7. **ASR 配置差异**：v1.3→v1.4 只有 evaluator patch 0011（inner ASR batch 8→1）算打分相关改动；31 个音频相同槽位 PER 不同、2 个 winner flip 的归因属配置差异 + greedy near-tie 敏感。是否同意在联合稿披露并声明两个 ledger 不可混用？
8. **Q3O 工作已取消**：用户因显存不足决定取消全部 Q3O 相关工作（CANCELLED_BY_USER；0/384、证据归档、不补零、不再进行）。是否接受联合稿按四指标结果公开披露这一取消决定及容量证据（39.38 GiB streamed experts vs 23.47 GiB RAM）？
9. **标题与 "near-real-time" 措辞**：我们以离线加权 RTF 0.93815195（1.066× 实时）支持标题的 "near-real-time"，并在正文写明不是 streaming / TTFA / 全双工。AMD/作者是否接受 "Bringing Near-Real-Time Music Generation to AMD Radeon..." 作为联合标题、以及 "not an AMD-endorsed publication" 的草稿状态？
10. **官方 demo 的标签**：链接到 https://yiakwy-xpu-ml-framework-team.github.io/AMD-sglang-yue2/ 时标注为 "YuE2 authors' official demo (not an RX 7900 XTX measurement from this run)" 是否准确？demo 的模型/版本/硬件说明请提供。
11. **许可与引用**：CC BY-NC 4.0 的署名/非商用 wording，是否需要在联合稿首页显著位置；引用列表是否须加入 SGLang、Flash Float、WildSongBench 的正式条目（或官方 BibTeX）。
12. **是否适合联合发布**：在数值门 FAIL、forced replay FAIL、native vLLM PASS（0.36.0，非 0.19.1；独立 PER 协议）、F10 PASS 但 2048 CI 含 1.0 / natural 长度混杂、Q3O CANCELLED_BY_USER（用户决定，显存不足）、五指标 1920/960 未达的情况下，这些事实是否接受公开，是否仍愿意把本文作为 "engineering review" 而非 "full scientific qualification" 的联合稿。

## 5. 仍未完成 / 需要标注的未决项（回答 "是否已解决"）

- F02 HIP Graph 独立 replay 审计（含 DeepSelect）— **PASS（hook 级，23:25Z）**：19 请求、AR 43,701/43,701、NAR 1,216/1,216、topk 51/51、15/15 站点、0 eager fallback。
- F03 VAE V0/V1 数值 + 性能矩阵 — **数值阈值 PASS 但严格门 FAIL；性能 PASS**：44 V1×V0 start pairs / 11 inputs；8 项数值阈值全 PASS（worst max_abs 2.4244e-5、NRMSE 2.0729e-6、SNR 113.67 dB）；V1==v1.4 formal hashes；PCM24 非 bit-identical（0/11；FLAC 0/11）；supplementary fixed-evaluator paired validation 已执行：3/8 PER 相等、4/8 偏移 +0.13..+1.95 pp、0/8 新增截断、1/7 prompts winner flip (p105 c1→c0；B_p105_c0 6.355→0.198 on V0 audio) → no-winner-flip 条款未干净满足，`VAE_NUMERICS_PASS`=FAIL；无 bit-identical 或质量非劣声明；性能 14.83× steady-state（V0 473.47 s→V1 31.92 s）。
- F10 R/B 融合量化消融 — **PASS（带 caveats）**：23 对/46 member/15 session/0 failed；1024 1.1863× clear；2048 1.1491× CI 含 1.0 → 无明确加速；natural 1.0955× 长度混杂；overall stratified 1.1134× [1.0497,1.1858]。token-matched 仅 1024；不能写整曲普遍加速或质量结论。
- F06：batch8 直接回放、逐环境变量隔离 — 未做；**未修复**（没有 384×4 单配置 PER 重跑；成本约 5.72 h）。
- F04 B1 candidate 未获取 GPU 锁；无 B1 数字；extended 细节与边界探针未完成。
- F05 native vLLM：**PASS** — 1536/1536 native PER 行，0 errors，all-4-identical 384/384（vLLM 0.36.0+rocm101，非 0.19.1；sequential，kv cap 2.5e9）。native 与 fallback 非逐字一致 → 独立 PER 协议。
- F07 Q3O：**CANCELLED_BY_USER**（2026-12-27 用户因显存不足取消全部 Q3O 工作；0/384；证据归档，不补零，不再进行）；单音频磁盘 hybrid 等价探针未完成。
- F12 interim 远端验证 PASS：commit `072621e1bbd0e9052c74d68fc9cdf415906d9da2`（`REMOTE_VERIFICATION.json`，23:27:12Z；401 entries，0 mismatch，recompute equal，doc links 0 broken）。其后 native/F10/F03 更新需 lead 重新 commit/manifest/verify。

## 6. 开放问题（可直接回到本文件）

- Q1: 我们测量的 delta 是否就是作者意图的 "INT8 H128" 发布版？是否还有未在模型卡写出的校准/精度细节？
- Q2: `yiakwy-xpu-team` 的模型发布与 `yiakwy-xpu-ml-framework-team` 的 fork 是否同一团队？在联合稿中希望如何署名（个人/团队/组织）？
- Q3: 作者是否有官方 RTF / quality baseline 可以引用（作为 "not our measurement" 的 context），而不用我们编造对照？
- Q4: 是否允许我们引用 W7900D v1.3 的 76 条/旧结果作为"前一轮交叉平台对照"，只作 context？
- Q5: 官方 demo 的生成硬件、模型版本、采样设置是否有公开说明，可否作为 "prior author demo"，并明确不是本机测量？
- Q6: 是否建议把 `quantize_act_h128` 融合路径、24GB 池控制或 WSL2 适配整理成上游 patch 提交（以及由谁提交）？
- Q7: 作者是否愿意公开 review 本文件与 `BLOG_CLAIMS.md` 的 claim 表（含失败条目）后再决定联合稿的发布层级？

## 7. 反映与联系

请在具体 evidence 文件/claim ID 上留审阅意见。任何修改都会生成新快照并重算哈希；不静默改数字。**本文件不是发布稿，不构成 AMD 或作者的认可。**
