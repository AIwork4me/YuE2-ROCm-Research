# LIMITATIONS — v1.5 残留不确定性、未完成门与不可越界的结论

**Snapshot:** 2026-12-26T23:25Z (F02 addendum) · **Campaign:** YUE2-INT8-1.5-RX7900XTX-FINAL-QUALIFICATION · **Evidence root:** E.
本文件列出审阅者应看到的所有限制。`FINAL_ACCEPTANCE.json` 的失败门与可写边界与本文一致；claim 状态见 `BLOG_CLAIMS.md`。

## 1. 证据基础与适用边界

- **v1.5 没有新的全量生成**：384 条 is inherited v1.4 B0 ledger（同 sha256）；v1.5 新增的是复算、数值 RCA、ASR 审计、容量/工具链实验与审计钩子。任何 "v1.5 重新生成了 384 首" 的说法都不对。
- **单机、单 campaign**：一张 RX 7900 XTX 24 GB、一个 Windows/WSL2 主机、一个 ROCm 10.1 栈、一组冻结 seeds/协议。没有第二台 RX 7900 XTX 复现，没有跨 GPU/跨平台等价性。
- **没有同机 BF16 对照**：新 BF16 jobs = 0。不能作 INT8 vs BF16 的 speed-up、quality non-inferiority 或 "质量不下降" 判断；也没有同机 BF16 的 baseline。
- **W7900D（v1.3 H）与 RX 7900 XTX 不可混**：H 的数字（含 1154/64 replay、旧数值、旧速度）只用于跨平台 ASR 审计与 winner 对比，不是本机测量；H 有 76 条 generation、304 ASR repeats 等旧数据，不进入 384 分母。
- **v1.5 不是 AMD 认证，也不是作者认可的发布**。PR #55/#56 仍 OPEN（0 review），PR #57 是 draft；没有上游合并。

## 2. 未完成门与缺失数据（影响）

| 项 | 状态 / 缺口 | 影响 |
|---|---|---|
| Q3O | **0/384**（Q3O_FULL_PASS=BLOCKED） | 没有 Q3O 分数，没有五指标表，也没有 1920/960 完整；选优是四指标选优。`WSB_1920_PASS`=FAIL、`SELECTED_960_PASS`=FAIL。 |
| F02 HIP Graph / DeepSelect | **PASS（hook 级，23:25Z）**：19 请求；43,701/43,701 AR replay；1,216/1,216 NAR；51/51 topk 调用；15/15 hook 站点；0 eager fallback | 通过但只是 hook 级：同一 worker 内源码级 audit hook（不是外部硬件计数器）；torch.profiler 仅 CPU ops（0 kernel events），无 kernel 级 topk 计数；输出与 uninstrumented 逐位相同（short、zh_full；墙钟 +1.7%/+0.35%）。不能写 "kernel 级 topk 已计数"，也不能用响应标签当证据。 |
| F03 VAE | 快照时仅有 smoke | VAE_NUMERICS_PASS / VAE_PERFORMANCE_MEASURED=PENDING；没有 v1.5 bit-identical/speedup 结论。 |
| F10 R/B | **PARTIAL**：1024 预算组 10 对完成（ratio-of-sums 1.186345，CI [1.184537, 1.188321]，10/10>1）；2048 0/5、natural 0/8 缺；forced replay null；semantic tokens 10/10 不同 | PERFORMANCE_ATTRIBUTION_COMPLETE=PENDING；scope 到 1024-budget 组，不能作 equal-output 或整曲结论。 |
| F04 B1 candidate | 未获得 GPU 锁，无数字 | 无 B1 结论；生产 B0 未改；extended 细节与边界探针未做。 |
| F06 剩余 | env 逐变量隔离、H 侧 batch8 回放未做；**未修复** | 31 个 PER 差与 2 个 winner flip 保留；两个 ledger 是不同 evaluator 配置；不能混用或声称 "已修复/一致"。 |
| F05 native vLLM | **PENDING**：单音频 native 证明（kv cap 2.5e9 后）；0/1536 native 正式行 | NATIVE_PER_PASS=PENDING；单音频 B_p108_c1（215 tokens，native PER 0.02075 vs fallback 0.06415，非逐字一致）；所有 ledger ASR 是 fallback；不能写 "native PER 完成" 或评测器等价。 |
| F12 | interim PASS at 072621e1…（401 entries，0 mismatch，recompute equal，doc links 0 broken）；后续 F05/VAE/F10 更新需重验 | GITHUB_PUBLISHED / REMOTE_VERIFIED=PASS（interim）。不要把这之后的未提交改动称为 remote verified；最终 commit 由 lead 重验。 |

### 2.1 F02 的边界（PASS 后仍成立）

- Replay 计数来自**同一 worker 进程内的源码级 audit hook**（每次真实 replay 调用一条事件），独立于 token 计数但不是外部硬件计数器。
- torch.profiler CPU+CUDA trace 在本次 ROCm build 上只记录了 CPU ops（23,009 cpu_op / 0 kernel events）；rocprof 未采集 → **没有 kernel 级 topk 计数**。DeepSelect 是 hook 级 PASS：真实 sampler 路径 topk_call 计数 + capture-body 记账 + step-graph 分支门槛 + 响应字段，不叫 kernel trace。
- 不是 NVIDIA DeepSelect；ROCm 上该名字指向 flash-float AMDGPU adapter（`fast_topk_amdgpu`）。
- 仪器化只读、env-gated；输出（token 数组、latent、音频 sample 数据）与 uninstrumented 会话逐位相同；计时差在噪声内（short +1.7%，zh_full +0.35%）。
- 1 条 warmup、2 条小 trace 探针、uninstrumented 会话不属于 6 个覆盖项；`source digest` 因 F04 reference 补丁 + F02 audit 补丁变为 6d6a002d…（不是 v1.4 baseline 55f85be4…）。

## 3. 质量数字的统计与测量限制

- WildSongBench 是 192 个 prompt（94 zh / 98 en）× 2 候选 = 384 槽；不是对任意 prompt、任意模型或任意分布的估计；没有外部验证集。
- **选优 192 是四指标选优**（Q3O 缺）。描述性均值与 CI 不能外推为 population estimate；bootstrap 只对该数据集给区间，不是显著性/非劣检验；未做多重比较校正；语言分层 CI 只给总体 two-sided 95%。
- **全 384 micro PER 不是质量估计**：被保留的 ASR 截断循环抬高（最高 B_p088_c1 2838.1%）；不能拿 37.616932% 当 "模型质量"。选优 192 也只是描述性，不是 "benchmark score = X"。
- 没有人工听音研究（v1.5 无 listening）；没有 BF16 对照；没有同质量的人/模型偏好（no preference claim）。
- **生成侧截断**：10 个候选命中至少一个生成 cap（ABC 8 个、semantic 6 个、4 个两者都）；3 个（B_p118_c0, B_p113_c0, B_p164_c1）在选优 192 里。旧文案 "all 384 EOS/EOS" 是错的。
- **ASR 截断/空转写**：20 个候选 4/4 截断（80 repeats）、9 个候选空转写（36 repeats）、5 个 PER>100%；5 个选优候选 4/4 截断。全部保留，没有过滤。这些是真实失败模式，可能拉低均值并改变选优。
- **winner 变化**：56/192 prompt 相对 v1.3 H 改选；57 个双候选音频相同中 2 个 flip（p075, p114）。这是 evaluator 配置差异（E06）的后果，不是音频变化。解读混合 ledger 的 "质量变化" 不成立。
- 只有 v1.4 D 的 transcript text 存有；H 的 public ledger 无 transcript 文本、没有 `asr_internal_batch` 字段、没有 evaluator 环境收据。跨平台审计只能比 per/edits/hyp/tokens，不能比 H 的转录文本。
- 我们只能复核公开 ledger；不能独立核实 v1.4 supervisor 的每条日志/运行（部分 receipts 私有）。

## 4. 性能与内存限制

- RTF 是**离线** `client_wall_s / audio_seconds`（successful requests），不是 streaming、不是 TTFA、不是全双工、也不是稳态吞吐 SLA。
- 监督窗口包含 supervisor 重启/加载/warmup/retry：成功请求 22.60 h；batch wall 28.27 h；监督窗口 43.68 h（35.92 h 剔 7.24 h pause）。不要只引 0.93815 而隐藏启动/重试开销；反之也不能把整段墙钟全算成生成时间。
- 阶段分解是 device-reported 秒；client wall 与 server inference 有 HTTP/传输差异。VAE decode 仅占 3.77% client wall，所以 "VAE 加速 ⇒ 整曲 RTF 大改" 不成立。
- **24 GB 边界**：`peak_memory_mb`（torch max reserved）median 23,919、P95 25,686、max 26,406 MiB，157/384 > 24,576 MiB。v1.4 Windows 1Hz 计数（B_p187 对）显示 shared spill 5.88 GiB（c1），不是纯 24 GB 驻留；WDDM shared 从不是 dedicated VRAM。并非所有 384 都有 Windows sampled counter（只在 v1.4 的 pair/probe 采样），所以不能宣称 "全 384 的 shared 数字"。
- F10 只有 1024 预算组部分结果（10 对）；不能归因整曲或 equal-output（semantic tokens 10/10 不同）；2048/natural 与 forced replay 缺；没有 VAE speedup 结论；历史 W7900D 1.2326×/1.1217× 不能搬用到本机或整曲。
- 计时是开发期 campaign，有并发/重启/热缓存影响；机器是 WSL2 + WDDM，不是裸 Linux；没有温度/频率记录（`TEMP_FREQ_AVAILABILITY.json` 显示不可用）。

## 5. 数值限制（F04）

- 原始 `dequant_relative_l2_max` FAIL（0.00151846 > 1e-4）**保留**，阈值未改。
- "修正参考"（fp64 rotation、正确舍入 scale）是 v1.5 后验冻结在 `analysis/f04/REFERENCE_CORRECTION_PREREG.md` 的参考修正；它只改 reference path。它是额外证据，不是改写原 FAIL 的理由；也不能把 activation-level PASS 当成整个 F04 门 PASS。
- 强制回放 R/B 仍 FAIL：top-1 0.961738<0.99，rel L2 max 0.059733>0.01。只在 **一条** B_p187_c0 轨迹（9435 步，固定 token 序列）上做；不是全 384 的数值验证；没有多 seed/多轨迹的聚合；不代表产生输出质量。
- 扩展验证部分完成：1/24,657,920 mismatch（B_p031_c0）的 module/element/dequant 细节未测；边界/随机压力探针（zeros、near-zero、threshold、extremes、all-ones、alternating、sparse、uniform、randn scales、near-half-tie）未完成。原始 2310-call capture 与扩展不能完全等同。
- B1 候选未完成、未构建正式；无 B1 数字；不能把旧 384 的音频/评分归给 B1；B0 的 applicability 证据是 kernel/extension/ISA 相同 + reference path 改动。source-tree digest 因 reference path 修改而变化，后续 F02/F10 的 source digest 与 v1.4 不同——这是参考路径变更，不是生产 kernel 变更。
- 同量化输入 GEMV exact 只证明 kernel 算术（same quant input）；不是 INT8-vs-BF16 精度、不是 lossless。
- 静态 ISA 的 16 条 `v_dot4_i32_i8` 不提供动态 per-step 调用数/利用率；不要把静态数当动态计数。

## 6. ASR 与 native vLLM 限制

- 所有 1536 repeat 是 `transformers-rocm-fallback`，不是 native vLLM；不得写 "native vLLM PER" 为已完成结果。native 的正式 1536 行尚未运行。
- vLLM 实验的是 **0.36.0+rocm101**（Py3.14），不是任务指定的 0.19.1；0.19.1 只有 ROCm 7.2.1 wheel。0.36.0 加载模型用 83.17 s；第一条真实音频最初在 audio encoder `F.conv2d` 报 `hipErrorInvalidValue`（20/20 探针）；独立 conv2d 全通过，根因是 KV 内存压力，用 `kv_cache_memory_bytes=2.5e9` 修复后单条 native 转写成功（B_p108_c1：215 tokens，native PER 0.02075 vs fallback 0.06415，text/phoneme/PER 均非逐字一致）。**这是单音频证明，不是 1536/1536 qualification**；正式 native PER 未跑（0/1536），NATIVE_PER_PASS=PENDING。
- ASR 差异归因是 configuration-level：patch 0011 inner ASR batch 8→1 + near-tie。H 侧是否真的以 batch8 跑、H 的 exact transcript、H 的 env 都不可核实（推断自 pre-0011 代码）；直接 batch8 回放与逐变量 env 隔离未做。
- 未修复：没有单配置 384×4 重跑（约 5.72 h）；两个 ledger 不可混；任何 "既然同一音频，PER 应相同" 的推断是错的。
- 复现性结果：完整 v1.4 env 下 D1/D2 8/8 精确匹配 v1.4；E1 缺 env 的设置 deterministic 但不同。这说明 env 是条件的一部分，但不能说明哪个变量；也不能说 "任何机器/环境都能复现"。

## 7. Q3O 限制

- 0/384；不能给 Q3O 分、Q3O 均值、Q3O 选优或五指标结论。没有 zero fill、没有替代模型、没有借用 W7900D Q3O 分数。
- 容量算术基于一次 free-VRAM 测值（23.48 GiB）与 frozen planner；在不同系统状态可能不同。13/35 load test 只证明能 load，不证明端到端数值等价或完整 384 能完成。
- 单音频 disk-hybrid 等价探针尚未完成（import gate 曾失败，fix 后排队）；预期 ~15–50 h 的完整 384 timing 是估算，不是实测；没有产出 Q3O 数值。
- 需要 ≥48 GB VRAM 节点（v1.3 路线 6.33 h）或 ≥~45–50 GiB host RAM + memlock ≥40 GiB（stock pinned）。当前无授权外部节点。

## 8. 溯源、版本与复现限制

- v1.5 的 interim 远端验证 commit 为 `072621e1bbd0e9052c74d68fc9cdf415906d9da2`（2026-12-26T23:27:12Z 的 `REMOTE_VERIFICATION.json`，401 entries，0 mismatch，recompute equal）。其后还有 F05/VAE/F10 的文档更新尚未进入该 commit——最终 commit 由 lead 重新 commit/manifest/verify；任何文件改动都需重算 manifest，旧 hash 即过期。
- 部分原始数据（音频、latent、tokens、server 日志、完整 ASR transcript、缓存、模型权重、两个 runtime）只在本地，不能进公开包；公开的是 hash/manifest 与汇总。没有这些本地数据的人不能逐位重跑生成；重生成需要完整模型与约 36 h 监督时间（v1.4 记录 35.92 h active）。
- 官方 listening demo 是作者的，不是本机测量；我们不控制其内容、版本或硬件；不能对它做本机验证。
- 许可：权重 CC BY-NC 4.0（非商用）；本报告不是法律意见；联合发布前需作者/AMD 法务确认。
- 评测器/数据许可与第三方 asset 各自保留；公开包不重新分发受限歌词/音频。

## 9. 审阅者可能提出的反对意见（预先列出）

1. "数值门都 FAIL 了，怎么还能叫 qualification？" → 这是 **engineering review snapshot**，不是 full scientific qualification；`FULL_SCIENTIFIC_QUALIFICATION`=NO。我们诚实保留 FAIL、不做 lossless 声明。
2. "修正参考是不是把失败改小？" → 修正参考在 `REFERENCE_CORRECTION_PREREG.md` 另立冻结，只改 reference path；旧 FAIL 保留；forced replay 仍 FAIL。阈值未改。
3. "Q3O 缺了，四指标选优不是 WSB 选优。" → 正确；文档处处写四指标选优；WSB_1920_PASS=FAIL、SELECTED_960_PASS=FAIL；不给五指标结论。
4. "native vLLM 没跑，为什么叫 ROCm 博客？" → 不叫 native evaluator。native 侧只写 build + load + 单音频证明，并明确 formal 1536 pending；四指标表来自 fallback。NATIVE_PER_PASS=PENDING。
5. "24 GB 卡为什么 shared 5.88 GiB？" → 是 WDDM shared spill；没有写纯 24 GB 驻留；157/384 `peak_memory_mb`>24,576 MiB。
6. "v1.5 没有新生成，凭什么算独立验证？" → v1.5 是 independent recompute/verification；没有声称新生成。它重验了 input hashes、数据完整性、环境 8/8、ISA、数值 RCA 等。
7. "数字和旧 v1.4 文档对不上（EOS、4/6/8 快照）" → 旧 v1.4 正文的 stale snapshot blocks 已被此 v1.5 快照取代；我们修正了 "all 384 EOS/EOS" 与混合快照问题。
8. "作者/AMD 同意了吗？" → 没有。`AUTHOR_REVIEW.md` 列出待确认项；`V15-ENDORSE-01` 明确不是背书。

*本文件与 `FINAL_ACCEPTANCE.json`、`BLOG_CLAIMS.md` 同步；有冲突以原始数据和 claim 状态为准。*
