# 让近实时音乐生成跑上 AMD Radeon：用 ROCm 与 INT8 量化优化 YuE2

> 英文候选标题：*Bringing Near-Real-Time Music Generation to AMD Radeon: Optimizing YuE2 with ROCm and INT8 Quantization*
>
> **送审稿 — v1.5 证据快照，2026-12-26T23:31Z（F02/F05/F12 addenda；23:00Z 初稿；2026-12-27 07:31 CST）。** 本文是面向 YuE2 作者与 AMD 审阅的联合技术博客候选稿，**不是** AMD 已背书或作者已批准的发布稿，也不代表上游合并或 AMD 认证。文中每个数字都带 `BLOG_CLAIMS.md` 的 claim ID；逐文件证据地图见 `EVIDENCE_INDEX.md`。未特别注明时，路径相对于 v1.5 证据根目录 `execution-v1.5/rx7900xtx-final-qualification/`，`D/` 指 v1.4，`H/` 指 v1.3。

**一页结论。** 在一张 AMD Radeon RX 7900 XTX 24 GB 上（Windows 11 + WSL2 + ROCm 10.1.0），YuE2-3B 配合已发布的 INT8 H128 delta，为 192 个 WildSongBench prompt（各 2 个候选）完成了 **384/384** 条正式候选歌曲：从歌词与风格到 48 kHz 双声道 FLAC 的完整链路。384 条请求合计的**离线加权 RTF 为 0.93815195**（1.066× 实时），308/384 条 RTF 小于 1。[V15-GEN-01, V15-GEN-03] WildSongBench 五个指标完成四个：**1536 次 ASR repeats**、**1536/1920 个候选指标值**、192 条选优、**768/960 个选优指标值**；选优 192 条（四指标选优）的描述性均值为 micro PER **17.4069%**、SongBench **6.716364**、MuQ-MuLan **0.504464**、AllMusicCaps **0.410076**，**Q3O 缺 0/384**。[V15-WSB-02, V15-WSB-04]

**四条边界必须和结论写在一起，不能藏进脚注。**（1）原始阈值的 INT8 数值门是 **FAIL**：继承的 dequant 相对 L2 最大 0.00151846 > 1e-4，强制回放检验也失败（top-1 0.96174 < 0.99；相对 L2 最大 0.05973 > 0.01）。[V15-NUM-01, V15-NUM-04, V15-NUM-08]（2）**native ROCm vLLM PER 尚未取得资格**：表后的 1536 次 ASR repeat 全部是 `transformers-rocm-fallback`。native 侧，vLLM 0.36.0+rocm101 在隔离 Python 3.14 环境里 83.17 s 载入 Qwen3-ASR；第一条真实音频先在 audio encoder `F.conv2d` 报 `hipErrorInvalidValue`（20/20 探针），根因是 KV 内存压力，用 `kv_cache_memory_bytes=2.5e9` 修复后产出了一条 native 转写（B_p108_c1，215 tokens，native PER 0.02075 vs fallback 0.06415，并非逐字一致）；正式 1536/1536 native PER 尚未运行（0/1536）。[V15-VLLM-01, V15-VLLM-03]（3）**Q3O 缺失**：0/384，被实测的 24 GB 容量限制阻塞，因此 `WSB_1920_PASS` 与 `SELECTED_960_PASS` 都是 FAIL。[V15-Q3O-01, V15-WSB-02]（4）**RTF 0.93815 是离线请求到响应的吞吐**，不是流式，不是首音频延迟，也不是全双工。[V15-GEN-06]

## 1. 问题：在 24 GB 的 Windows 显卡上生成一整首歌

YuE2-3B 的生成链是：文本与歌词 → ABC 符号计划 → 25 Hz semantic 声学 token → NAR flow matching（32 步 midpoint）→ legacy VAE（FP32，core 1024，halo 16）→ 48 kHz 双声道 FLOAT WAV → PCM24 FLAC。基础模型、legacy VAE 与 INT8 H128 delta 的修订版本都固定在 `AUTHOR_REVIEW.md` §2 与 `D/RUNTIME_FINGERPRINT.json` 中。[V15-CREDIT-01]

本文讲的是怎样让这条链路在一张消费级 AMD Radeon 显卡的 Windows 环境里跑起来，以及怎样诚实地测量它。机器是 Radeon RX 7900 XTX（gfx1100，48 CU，25,728,102,400 B 显存），WSL2 Ubuntu 24.04，隔离的 ROCm 10.1.0 栈；唯一的 GPU 接口是 `/dev/dxg` + DXCore，没有 `/dev/kfd`。[V15-ENV-01] 这不是厂商开箱即用的组合：它由固定版本的 PyTorch 2.14.0+rocm10.1.0、HIP 7.16.26385、Triton 3.8.0+git669b31ac、Python 3.12.3 构成，并在 v1.5 通过 8/8 运行时检查，`/proc/self/maps` 中 0 个旧 ROCm 库。[V15-ENV-02]

这不是 AMD 认证配置，而是围绕已发布模型和 `yiakwy-xpu-ml-framework-team` SGLang fork 搭建的独立复现环境。哪些来自 YuE2 作者、哪些来自 fork、哪些来自本次资格验证工作，边界见 `AUTHOR_REVIEW.md`。

## 2. 到底哪一部分是 INT8，哪一部分不是

`YuE2-3B-INT8-H128` 是一个 **delta**，不是独立模型。它量化 **AR decode 的 165 个线性层**：165 个 `weight_int8` + 165 个 `weight_scale`（共 330 个 key），做归一化 Hadamard-128 旋转、逐输出行 weight scale、每 token 每 128 通道 activation block scale。它**不**量化 prefill、`lm_head`、V 投影、9/16/17 层 down、NAR 与 VAE；这些仍是 BF16/FP32。[V15-CREDIT-01；D `ACCELERATION_AUDIT.md` §1]

执行路径与 checkpoint 同样重要。冻结的 B 路径使用本资格验证线的研究补丁：0001 加入融合的 `quantize_act_h128` 激活量化与 `gemv_int8_block_kernel`；真实 server identity 报告 `patched_modules=165`、`quant_dispatch.mode=fused`、`symbol=quantize_act_h128`，extension 为 `yue2_int8_block_gemv_12c4e7fc6b19df56`，`extension_symbols={linear:true, quantize_act_h128:true}`。[D `ACCELERATION_AUDIT.md` §2.1；V15-NUM-06]

gfx1100 设备码里有 **16 条 `v_dot4_i32_i8` 指令**，GEMV 与激活量化两个 kernel 都在（设备码 sha256 `62b4d39c…`，object `7289797e…`，`.so` `37dacb4b…`）。这才是 INT8 硬件证据——不是 WMMA。[V15-NUM-06] 对早前稿件的更正：这条 INT8 GEMV 是 **`kRowsPerWarp=4`**。所谓 "rows=1" 的 B4-Safe 是另一个运行时里的 BF16-only kernel，从未是活跃的 INT8 路径，不能当作 INT8 加速证据。[V15-CREDIT-01；D `B4_SAFE_REVIEW.md`]

## 3. 我们跑了什么，分母如何定义

v1.5 **没有**重新生成；它审计并独立复算继承的 v1.4 B0 ledger，并新增验证实验（INT8 数值、图 replay 钩子、VAE、R/B 归因、ASR 可复现性、native vLLM、Q3O）。[V15-ENV-04] 384 槽位 ledger 是 192 prompt × 2 候选——94 个中文、98 个英文 prompt——每槽 `status=success`、`attempts_used=1`。[V15-GEN-01]

协议是冻结的：cot=full、CFG=1.0、ODE32 midpoint、ABC ≤ 4096 token、semantic ≤ 9000 token、分阶段重置 seed。没有丢 prompt，没有按 seed 去重，没有删除截断，没有按质量筛行。[D `SCOPE.md`；`PREREGISTRATION_V15.json`]

**图执行是真的，不只是一个标签。** 在 384 ledger 之外的一次 19 请求审计中，同一 worker 内的 env-gated hook 统计到 **43,701 次 AR 主图 replay**（期望 43,701；9,814 abc + 53 transition + 33,834 semantic）、1,216 次 NAR velocity replay、8/8 AR capture、0 eager fallback；19/19 请求对账通过。DeepSelect 兼容的 step-graph 分支 19/19 进入，51/51 次 top-k 调用走 fused small-k AMDGPU 路径。token 数组、latent、音频样本数据与 uninstrumented 会话逐位相同。这是 hook 级证据（无 device 侧 top-k 计数）。[V15-GRAPH-01, V15-DS-01]

审计中我们更正了一点：**并非所有歌曲都以自然 EOS 结束**。376/384 条 ABC 和 378/384 条 semantic 序列以 EOS 结束；10 个候选至少命中一次生成上限（8 个 ABC、6 个 semantic、4 个两者都命中），其中 3 个被选优。[V15-GEN-02] 它们仍留在 ledger 中。任何 "384 条全部 EOS/EOS" 的说法都是错的，已删除。

### 离线吞吐

| 统计（全 384 候选） | 数值 |
|---|---:|
| 加权 RTF = Σ client_wall_s / Σ audio_seconds | **0.93815195** |
| mean RTF | 0.921264 |
| P50 RTF | 0.910882 |
| P95 RTF | 1.106166 |
| min / max RTF | 0.726559 / 1.223540 |
| RTF < 1 | **308 / 384**（80.2%） |
| Σ client_wall_s | 81,364.538 s（22.60 h） |
| Σ audio_seconds | 86,728.528 s（24.09 h） |

[V15-GEN-03] 分语言数字见 `WSB_FULL_RESULTS.md` §5，仅为描述性，不是等价性声明。

时间花在哪里（全 384，device-reported 秒）：ABC 11,815.1 s（占阶段合计 14.5%）、semantic 42,853.4 s（52.7%）、NAR 23,494.8 s（28.9%）、VAE decode 3,068.0 s（3.8%）、VAE write 56.6 s。VAE decode 占 81,365 s client wall 的 3.77%，所以孤立的 VAE 加速对整曲 RTF 的影响只能在这个份额内。[V15-GEN-04] semantic 是最大阶段，NAR 次之。

这是单次 campaign 的**离线**结果。384 条成功请求共花 81,364.5 s client wall；整个有监督的 campaign 跨 157,255.0 s（43.68 h；扣除一次 7.24 h 暂停后 35.92 h），期间有 35 次 supervisor 启动、245 次 batch 启动 / 248 条 batch 记录、17 次 blocked-slot 事件、2 次隔离的 partial run。batch wall 之和更大，因为每个 batch 都要重启 server 做 load 与 capture。这些是开发期 campaign 的墙钟，不是稳态吞吐承诺。[V15-GEN-05]

## 4. 384 首歌得分如何——把分母说清楚

WildSongBench 使用冻结协议 2026.09.09.2。五个指标完成四个，第五个 Q3O 缺失。因此下面所有表都是**四指标**结果。[V15-WSB-02, V15-Q3O-01]

| 范围 | n | micro PER | SongBench | MuQ-MuLan | AllMusicCaps | Q3O |
|---|---:|---:|---:|---:|---:|---:|
| 全部 384 候选 | 384 | 37.616932% | 6.709830 | 0.501164 | 0.405755 | 缺失（0/384） |
| 选优 192（四指标选优） | 192 | 17.406889% | 6.716364 | 0.504464 | 0.410076 | 缺失（0/384） |

[V15-WSB-03, V15-WSB-04] micro PER = 100 × Σ edits / Σ reference phonemes；其余三个是同一 n 上的算术平均。全 384 的 micro PER 被保留的 ASR 截断循环抬高，**不是**质量估计，列出只为完整性。选优 192 的数字描述的是单次 campaign、单套 192-prompt 测试集、四指标选优——不外推，也不构成 BF16 对照。[V15-WSB-10]

选优规则是冻结的：候选级 min(PER, edits, |hyp−ref|, repeat_index)；prompt 级 min(PER, edits, |hyp−ref|, candidate_index)；胜者携带全部五项指标。Q3O 缺失，所以 "选优 192" 只是四指标选优。[V15-WSB-07]

**Bootstrap。** 以 prompt 为重抽样单位、按语言分层、20,000 次、seed 74074、双侧 95% percentile CI：选优 192 的 micro PER [15.0720, 20.0303]，SongBench [6.66559, 6.76478]，MuQ-MuLan [0.48999, 0.51885]，AllMusicCaps [0.38892, 0.43117]；全 384 区间见 `WSB_FULL_RESULTS.md` §4。[V15-WSB-06] 这是该数据集上的描述性区间，不是优劣或非劣检验。

**弱行保留。** 20 个候选的 4 次 ASR repeat 全部在 4096-token 上限截断（80 次 repeat），9 个候选的转写为空（36 次 repeat），5 个候选 PER > 100%（最高 B_p088_c1 为 2838.1%），5 个选优候选是 4/4 截断。没有删行，也没有补零。[V15-WSB-09]

**胜者变化。** 对比 v1.3 W7900D ledger，192 个 prompt 中 56 个改变胜者；57 个双候选音频完全相同的 prompt 中有 2 个翻转（v1.4 D 胜者 → v1.3 H 胜者：p075 c1→c0；p114 c0→c1）。[V15-WSB-08] 这不是音频差异，见下一节。

## 5. 评测器问题：同一段音频，不同的 PER

v1.3（W7900D，48 GB）到 v1.4（RX 7900 XTX，24 GB）之间，223/384 个槽位的 FLAC、PCM24、prepared MP3 哈希完全相同。其中 31 个 PER 不同，12 个相差超过 1 pp，5 个超过 5 pp，最大 +72.3935 pp，在 B_p085_c1（D 100.00% vs H 27.606%）。57 个 prompt 双候选音频都相同，其中 2 个胜者翻转。[V15-ASR-01]

我们做了溯源，而不是把它糊过去。两个评测器之间唯一与打分相关的改动是 patch 0011：把内部 ASR batch 设为 1（v1.3 使用配置值 8——这是从 0011 之前的代码路径推断的，H 没有记录该字段），并被 greedy Qwen3-ASR 解码的近平分敏感性放大。音频、打分公式、截断、模型、tokenizer、选优规则都没有不同；截断只能解释 31 个中的 1 个。[V15-ASR-02]

在**完整 v1.4 worker 环境**下（OMP_NUM_THREADS=8、FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE、wsb_eval 的 cache/HF 路径），内部 batch 1 可以精确复现 v1.4 PER：p065_c1 单独跑和原 8 候选 batch 都 8/8 槽逐项相同，含 transcript 文本。缺了这些环境设置的探针会给出确定但不同的值（7/8 与 v1.4 不同）——所以 worker 环境是可复现条件的一部分。[V15-ASR-03]

有两件事**没做**：H 侧的直接 batch8 回放和逐变量环境隔离仍待完成；差异也**没有被修复**。H 与 D 两个 ledger 仍是两种不同的评测器配置，不能混用。单配置重跑 384×4 PER 约需 5.72 h。[V15-ASR-04, V15-ASR-05]

## 6. INT8 数值：一个保持红色的门

原始 v1.4 激活检验未过冻结阈值：dequant 相对 L2 最大 **0.00151846** > 1e-4（scale 相对差 1.0587e-7 PASS；量化码一致率 0.99989164 PASS；最大码差 1 PASS；同量化输入 GEMV exact 1.0 PASS）。FAIL 保留，不改写。[V15-NUM-01]

RCA 发现不匹配主要来自参考实现而非 kernel：668 个不匹配码里有 651 个是因为旧参考把 scale 算成 `amax * float32(1/127)`（倒数乘法），而不是正确舍入的 `amax/127`；17 个来自 bf16-matmul 与 fp64-butterfly 旋转舍入的差异。改用修正后的精确参考（fp64 旋转 → 一次 bf16 舍入 → amax → 正确舍入的 fp32 scale → RNE → clamp；冻结在 `analysis/f04/REFERENCE_CORRECTION_PREREG.md`，只改参考路径，生产 B0 kernel 不动）后，同一个 B0 kernel 得到 **0/6,164,480** 码不匹配、dequant 相对 L2 0.0——六个 activation-level `kernel_tolerance` 项 PASS。[V15-NUM-02]

但这不是数值门的全部。在一条完整 B 轨迹（B_p187_c0，9435 步）上的强制回放 R/B 对比**未过**原阈值：top-1 一致率 **0.961738** < 0.99，相对 L2 最大 **0.059733** > 0.01（中位 0.006754）；首次 top-1 分叉在第 210 步。[V15-NUM-04] 扩展采集（新增 4 条请求，24,657,920 码）在修正参考下只有 1 个不匹配；与原采集合并为 30,822,400 码中 1 个——但扩展采集是部分的（那个不匹配的细节与边界探针未测）。[V15-NUM-03] fp64-butterfly 的 B1 候选曾尝试，但始终没拿到 GPU 锁；没有 B1 数字，生产 kernel 也没改。[V15-NUM-07]

**F04 数值门是 FAIL。这里没有任何 "无损"、"非劣" 或 "全部阈值通过"。** 同量化输入 GEMV 逐位一致是 kernel 算术检验，不是质量结论。由于生产 B0 二进制未变（kernel sha、extension、`.so`、设备码、ISA 都相同；只有 `int8_h128.py` 的参考路径改了），384 条 v1.4 B0 生成/评分仍是 B0 ledger。[V15-NUM-05, V15-NUM-08, V15-NUM-09]

## 7. native vLLM、Q3O、HIP Graph 与仍然开放的部分

**native ROCm vLLM PER 尚未取得资格。** vLLM 0.19.1 只有 ROCm 7.2.x / Python 3.12 的 wheel，装不进冻结的 ROCm 10.1 栈（且禁止安装 ROCm 7.x）。我们按单独补充协议在隔离的 Python 3.14 环境里构建了 vLLM 0.36.0+rocm101；`Qwen3ASRForConditionalGeneration` 用 83.17 s 载入了冻结的 Qwen3-ASR-1.7B 快照。第一条真实音频最初在 audio encoder 的 `F.conv2d`（`qwen3_omni_moe_thinker.py:569`）处报 `hipErrorInvalidValue`（20/20 探针）；独立 conv2d 全部通过，根因是 KV 内存压力，用 `kv_cache_memory_bytes=2,500,000,000` 修复。之后一条 native 转写成功：B_p108_c1（132.24 s，EN），215 tokens，finish=stop，5.037 s，native PER 0.02075（11/530）vs v1.4 fallback 0.06415；二者并非逐字一致。这是单音频证明，不是门：正式 1536/1536 native PER 仍待运行（0/1536），NATIVE_PER_PASS = PENDING。表后所有 ASR repeat 是 `transformers-rocm-fallback`。[V15-VLLM-01, V15-VLLM-02, V15-VLLM-03]

**Q3O 缺失。** 在 23.48 GiB free VRAM 下，冻结 planner 选 13 个常驻 / 35 个流式 expert 层。35 个流式层需要 39.38 GiB expert 权重，而 WSL RAM 23.47 GiB、memlock 64 MiB：原版 pinned hybrid store 不可行。13/35 分层加载在 24 GB 上能成功（76 s，17.46 GiB allocated，9.46 GiB host high-water），磁盘 mmap expert store 也在张量级相等——但端到端单音频等价探针和全 384 评分没有完成。Q3O 为 0/384、PENDING，绝不补零。[V15-Q3O-01, V15-Q3O-02, V15-Q3O-03, V15-Q3O-04]

**HIP Graph 与 DeepSelect 已验证（hook 级）。** 在 23:00Z 截稿之后，F02 完成了 19 条请求的 instrumented 矩阵。真实 worker 中 env-gated 的审计 hook（digest c090b684…，15/15 必需站点，worker pid 匹配）观测到 **43,701 次 AR 主图 replay**（9,814 abc + 53 transition + 33,834 semantic），与独立期望值完全相等；**1,216 次 NAR velocity replay**（每条 64 = 2×32 ODE 步），8/8 AR capture，0 次 eager fallback。token 数组、latent 与音频样本数据与 uninstrumented 会话逐位相同（short、zh_full），墙钟 +1.7% / +0.35%。DeepSelect 在 hook 级 PASS：51/51 次 topk 调用有账（19 次 eager first sample + 24 次 capture warmup + 8 次 capture body；`topk_calls = 1 + 4×captures`，19/19），全部走 fused small-k AMDGPU top-k 路径（k=100，k_pad=512），无 fallback。限制：这是同一 worker 内的源码级审计 hook，不是硬件计数器；torch.profiler 只记录了 CPU ops（0 kernel events），因此没有 kernel 级 top-k 计数。[V15-GRAPH-01, V15-DS-01]

**本快照还在跑的部分。** F03 VAE V0/V1 数值与计时矩阵、F10 R/B 融合量化消融在本稿冻结时未完成。[V15-VAE-01, V15-PERF-01] 本稿不写任何 VAE 或 R/B 加速结论。响应中的 `cuda_graph` / `deepselect_step_graph` 等字段仍是代码路径标签，不是计数器——graph 结论来自 hook 审计。[V15-GRAPH-02]

## 8. 24 GB 边界与内存故事

24 GB 的故事不是 "装得下"。v1.4 容量补丁 0003 将 NAR active velocity shape 限制为 1、全局 idle AR session 上限 1，并修好池满 fallback 丢失 `query_chunk_size` 的问题。在该策略下 384 槽 campaign 完成——但 Windows 1 Hz 计数器对长曲 B_p187 pair 的观测是：c0 达 23,170 MiB torch max reserved（Windows dedicated 23.42 GiB、shared 2.54 GiB），c1 达 25,790 MiB（committed 28.66 GiB、**shared 5.88 GiB**）。shared memory 不是 dedicated VRAM。全 384 ledger 中，157 个候选的 `peak_memory_mb` > 24,576 MiB（torch reserved）。因此我们不写 "纯 24 GB 显存驻留"。[D `VRAM_24GB.md` §4；V15-GEN-03, V15-GEN-07]

这也解释了 §7 的 Q3O 容量结果为何对联合叙事重要：这张 24 GB 卡可以带着共享显存回填生成 384 首歌，但 30B 的 Q3O 评审模型在冻结引擎下装不进同一预算。

## 9. 试听

本送审稿给出的试听链接是 **YuE2 作者的官方 demo**（https://yiakwy-xpu-ml-framework-team.github.io/AMD-sglang-yue2/）。它**不是**本次 RX 7900 XTX campaign 的音频测量，也不是 v1.5 跑出来的音频。[V15-DEMO-01] v1.5 没有做新的试听研究，也不作人耳偏好声明。

## 10. 我们不主张什么

不主张 INT8 无损或非劣；不主张数值门通过；不主张 native vLLM PER 已完成；不主张五指标 WildSongBench 完整；不给 Q3O 分数；不主张 BF16→INT8 加速；不把 W7900D 固定请求加速比说成整曲加速；不主张纯 24 GB 驻留；不把 WDDM shared 当 dedicated；不把 W7900D 测量当作本卡测量；不声称作者或 AMD 背书。完整禁写清单见 `BLOG_CLAIMS.md` §2。

## 11. 给 YuE2 作者与 AMD 审阅者的问题

希望审阅的有：(i) H128 量化规格与 BF16 例外（`*.v`、9/16/17 down、prefill）；(ii) 作者 fork 的激活复用与研究融合 `quantize_act_h128` 路径的贡献边界；(iii) B4-Safe rows=1 的更正；(iv) WDDM 共享显存回填是否可作为 24 GB 部署故事，是否有更优的分阶段卸载策略；(v) 许可与引用措辞（权重 CC BY-NC 4.0；见 `AUTHOR_REVIEW.md` §3）；(vi) 这份包含负结果、范围受限的送审稿是否适合作为联合文章的基础。[V15-CREDIT-01, V15-LIC-01]

## 12. 复现、证据、许可

环境、命令与本地大文件：`REPRODUCE.md`。claim 到文件的映射与锚点：`EVIDENCE_INDEX.md`。完整表：`WSB_FULL_RESULTS.md`。逐门判决：`FINAL_ACCEPTANCE.json`。审计链：`BLOG_CLAIMS.md`、`NUMERICAL_QUALIFICATION.md`、`ASR_DIFFERENCE_RCA.md`、`Q3O_CAPACITY_RCA.md`、`VLLM_ROCM_BUILD.md`。许可：YuE2-3B、YuE2-Vae-legacy 与 INT8 H128 delta 均为 CC BY-NC 4.0（非商用权重，须引用 YuE2 与 delta 仓库）；SGLang 为 Apache-2.0；本仓库为 MIT。[V15-LIC-01]

*本文是送审稿，不是 AMD 背书或作者批准的发布稿；未合并、未认证、未发布。*
