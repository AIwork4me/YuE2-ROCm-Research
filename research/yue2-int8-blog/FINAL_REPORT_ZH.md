# YuE2 INT8 H128 — AMD Radeon PRO W7900 (gfx1100) 研发与博客准备度最终报告

**证据数据提交（固定 SHA）：** `bda1543647f9e0aa5627c508afabadb2cbb0e663`
**预注册协议：** `protocol/PREREGISTRATION.json`（31 组配对规格 × 2 变体 = 62 个正式请求）
**状态：** 研发、真机实验、证据上传与引用固定提交已完成；**人工听评/MOS 待完成**。
本报告所有性能数字均对应 `blog/CLAIMS.csv` 中的 Claim ID，并通过
`blog/CITATIONS.md` 的固定提交永久链接追溯到原始数值、配置和验证脚本。

## 0. 核心结论（对应最终 12 问）

1. **W7900 是否真正支持 YuE2 INT8 H128？** 支持。`int8_load_verification.json`
   验证 165 个量化模块、165 个 `weight_int8` + 165 个 `weight_scale`（共 330
   个张量）通过真实运行时加载；`lm_head` 为 BF16；NAR 未量化；看板 62/62 正式
   请求全部 HTTP 200 并产出 48 kHz 立体声 WAV（C030–C037、C003）。
2. **INT8 Kernel 是否真实执行？** 是。`torch.profiler` 对 4 步真实 INT8 AR
   decode 记录到 **660** 次 `gemv_int8_block_kernel`（165×4，C052）与 **436**
   次 `quantize_act_h128_kernel`（109×4，C053）；BF16 对照 trace 中 INT8 kernel
   启动数为 **0**（C055、C056），BF16 GEMV 为 788 次（C054）。独立
   `rocprofv3 --kernel-trace` 记录到 10,286 个 kernel dispatch，其中 660 次
   INT8 GEMV、437 次 fused quant（含 1 次加载预热，C058–C060）。原始 trace
   归档于 NFS，仓库提交 summary、timeline 和 SHA-256。
3. **AR、NAR、VAE 和端到端分别加速多少？** 40.96 s 全预算配对子集（22 对，
   见 §4）中位数 BF16/INT8 比值：AR **1.128×**（C134）、NAR **1.004×**
   （C137）、VAE **1.014×**（C138）、端到端服务器 **1.104×**（C133）、客户端
   E2E **1.104×**（C140）、RTF **1.104×**（C139）。加速几乎全部来自 AR
   解码；NAR/VAE 未变。
4. **生成 40.96 秒音乐分别需要多少时间？** ODE2：BF16 服务器均值
   **22.075 s**（n=11，C100）vs INT8 **19.749 s**（n=12，C101），均值比
   **1.118×**（C104）；客户端墙钟 22.085 vs 19.758 s（C105/C106）。ODE32：
   BF16 **28.544 s** vs INT8 **26.075 s**，均值比 **1.095×**（C120–C122）。
5. **完整歌曲生成的实际 RTF 是多少？** 正式全长配置（4096 token 预算，ODE32）
   全部提前 EOS，实际音频长度不同：英文 BF16/INT8 平均 49.44/125.90 s，
   RTF 0.881/0.770（C156–C159）；中文 BF16/INT8 平均 53.84/144.34 s，RTF
   0.856/0.772（C160–C163）。正式范围外最长诊断样本：INT8 中文 159.60 s
   音频、RTF 0.789（C164/C165）；BF16 英文 144.36 s、RTF 0.834（C166/C167）。
6. **显存占用发生了什么变化？** INT8 **没有降低**常驻显存，反而增加：冷启动
   空闲板载显存 BF16 **8.278 GiB** → INT8 **9.494 GiB**，增量 **1.216 GiB
   (+14.7%)**（C180–C183），因为 BF16 基座权重仍需保留用于 prefill/keep-list，
   INT8 delta 是叠加的。正式 40.96 s 子集 PyTorch peak mean 22,574 MB vs
   23,080 MB（C141/C142）；全量正式 torch peak 中位数 22,736 vs 23,078 MB
   （C184/C185）。首次遇到新卷积长度时 MIOpen 工作区可能造成更高瞬时板载峰值。
7. **INT8 对音乐质量和歌词准确度有什么影响？** 客观无参考诊断未出现整体崩塌：
   RMS 均值 0.142→0.150（C220/C221），谱质心 3390→3340 Hz（C222/C223），
   谱平坦度 0.000702→0.000719（C224/C225），onset 密度 4.210→4.199/s
   （C226/C227）。Whisper-small 歌词诊断噪声较大：中位错误率 0.693→0.707
   （C228/C229），中位覆盖率 0.307→0.293（C230/C231），中位词元召回
   0.360→0.378（C232/C233）。这些不是 MOS，也不是质量等价证明；配对试听
   12 个 MP3 位于 `blog/listening/`，**人工听评仍待完成**。
8. **长歌曲提前 EOS 问题是否仍然存在？** 仍然存在。62 个正式请求中 9 个提前
   EOS（BF16 5，INT8 4；C008–C010），其中所有 4096-token 全长请求均提前 EOS
   （中英文、两变体各 2/2），2048-token 正式请求均完整到达 81.92 s。INT8 与
   BF16 的 EOS 位置还会不同，导致全长配对时长不一致。
9. **解决了哪些源码级技术问题？** 见 §8：AITER 可选导入守卫、Flash Float
   ROCm 路径/C++20 修复、YuE2 VAE 平台 hook、融合 H128 激活量化 kernel
   （含 `SGLANG_YUE2_INT8_FUSED_QUANT=0` 回退）、INT8 delta 注册名 symlink
   与 MIOpen `MIOPEN_FIND_MODE=FAST` 配置。
10. **哪些技术结论可直接写入 AMD Blog？** 见 §9：W7900 支持 INT8 端到端、
    165/330 加载校验、双 profiler kernel 执行证据、40.96 s 性能与阶段归因、
    RTF、显存增加 caveat、MIOpen FAST 收益、融合量化收益、EOS 局限与客观诊断。
11. **哪些结论仍缺乏充分证据？** 人工听评/MOS、官方 WildSongBench/MuQ/PER/
    Q3O INT8 打分、质量等价性统计结论、跨 GPU（gfx1151）确认、多 GPU/batch
    scaling、长歌曲 EOS 修复。不得宣称 INT8 提升音质、降低显存或跨平台通用。
12. **全部成果是否已上传并通过 GitHub 远端验证？** 证据与代码已按阶段推送至
    `validation/yue2-int8-blog-w7900` 分支和 Draft PR #55；最终验收对固定
    提交执行全新克隆、逐文件 SHA-256、公开数值重算、图表重生成、引用链接
    与 CI 状态核对（结果见最终汇报与 Draft PR 检查）。

## 1. 平台、软件与模型固定

| 项目 | 固定值 |
|---|---|
| GPU | AMD Radeon PRO W7900D，`gfx1100`，48 GB（C020） |
| 软件 | ROCm 10.1.0 / HIP 7.16.26385，PyTorch `2.14.0+rocm10.1.0`（C021） |
| SGLang | `yiakwy-xpu-ml-framework-team/AMD-sglang-benchmark-fork` @ `5a105f03787dd0e6cea184fcff3353afa9857534` |
| Flash Float | `yiakwy-xpu-ml-framework-team/flash-float-jit-kernels` @ `ce4bdb51fa4361591cbd7c6a3552cfe352c2d5e0` |
| 基座模型 | `m-a-p/YuE2-3B` @ `8f24312f187763b9854adeec87e437e2b03bbff1`，7,261,441,640 B（C022） |
| VAE | `m-a-p/YuE2-Vae` @ `9a63959a7e34304bd31ef7bf9940ba03ee978c51`，530,512,720 B（C023） |
| INT8 delta | `yiakwy-xpu-team/YuE2-3B-INT8-H128` @ `039ec60a5fafdef914b47962234648cc12e81611`，1,315,008,944 B（C024） |
| 持久化 | NFS `/workspace`，归档 ID `nfs-yue2-int8-blog-w7900-20261223`，往返 SHA-256 一致（C240） |

## 2. 预注册 62 请求实验与执行审计

- 31 组配对规格 × BF16/INT8 = **62** 个正式请求（C001/C002）；BF16 31 成功、
  INT8 31 成功（C004/C005），正式重试 0 次（C006），31 组配对全部齐全（C007）。
- 分组：短 ODE2 英/中各 6；短 ODE32 英 6、中 5；2048-token 长请求 ODE32 英/中
  各 2；4096-token 全长 ODE32 英/中 各 2；英/中各 2。
- 预热每变体 7 条（C012）、诊断/失败/重试均不计入正式 62 条。执行过程中发现并
  修复了 runner 变体过滤缺陷导致 4 条误发到 BF16 服务器的 INT8 规格请求
  （3 条完成并归档、1 条取消），全部记录在
  `evidence/phase0/formal_execution_audit.json`，并从正式统计剔除（C011）。
- 全部正式原始数值（无提示词正文/转写）：
  `evidence/formal/formal_requests_public.jsonl`、`formal_requests_public.csv`、
  `pairwise_comparison.csv`、`performance_summary.json`。

## 3. INT8 模型加载与 Kernel 正确性

- 加载校验 PASS（C030）：165 个 `Int8H128Linear`（C031），165 个 int8 权重
  （C032）+ 165 个 scale（C033）= 330 张量（C034）；`lm_head` 保持
  `torch.bfloat16`（C035）；9/16/17 层 `down_proj` 保持 BF16（C036）；NAR
  未量化（C037）。
- INT8 GEMV 与反量化 BF16 参考相对 L2 约 0.0031–0.0033（C044），`test_gemv.py`
  全部 PASS；融合 H128 旋转+量化 kernel 在 K=2048 与 Python 参考 int8 元素
  100% 一致（C047），K=6144 一致率 99.97%（最大差 1，C048）。
- 融合量化 kernel 平均设备时间 3.66 µs（C049），相对 Python 路径在 K=2048
  快 11.91×（C045/C046）。Flash Float sorted topk 在词表形状快 2.47×，索引
  完全一致（C050/C051）。

## 4. 40.96 秒配对性能（主比较口径）

仅统计 `semantic_output_tokens==1024` 且 WAV 时长 40.9587±0.05 s 的正式请求；
BF16 中文 ODE2 有一个种子提前 EOS（34.88 s），因此该组 BF16 n=11、INT8 n=12
（C102/C103），其余短组均为 5–6 对。所有时间单位为秒。

| 指标 | BF16 | INT8 | BF16/INT8 | Claim |
|---|---:|---:|---:|---|
| ODE2 服务器推理均值 | 22.075113 | 19.748936 | 1.117787× | C100–C104 |
| ODE2 客户端墙钟均值 | 22.085375 | 19.757901 | 1.118× | C105/C106 |
| ODE2 AR 总时间均值 | 21.020145 | 18.628363 | 1.128× | C107/C108 |
| ODE2 ABC / Semantic | 2.223406 / 18.758993 | 1.960699 / 16.634044 | 1.134× / 1.128× | C115–C118 |
| ODE2 NAR / VAE | 0.468413 / 0.552101 | 0.463946 / 0.559450 | 1.010× / 0.987× | C109–C112 |
| ODE2 服务器 RTF | 0.538961 | 0.482167 | 1.1178× | C113/C114 |
| ODE32 服务器推理均值 | 28.544197 | 26.074629 | 1.094712× | C120–C122 |
| ODE32 客户端墙钟均值 | 28.554615 | 26.083706 | 1.095× | C123/C124 |
| ODE32 AR / NAR / VAE | 21.015725 / 6.843862 / 0.579226 | 18.628510 / 6.831064 / 0.554115 | 1.128× / 1.002× / 1.045× | C125–C130 |
| ODE32 服务器 RTF | 0.696903 | 0.636608 | 1.0947× | C131/C132 |

22 对全预算配对中位数比值：服务器 1.103725×（C133）、AR 1.128256×（C134）、
Semantic 1.127594×（C135）、ABC 1.134211×（C136）、NAR 1.004145×（C137）、
VAE 1.014259×（C138）、RTF 1.103725×（C139）、客户端 1.103746×（C140）。
全 31 对每 token AR 中位比值 1.128262×（C170）。运行波动：短 ODE2 BF16 标准差
约 0.007–0.03 s，INT8 短 ODE2 因个别种子/量化路径方差略大（详见
`formal_requests_public.csv` 与 `performance_summary.json`）。

## 5. 长请求、完整歌曲与提前 EOS

- 2048-token ODE32：英/中均到达 81.92 s（C154/C155 等）；服务器均值 EN
  BF16/INT8 **59.430/55.103 s**（C150/C151），ZH **59.656/55.037 s**
  （C152/C153），RTF 约 0.67–0.73。
- 4096-token 全长正式请求全部提前 EOS（C008–C010、C235）：EN BF16/INT8 音频
  均值 49.44/125.90 s，RTF 0.881/0.770（C156–C159）；ZH 53.84/144.34 s，
  RTF 0.856/0.772（C160–C163）。提前 EOS 导致跨变体实际时长不同，因此全长
  行不能直接当作等工作量加速比，必须用 RTF 或 40.96 s 配对子集。
- 正式计数之外的诊断完整歌曲：INT8 中文 159.60 s、RTF 0.789
  （C164/C165）；BF16 英文 144.36 s、RTF 0.834（C166/C167）。
- 结论：**长歌曲提前 EOS 问题未解决**，且 BF16/INT8 的 EOS 行为存在差异。

## 6. 显存占用

- 冷启动加载后、任何请求前板载 VRAM：BF16 **8.2783 GiB**（C180），INT8
  **9.4942 GiB**（C181），INT8 比 BF16 **多 1.2159 GiB（+14.688%）**
  （C182/C183）。原因：delta 加载是叠加在仍驻留的 BF16 基座权重之上
  （prefill/keep-list 仍用 BF16）。
- 正式全量 torch peak 中位数 22,736 MB（BF16，C184）vs 23,078 MB（INT8，
  C185）；均值 22,729 vs 23,829 MB（C188/C189）。40.96 s 子集 torch peak
  均值 22,574 vs 23,080 MB（C141/C142），板载峰值均值 23.547 vs 24.043 GiB
  （C143/C144）。板载峰值中位数 23.822 vs 24.040 GiB（C186/C187）。
- 变长首次卷积形状会触发 MIOpen 临时工作区，使个别请求板载峰值升到约
  36–38 GiB；不等同于模型常驻权重。

## 7. 质量检查、歌词覆盖与试听

- 客观诊断（无参考、非 MOS）：RMS 0.142→0.150（C220/C221）、谱质心
  3390→3340 Hz（C222/C223）、谱平坦度 0.000702→0.000719（C224/C225）、
  onset 密度 4.210→4.199/s（C226/C227）；配对 RMS 中位比 1.055（C234）。
- Whisper-small 歌词覆盖（中文按字、英文按词）：中位错误率 0.693→0.707
  （C228/C229），中位覆盖率 0.307→0.293（C230/C231），中位词元召回
  0.360→0.378（C232/C233）。原始转写仅保存在 NFS 受限目录，GitHub 只保留
  数值、长度、SHA-256 和归档 ID；ASR 对歌声噪声大，不能替代人工评测。
- 配对试听材料：`blog/listening/` 共 12 个 128 kbps MP3（短请求完整
  40.96 s；全长请求统一取前 30 s 窗口），清单见
  `evidence/quality/listening_manifest.json`。**人工听评/MOS 待完成**。

## 8. 源码级修复与性能归因

| 修复/配置 | 作用与证据 |
|---|---|
| AITER 可选导入守卫（3 个量化文件） | 无 AITER 的 W7900 环境可正常导入 SGLang |
| Flash Float ROCm 工具发现 + C++20 | `ROCM_HOME`/`rocminfo`/`hipcc` 可用；torch 2.14 头文件编译通过；topk 2.47× 且精确（C050/C051） |
| YuE2 VAE 平台 hook + `MIOPEN_FIND_MODE=FAST` | 1024 帧首次解码 106.433→2.288 s（C210/C212），稳态 8.129→0.469 s（C211/C213）；`cudnn.benchmark` 反而慢（C216/C217） |
| 融合 H128 旋转+量化 kernel | 相对作者 Python 路径量化快 11.91×（C045）；作者原始 INT8 路径 25.232 s 比 BF16 22.075 s 更慢，融合后 19.762 s，提升 1.277×（C200–C202）；AR 24.161→18.619 s（C203/C204） |
| `yue2-3b` 注册名 symlink | 让 INT8 delta 被 YuE2 pipeline 正确识别；否则回落到 diffusers backend 失败 |
| BF16 JIT GEMV 消融 | 无 JIT vs JIT 21.998 vs 22.085 s（0.996×，C207–C209）：在 W7900 上端到端中性略负，尽管单算子 microbench 有赢面；这是保留的负结果 |
| INT8 GEMV 微基准 | q/o 2.314× vs JIT（C040），lm_head 1.517×（C042），反量化相对 L2 0.00325（C044） |

性能归因：INT8 只在 AR decode 的 165 个线性层上用 int8 dp4a GEMV 并融合激活
量化；keep-BF16 线性层与 `lm_head` 仍走 BF16 JIT GEMV；NAR/VAE 完全不变。
AR 总时间下降约 12.8%，端到端下降约 10–12%；NAR 在 ODE32 中占 ~6.8 s、在
2048/全长中占更大比例，VAE 经 MIOpen FAST 后已降到 <1 s（短请求），因此
端到端增益被非 AR 阶段稀释。

## 9. 博客可写结论 vs 证据不足结论

**可直接写入（均有 Claim 固定提交引用）：**
- W7900D/gfx1100 可运行 YuE2 BF16 与发布的 INT8 H128 增量模型，62/62 正式请求
  成功（C001–C007）。
- 165 模块/330 张量加载校验与 `lm_head`/NAR/keep-list 边界（C030–C037）。
- INT8 kernel 真实执行的双 profiler 证据（C052–C060）。
- 40.96 s ODE2/ODE32 时间、阶段分解、RTF 与约 1.10–1.13× 加速（C100–C144）。
- 显存增加而非降低的 caveat（C180–C189）。
- MIOpen FAST 配置与融合激活量化收益（C045–C049、C200–C217）。
- 长歌曲提前 EOS 仍存在（C008–C010、C156–C167）与客观诊断/ASR 局限（C220–C235）。

**证据不足/待补：**
- 人工听评/MOS（当前 pending）；官方 WildSongBench/MuQ/PER/Q3O 对 INT8 的完整
  打分；质量等价性的统计结论；跨 GPU（8060S/gfx1151）复测；多 GPU/batch
  扩展；长歌曲 EOS 修复。禁止宣称 2× 端到端加速、显存降低或音质提升。

## 10. 局限与未完成事项

1. 单卡 W7900D、batch=1、顺序请求；未做并发/多卡 scaling。
2. 正式全长请求全部提前 EOS；未改种子/预算/模型去“美化”结果，如实记录。
3. 质量评测为无参考客观指标 + Whisper-small ASR 诊断，噪声大；未完成人工听评
   与 MOS，不能给出最终质量结论。
4. 未对 INT8 版本重跑官方 WildSongBench 全量 384 候选与官方评分。
5. MIOpen 首次新形状的临时显存峰值和 JIT GEMV 在 W7900 上未带来端到端增益已
   如实披露；没有为了好看数字删改结果。
6. 交付包内不包含受限歌词、原始转写、模型权重或凭据；原始 WAV/日志/artifacts/
   trace/ASR 原文都在 NFS 持久化归档中并以 SHA-256 索引。

## 11. 证据索引与复现

- 预注册与协议：`protocol/PREREGISTRATION.json`、`protocol/model_manifest.json`
- 环境与执行审计：`evidence/phase0/environment.json`、
  `evidence/phase0/serve_config_*.json`、`formal_execution_audit.json`、
  `memory_baseline.json`、`nfs_validation.json`
- 正式数值：`evidence/formal/formal_requests_public.jsonl` /
  `.csv`、`performance_summary.json`、`pairwise_comparison.csv`
- Kernel：`evidence/kernel/int8_load_verification.json`、
  `kernel_microbench.json/.csv`、`trace_summary_int8.json` /
  `trace_summary_bf16.json`、`timeline_*.csv`、`rocprof_summary_int8.json`、
  `test_gemv_stdout.txt`
- 质量：`evidence/quality/quality_summary.json`、
  `audio_diagnostics.jsonl`、`asr_lyrics_coverage.jsonl`、
  `full_song_diagnostics.json`、`listening_manifest.json`
- 消融：`evidence/ablations/ablation_summary.json`、
  `int8_quant_ablation.json`、`bf16_jit_gemv_ablation.json`、
  `vae_miopen_summary.json`
- 图表：`blog/FIGURES/*.png|svg` 与 `blog/FIGURES/data/*.csv`
- 固定提交引用索引：`blog/CITATIONS.md`、`blog/CLAIMS.csv`
- 机器可读结论：`FINAL_VERDICT.json`
- CPU 验证与复现：`scripts/verify_public_package.py`、`scripts/make_figures.py`、
  `QUICKSTART.md`

## 12. 最终验收清单

- [x] 预注册 62 正式请求全部成功（31×2），失败/重试/预热不计入
- [x] 固定数据提交 SHA 与永久链接（`bda1543...`）写入 CITATIONS
- [x] 全部强制交付文件、源码补丁、数值证据、图表、试听材料提交
- [x] NFS 原始数据归档索引与受限对象 SHA-256/大小/原因
- [x] CPU 公开包验证 `verify_public_package.py` PASS
- [x] 公共证据守护 `public_evidence_guard.py` PASS
- [ ] 人工听评/MOS（明确标记待人工验收，不阻塞其他研发）
- [x] 最终提交远端回读、SHA-256 逐文件校验、公开数据重算、图表再生、
      引用链接校验、CI 状态与干净环境 BF16/INT8 短生成验证（见 Draft PR
      #55 与最终交付说明）
