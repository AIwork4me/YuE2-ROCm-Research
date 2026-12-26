# FINAL REPORT（送审中间稿）— YuE2 INT8 H128 · RX 7900 XTX 24 GB · Windows 11 + WSL2

> **最新计分快照（2026-12-26T20:55Z，384/384）：** 已对 384 条正式候选完成 4/5 指标并独立复算（1536 ASR repeats、1536 个候选指标值、192 个选优 prompt；Q3O 仍缺）。选优 192 条可描述性汇总：micro PER **17.4069%**、mean SongBench **6.716364**、MuQ-MuLan **0.504464**、AllMusicCaps **0.410076**（n=192，不外推）。全部表见 SCORING_RESULTS_LATEST.md。ASR 截断：B_p012_c0、B_p012_c1、B_p021_c1、B_p042_c0、B_p045_c0、B_p053_c0、B_p056_c1、B_p066_c0、B_p088_c1、B_p090_c0、B_p090_c1、B_p101_c1、B_p103_c1、B_p105_c0、B_p105_c1、B_p124_c0、B_p151_c1、B_p164_c0、B_p173_c0、B_p187_c1（各 4/4, 4096 token 上限，保留未删）——须披露的弱项/异常，不是技术坏行。其余 0 条候选和 Q3O 仍待完成。


> **更新（2026-12-25T01:45Z）：** 本文件正文是 01:13Z 的快照（4/384）。其后 supervisor 完成 B_p175_c0/c1，正式 B 记录增至 **6/384**（均 EOS/EOS；墙钟 304.69 / 232.85 s，音频 302.36 / 249.88 s；累计墙钟 1560.80 s / 音频 1618.11 s，合计离线 RTF **0.9646**；torch peak 23,334 / 25,196 MiB；Windows shared 3.14 / 5.87 GiB）。与此同时，一个**非 WSB 的原创试听探针**（listening1）在 NAR 处 >9 min 无进展后中止（INCIDENTS.md / INC-001，不计入任何分布或分母）。supervisor 已暂停，当前 PENDING 项目未变；请以 `STATUS.json`、`generation_runs_B.jsonl` 为准。

**Campaign ID:** `YUE2-INT8-1.4-RX7900XTX-WSL2-B`  
**快照时间:** 正文为 2026-12-25T01:13Z 的初始快照；顶部 addenda 更新到 **02:29Z**，权威实时状态见 `STATUS.json` / `SCORING_STATUS.json` / `SCORING_RESULTS_LATEST.md`。  
**当前判定（02:29Z）：** **未完成全量验收。** 环境/源/容量/数值/前 8 条正式 B 生成、32 个 ASR repeats、32 个四指标值、4 条选优已完成并独立复算；全量 384、1536 ASR、1920 指标值、192 选优、Q3O 24GB 全长评分尚未完成。选优 4 条的 micro PER=15.2304%、SongBench=6.725176、MuQ-MuLan=0.554098、AllMusicCaps=0.343939（n=4，描述性，不外推）。**全量质量/加速结论仍为 PENDING**。

## 0. 一页总表

| 验收块 | 状态 | 当前实测 | 证据 |
|---|---|---|---|
| REF 锁定 + 独立分支 | PASS | 以 `c6a5d2a6` 为 REF；本地分支 `validation/yue2-int8-blog-rx7900xtx-wsl2`；PR #55 后 REF 差异全为 H 数据，无可采纳代码修复 | `PR55_DIFF_AUDIT.md`、`design/PROTOCOL_FREEZE.json` |
| 隔离 ROCm 10.1.0 / WSL2 | PASS | torch 2.14.0+rocm10.1.0，HIP 7.16.26385；8/8 runtime checks；0 旧库；GPU RX 7900 XTX 24GB | `evidence/ENVIRONMENT_VERIFICATION.json` |
| 源补丁与指纹 | PASS | 0001 `7c7de790…` / 0002 `c22aa711…` / 0003 `479a184f…`；runtime fp `308577162…` | `evidence/source_verification.json`、`RUNTIME_FINGERPRINT.json` |
| B-only 预注册 | PASS | 384 B 槽；A/R/mechanism 新作业=0；`campaign_mode.json` 冻结；P2 正式槽 B_p187_c0/c1 | `PREREGISTRATION_WSL2.json`、`SCOPE.md`、`design/PROTOCOL_FREEZE.json` |
| 24GB 容量修复 | PARTIAL | P0 shape-switch 4/4 success、shape_count=1、0 fallback；前 8 条正式长曲（4 pair）EOS/EOS，其中多 pair 的第 2 条依赖 WDDM shared spill | `VRAM_24GB.md`、`evidence/probes/*` |
| 正式生成 | **8/384** | p187 / p059 / p175 / p004 四对 8 条全 EOS/EOS；见 §3 及顶部更新 | `generation_runs_B.jsonl` |
| ASR/五指标/选优 | **PARTIAL** | 32 ASR repeats、32 个四指标值、4 条选优完成并复算；Q3O=0，Q3O 24GB placement 未做；376 条未生成 | `SCORING_RESULTS_LATEST.md`、`SCORING_STATUS.json` |
| 数值验证 | **FAIL（按阈值）** | dequant rel L2 0.00151846 > 1e-4；同输入 GEMV 165/165 exact | `NUMERICS.md` |
| 加速技术逐项复核 | PARTIAL | 165 modules/fused dispatch/DOT4/flash/NAR fast/VAE identity 已证；AR replay hook、fresh VAE tolerance、native vLLM 尚未复验 | `ACCELERATION_AUDIT.md` |
| 审计/重算/发布 | PARTIAL | CPU 复算 PASS_PARTIAL、manifest 202 files、7 protocol tests OK；无远程回执/无上传/无 PR 更新/无合并 | `analysis/recomputed_scores_summary_v14.json`、`EVIDENCE_INDEX.md` |

## 1. 四问的回答（快照）

**Q1 — Windows 主机能否经 WSL2 + ROCm + 一张 RX 7900 XTX 24GB 生成完整 48 kHz 双声道歌曲？**  
能完成已测的 4 条：两条 prompt 对，EOS/EOS，音频 236.9–309.6 s，客户端墙钟 199.0–339.3 s。首条正式 `B_p187_c0` 输出 279.92 s，墙钟 275.40 s；它的同对第二条 `B_p187_c1` 输出 309.56 s，墙钟 339.25 s。**但 24 GB 约束很硬**：c1 的 torch max reserved 25,790 MiB，Windows shared 峰值 5.885 GiB、committed 28.66 GiB，Windows 可用物理内存最低约 8.5 MB。它通过 WDDM 共享回填成功，**不是**纯 24 GB 驻留；不能推论 384 条全部可行。复现最短路径见 `QUICKSTART_WSL2.md`，样例见 `listening/`（待补）。

**Q2 — 发布 H128 权重、作者 AMD 实现、研究补丁融合量化、本次 24GB 适配各自做了什么？**  
- 发布 H128 delta：只对 AR decode 的 165 个 linear 提供 165 weight_int8 + 165 weight_scale（本机实数 330 tensors）；保留 BF16 prefill/lm_head/V/9,16,17 down/NAR/VAE。  
- 作者 AMD 实现（SGLang fork 5a105f03 + 0001 的 ROCm 基础设施）：INT8 H128 线性层、activation reuse、GraphAR/CUDAGraph、fast NAR、legacy VAE 接入；该 0001 同时含研究补丁。  
- 研究补丁融合量化：`quantize_act_h128` + `gemv_int8_block_kernel`；真实运行 dispatch fused，编译机器码 16× `v_dot4_i32_i8`。  
- 本次 24GB 适配：0003 pool controls（NAR active shape=1，AR idle session 全池 1，fallback query tile 修复，逐阶段遥测）；WSL2 SONAME-link 修复；不改变模型数学。  
- **B4-Safe 更正**：H 把 rows=1 说成“已激活的 INT8 GEMV”；locked 源码两个 kernel 都是 rows-per-warp=4，v1.4 未设 rows1/fused env。旧 B4-Safe 是 BF16-only 且只作历史，不继承。见 `B4_SAFE_REVIEW.md`。

**Q3 — 全量 WildSongBench 效率、可懂度、质量、文本匹配、长曲可靠性与用户等待？**  
**尚未可答。** 当前只有 4 条正式生成（非 384）、0 条完整五指标。已测 4 条：总墙钟 1023.26 s / 音频 1065.87 s = **RTF 0.9600**（离线、n=4）；逐条 0.9839/1.0959/0.8400/0.8752。p187 c0 分段：ABC 36.2 s、semantic 145.8 s、NAR 82.9 s、VAE 9.9 s。服务 load（已编译缓存后约 30–77 s）和 wet 26 s warmup 另计；热服务 2 条/batch 粗估 ~14 首/小时（仅参考）。**不能回答**最终 PER/SongBench/MuQ-MuLan/AllMusicCaps/Q3O、长曲失败率、普通用户 SLA。Q3O 24GB placement 与全量评分为 PENDING。

**Q4 — 哪些结论可供作者与 AMD 审阅，哪些应撤回/限缩/补证？**  
可审：WSL2 ROCm 10.1 环境与 SONAME 修复；165 模块/330 tensors 事实；16 DOT4 ISA；native flash seqused_k；24GB pool 补丁及 P0 shape-switch 计数；4 条正式 EOS/EOS；WDDM shared spill 负结果；fresh numerics FAIL；B4-Safe 更正；H 的 p059 哈希逐位可复现（仅校准）。  
应撤回/限缩：H “rows=1 已激活”；任何“无损/非劣/同机加速比”；“纯 24GB 驻留”；“全量完成/最终分数/所有加速验证生效”。待补证：384/1536/1920/192/960；Q3O；fresh VAE tolerance；AR replay hooks；全量稳定性和远端 readback。

## 2. 环境与源代码验收

- Windows 11 Pro 26300；WSL2 Ubuntu 24.04，WSL 3.0.5.0，内核 6.18.58.1-microsoft-standard-WSL2；24 逻辑 CPU，32 GiB host RAM，23.47 GiB WSL RAM，16 GiB swap；memlock hard 64 MiB。
- GPU：AMD Radeon RX 7900 XTX，gfx1100，25,728,102,400 B，48 CU，驱动 32.0.32029.2010；WSL 仅 /dev/dxg，无 /dev/kfd；WDDM shared 需独立报告。
- 隔离 runtime：`runtime-rocm101`；ROCm 10.1.0 / HIP 7.16.26385 / torch 2.14.0+rocm10.1.0 / torchvision 0.29.0a0+rocm10.1.0 / torchaudio 2.11.0.3+rocm10.1.0 / Triton 3.8.0+git669b31ac.rocm10.1.0 / Transformers 5.17.0 / NumPy 2.5.3。
- 8/8 runtime PASS：identity；135 个已载 .so 中 0 个 /opt/rocm 或 /opt/venv；fp32/bf16/fp16 matmul；fresh hipcc 编译；HIP graph+3 replay；Triton；MIOpen；native flash seqused_k（max diff 0.004307，tail leak 0.0）。
- **WSL 修复：** unversioned librocdxg.so 缺失导致加载 /opt/rocm 7.2.4 → 缺失 hsaKmtSetPersistingCacheSize 崩溃；在 `runtime-rocm101/sdk_links` 做 SONAME 链接并优先 LD_LIBRARY_PATH。预检禁止旧库、W7900 与 gfx1100-only。
- 源：SGLang 5a105f03 + 0001 + 0003（commit 169e03cc）；Flash Float ce4bdb51 + 0002（commit 70a28e24）；0001/0002 reverse-check PASS；0003 9 files +1016/−8（含 test）。runtime source digest 55f85be4…。
- 预注册：`PREREGISTRATION_WSL2.json` sha 7abb097d…；`PROTOCOL_FREEZE.json` sha 158063ec…；`CAPACITY_POLICY_24GB.json` sha 5f493778…；正式 pair B_p187_c0/c1 是预注册 P2 正式槽。
- 模型：base 1d55c42c…；delta 20a95c25…；legacy VAE b6d28362…；WSB prompts 1b554a82…、manifest 859e5225…、evaluator bundle bd550b36…；upstream song 6b590fc4…；全部本机 SHA 复核。

## 3. 正式生成（B-only；当前 4/384）

| slot | seed | audio s | wall s | RTF | ABC / sem tokens | stop | torch peak_mb | Windows ded / shared / committed GiB |
|---|---:|---:|---:|---:|---|---|---:|---|
| B_p187_c0 | 831188 | 279.9187 | 275.402 | 0.9839 | 2435 / 6998 | eos/eos | 23,170 | 23.419 / 2.543 / 26.077 |
| B_p187_c1 | 831206 | 309.5587 | 339.253 | 1.0959 | 3162 / 7739 | eos/eos | 25,790 | 22.665 / 5.885 / 28.659 |
| B_p059_c0 | 831060 | 236.8787 | 198.988 | 0.8400 | 1355 / 5922 | eos/eos | 22,716 | 22.918 / 2.543 / 25.571 |
| B_p059_c1 | 831078 | 239.5187 | 209.618 | 0.8752 | 1421 / 5988 | eos/eos | 25,020 | 21.860 / 5.885 / 27.857 |

合计：墙钟 1023.2609 s、音频 1065.8747 s、RTF 0.96002、速度 1.04165×（仅 4 条，不含 load/warmup；描述性）。p059 c0/c1 的 FLAC/PCM24/帧/token 与 H 旧记录逐位相同（校准，不计 v1.4）。完整 4 条均通过 finalize + official artifact_storage verify、HTTP 200、48 kHz stereo FLOAT WAV→PCM24 FLAC；FLAC sha 见 `generation_runs_B.jsonl`。  
**待完成：** 380 条缺槽、接下来 supervisor/pause/resume；8 条跨形状/周期稳定性；每批 restart/残留清理。

## 4. 24GB 容量结论

详见 `VRAM_24GB.md`。摘要：
- 0003 gate 的 P0 steady：reserved 18,164/18,140/18,112 MiB；velocity pool shape_count=1；hits 0→3；不增长。P0 shape-switch：captures 4/evictions 3；shape_count=1；fallbacks=0。
- 正式 pair 发生显著 WDDM shared spill；**B_p187_c1** 25,790 MiB max reserved（超过 24,536 MiB 的 torch total）；Windows committed 28.66 GiB、shared 5.88 GiB、host free 8.5 MB。**结论是“可完成但依赖共享回填”，不是纯 24GB 驻留。**
- handoff：server 退出后 Windows dedicated 回到 ~1.33 GiB（与起始相同）。所有峰值区分 torch allocated/reserved 与 Windows 计数器，不能相加。

## 5. 数值、加速与审计

- **NUMERICS（FAIL）**：新采 B_p187_c0 激活，2310 calls/165 modules/K=2048,6144；scale rel max 1.0587e-7；code agreement 0.99989164；dequant rel L2 max **0.00151846** > 1e-4；同输入 GEMV exact 1.0（165/165）、rel L2 0。详见 `NUMERICS.md`。
- **ISA**：gfx1100 device code 16× v_dot4_i32_i8；gemv_int8_block_kernel/quantize_act_h128_kernel present；object/device/so hashes 已记。
- **Flash**：native ATen flash seqused_k 通过；响应字段 flash。
- **Graph/Sampler**：P0/formal 响应 cuda_graph + deepselect_step_graph；组件图捕获 PASS；**AR 独立 replay 钩子计数尚未有**（不把 H 1154 当本机）。
- **NAR**：session-fast；长曲 query_chunk=1024；triton_fallback（无 gfx1100 AOT）；P0 64 replays/req；formal captures/evicts 按容量策略。
- **VAE**：legacy 身份/hash、FP32、core=1024 halo=16、FAST；fresh 固定 latent 容差复验 PENDING（不继承 H PASS）。
- **B4-Safe**：H 文字需更正；v1.4 未将其 BF16 结果代入。证据 `B4_SAFE_REVIEW.md`。
- **PR55**：无 post-REF 代码修复可采纳；PR #55 移动过（4a2d90df→4dd93498），两侧均只改 H 数据；我们仍锚定 REF，未 push/未更新 PR。

## 6. 评分、Q3O 与发布（PENDING）

- 评测器：官方 bundle SHA `bd550b36…` 解包/重建 7 gates PASS；独立 CPython 3.12.11/3.10.18 已获取；eval/metrics venv 安装仍在进行（UV 下载 nvidia/cuda 锁包超时重试中）；key venv/madmom 待建；assets: PER/SongBench/MuQ-MuLan/AllMusicCaps 资产已按 `assets.lock.json` verify PASS；Q3O 70.53GB 下载中（约完成一部分）。
- 评分方法预注册：五指标；ASR 4 真 repeats/candidate；唯一后端冻结为 `transformers-rocm-fallback`（native vLLM 未验证，不混用）；选择 tuple `(PER, edits, |hyp-ref|, candidate_index)`；micro PER；五指标 384 候选=1920，选优 192=960。
- 当前：`asr_repeats_B.jsonl` / `metric_results_B.jsonl` / `candidate_scores_B.csv` / `selected_192_B.csv` 尚未生成（相关文件若有占位为 PENDING；不要填充 0）。Q3O 24GB plan 为 PENDING_CAPACITY_PROBE；H 34/14+44.21GiB 不可用；如不能解决，Q3O 保持 PENDING，不能用截短/替代模型/补零。
- 未做远端上传/读取验证；未建 PR；必须保留“not uploaded / NOT_EXECUTED”状态。

## 7. 失败、撤回与限缩（必须保留在对外稿中）

1. **撤回** H 的 “rows=1 INT8 已激活” 说法（源码反证）。
2. **限缩** “24 GB 能跑完整长曲”为“本机前 4 条可完成，其中第 2 条有显著 WDDM shared spill；未证明全量稳定”；不写“纯 24GB 驻留”。
3. **撤回/禁止** “无损 H128”或“质量非劣”；fresh NUMERICS 的 dequant 门槛 FAIL。
4. **暂缓** 任何最终评分/质量/全量结论；当前 4/384 不是完整 WSB。
5. **不主张** 同机 BF16→INT8 加速比（无 A 臂）、原生 vLLM、上游合并、AMD 认证、作者认可。
6. **待补证**：fresh VAE tolerance；AR graph replay hooks；8+ 连续混合形状稳定性；Q3O 24GB placement；evaluator env lock；全量选优/复算/远端 readback。
7. p059 哈希与 H 一致只作 CALIBRATION 不计分母；不要把历史 76 条、旧 RTF/峰值当 v1.4 数据。

## 8. 下一步到最终验收（按顺序）

1. 完成 metrics/eval/key venv 构建；记录 `EVALUATOR_ENV_LOCK.json`；对 4 条已完成候选跑四指标 + 4 ASR repeats；独立复算/写 receipt。
2. Q3O 24GB capacity probe；若不能通过，明确 PENDING，不用替代。
3. Resume supervisor → 至 384（每批 2，pause/resume/心跳、故障重试 3 次后隔离）；观察 WDDM shared/内存；每批同步 `generation_runs_B.jsonl`、24GB receipt。
4. 全量评分：PER（4 repeats）、SongBench、MuQ-MuLan、AllMusicCaps、Q3O（若通过）；选优 192；bootstrap/聚合；独立重算；coverage。
5. 最终报告/博客/claims 将 PENDING 行改为实测；加图/试听/复算命令；冻结 digest 与最终证据校验。
6. 不要执行：新 A/R、mechanism、质量阈值修改、数据混合、远程写 PR#55。

## 9. 文件与哈希

主要交付入口：`README.md`、`QUICKSTART_WSL2.md`、`EVIDENCE_INDEX.md`、`VRAM_24GB.md`、`ACCELERATION_AUDIT.md`、`NUMERICS.md`、`BLOG_ZH.md`、`BLOG_EN.md`、`BLOG_CLAIMS.md`、`AUTHOR_REVIEW.md`、`TECHNICAL_BRIEF_EN.md`、`design/PROTOCOL_FREEZE.json`。  
完整逐文件 SHA-256 与绝对路径见 `EVIDENCE_INDEX.md`（最终冻结时生成/更新）。


## Q3O 24 GB capacity probe (2026-12-27)

Measured free VRAM 23.26 / 23.96 GiB (torch.cuda.mem_get_info). The frozen planner chooses 13 resident / 35 streamed layers in both layered and hybrid modes; streamed expert weights are 39.38 GiB, above host MemTotal 23.47 GiB, MemAvailable 22.4 GiB and 64 MiB memlock. **Q3O 24GB placement is NOT FEASIBLE with the frozen engine**; Q3O stays 0/PENDING (not zero-filled). 1536/1920 candidate metric values (4 of 5); 192 selected prompts use four metrics only. Details: analysis/Q3O_24GB_CAPACITY_PROBE.md and analysis/q3o_capacity_probe_24gb.json.
