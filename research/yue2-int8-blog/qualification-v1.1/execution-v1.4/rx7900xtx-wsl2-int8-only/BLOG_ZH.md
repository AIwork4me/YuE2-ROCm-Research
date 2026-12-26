# 在一张 24 GB Radeon 显卡上生成完整歌曲｜YuE2 的 ROCm 适配与 INT8 优化实践

> **最新计分快照（2026-12-26T20:55Z，384/384）：** 已对 384 条正式候选完成 4/5 指标并独立复算（1536 ASR repeats、1536 个候选指标值、192 个选优 prompt；Q3O 仍缺）。选优 192 条可描述性汇总：micro PER **17.4069%**、mean SongBench **6.716364**、MuQ-MuLan **0.504464**、AllMusicCaps **0.410076**（n=192，不外推）。全部表见 SCORING_RESULTS_LATEST.md。ASR 截断：B_p012_c0、B_p012_c1、B_p021_c1、B_p042_c0、B_p045_c0、B_p053_c0、B_p056_c1、B_p066_c0、B_p088_c1、B_p090_c0、B_p090_c1、B_p101_c1、B_p103_c1、B_p105_c0、B_p105_c1、B_p124_c0、B_p151_c1、B_p164_c0、B_p173_c0、B_p187_c1（各 4/4, 4096 token 上限，保留未删）——须披露的弱项/异常，不是技术坏行。其余 0 条候选和 Q3O 仍待完成。


> **更新（2026-12-25T01:45Z）：** 本文件正文是 01:13Z 的快照（4/384）。其后 supervisor 完成 B_p175_c0/c1，正式 B 记录增至 **6/384**（均 EOS/EOS；墙钟 304.69 / 232.85 s，音频 302.36 / 249.88 s；累计墙钟 1560.80 s / 音频 1618.11 s，合计离线 RTF **0.9646**；torch peak 23,334 / 25,196 MiB；Windows shared 3.14 / 5.87 GiB）。与此同时，一个**非 WSB 的原创试听探针**（listening1）在 NAR 处 >9 min 无进展后中止（INCIDENTS.md / INC-001，不计入任何分布或分母）。supervisor 已暂停，当前 PENDING 项目未变；请以 `STATUS.json`、`generation_runs_B.jsonl` 为准。

**状态：送审稿（2026-12-25 快照）— 不是发布稿，不是 AMD 或 YuE2 作者背书。**  
截至本稿快照：本机完成 4/384 条正式 B 候选生成（全部 EOS/EOS）；1536 次 ASR、1920 个指标值与 192 选优尚未完成；Q3O 24 GB 容量方案为 PENDING。因此下文不发表全量质量结论、不同机加速比或“实时流式”结论。所有数字都随 `STATUS.json` 更新，并可在 `EVIDENCE_INDEX.md` 追到原始 JSON 与 SHA-256。

## 从一段歌词到一整首歌

在 Windows 11 + WSL2 的 RX 7900 XTX 24 GB 上，YuE2 走完了这条链：歌词与风格 → ABC 结构/旋律 token → semantic codec token（25 Hz）→ NAR 的 32 步 midpoint flow matching → legacy VAE（FP32，core 1024 / halo 16）→ 48 kHz 双声道 FLOAT WAV → 按官方 clamp 顺序转成 PCM24 FLAC。

我们在此机器上测到的第一条正式候选 `B_p187_c0`（seed 831188）：**音频 279.92 s，客户端墙钟 275.40 s**；ABC 2435 tokens、semantic 6998 tokens，两者都是自然 EOS；NAR 82.85 s，VAE decode 9.86 s。第二条 `B_p187_c1`：音频 309.56 s、墙钟 339.25 s、EOS/EOS。它们是真输入、真模型、真 GPU 请求，不是把示例音频剪开或调低 ODE 的“演示”。

## 这台机器与它的陷阱

| 项目 | 实测 |
|---|---|
| 宿主 | Windows 11 Pro 26300，i7-13700K，32 GiB RAM |
| WSL2 | Ubuntu 24.04，WSL 3.0.5.0，内核 6.18.58.1-microsoft-standard-WSL2，23.47 GiB RAM + 16 GiB swap |
| GPU | **AMD Radeon RX 7900 XTX，gfx1100，25,728,102,400 B（23.96 GiB），48 CU**；Windows 驱动 32.0.32029.2010 |
| GPU 接口 | 只有 `/dev/dxg` + DXCore；没有 `/dev/kfd`、sysfs amdgpu、rocm-smi；WDDM 可能把显存回填到共享内存 |
| 用户态 | 隔离的 ROCm 10.1.0 / HIP 7.16.26385 / torch 2.14.0+rocm10.1.0 / Triton 3.8.0+git669b31ac / Transformers 5.17.0 |

最关键的一次环境修复是 libros 的 WSL 陷阱：SDK 只装了 `librocdxg.so.1`，动态加载器找 unversioned `librocdxg.so` 时回退到 `/opt/rocm/lib` 的 ROCm 7.2.4 库，随即因缺少 `hsaKmtSetPersistingCacheSize` 等符号而崩溃。本机在隔离 runtime 的 `sdk_links` 里建立指向新 SDK 的 SONAME 链接并把它放在 `LD_LIBRARY_PATH` 最前，之后 8/8 运行时探针通过，`/proc/self/maps` 中 0 个旧 ROCm 库。

## 哪一部分是 INT8，哪一部分不是

发布版 `YuE2-3B-INT8-H128` 是一个 **delta**：对 AR 阶段 decode 的 **165 个线性层**保存 `weight_int8` 与 `weight_scale`（本机直接数到 330 个 tensor）。它**不量化** prefill、`lm_head`、V 投影、9/16/17 层 down 投影、NAR 与 VAE：这些仍按 BF16/FP32 运行。`lm_head` 是 BF16，VAE 是 FP32。

被量化的 decode 线性层做的是 Hadamard-128 旋转后的 INT8：权重按输出行、激活按每 token 每 128 通道分块，scale 契约是 `max(amax, 1e-8) / 127`。研究者补丁 0001 加入 `quantize_act_h128` 融合激活量化和 `gemv_int8_block_kernel`；本次编译产物在 gfx1100 机器码中实际有 **16 条 `v_dot4_i32_i8`**（不是把 WMMA 当证据）。运行时的 server identity 同时报告 `patched_modules=165`、`quant_dispatch={mode:"fused", fused:true, symbol:"quantize_act_h128"}`、`extension_symbols={linear:true, quantize_act_h128:true}`——不是只看环境变量。

## 24 GB 的瓶颈：不是“模型小一点就行”

W7900D 上 H 的 76 条记录，torch 峰值从 22.3 GB 攀到 45.6 GB。源码核算指向两个池：`VelocityGraphPool` 最多保留 8 个 NAR 捕获图（每图携带 1.1–1.6 GiB KV），`GraphSessionPool` 每个容量桶保留最多 4 个 AR session（跨桶不设总上限）。H 的 76 个请求对应 76 个不同 NAR 形状，所以“越跑越慢/越跑越满”有明确的容量解释。

v1.4 的 0003 补丁没有改模型数学：它把 NAR active velocity shape 限制为 **1**，换形状时同步等待旧 replay → 关闭图 → GC → empty_cache → 重捕获；AR 闲置 session 全池上限 **1**，在分配新容量桶前先淘汰其它桶；并修好池满 fallback 丢失 query_chunk_size 的漏洞（长曲实际 tile=1024）。所有这些由 `SGLANG_YUE2_CAPACITY_24GB=1` 等固定 env 控制，并写进 server identity 与 runtime fingerprint。

结果证明这些路径确实在跑：P0（40.96 s 音频、ABC128/sem1024 探针）4 条同形请求的 `shape_count` 恒为 1、captures=1、hits 从 0 涨到 3、每条 64 次 replay、无 fallback；4 条 shape-switch（semantic 1024→768→1024→512）产生 4 次捕获、3 次淘汰、0 次 busy fallback，全部 EOS 成功。P0 的 torch 峰值从冷启动 16.97 GB 稳定在 ~18.1 GB（max reserved），Windows 独立 1 Hz 计数器专用显存峰值 19.77 GiB、共享 1.14 GiB。

**必须直说的边界：** 正式 pair `B_p187_c0/c1` 虽然都成功，但 c0 的 torch max reserved 为 **23,170 MiB**（Windows 专用峰值 23.42 GiB、共享 2.54 GiB）；c1 到 **25,790 MiB**，Windows committed 峰值 **28.66 GiB**、共享 **5.88 GiB**，Windows 可用物理内存最低约 8.5 MB。也就是说，**第二条长曲依赖 WDDM 共享显存回填**，不能写成“纯 24 GB 显存驻留”。目前还不能说所有 384 条都能靠回填稳定完成；这是本次容量工作最需要作者/AMD 共同审阅的负结果和后续测量项。

## 速度：离线 RTF 0.96，但不要把它说成“实时”

截至快照的 4 条正式候选，总客户端墙钟 1023.26 s，总音频 1065.87 s，合计 **RTF 0.9600**（实时倍速 1.0416×）；逐条 RTF 分别为 0.9839（p187 c0）、1.0959（p187 c1）、0.8400（p059 c0）、0.8752（p059 c1）。这是离线生成的时间比，不是首音频延迟，也不是流式播放。

慢在哪里：典型 c0 中 ABC 36.2 s、semantic 145.8 s、NAR 82.9 s、VAE 9.9 s。semantic 是最长的一段，NAR 32 步叠 1024 tile 次之；当前 NAR 是 `triton_fallback`（没有 gfx1100 AOT sgl_kernel），不是 AOT。热服务的 4 条中，冷/重启后的第一条还包含 server load（本机已编译缓存后约 30–77 s）和 26 s warmup；按 4 条平均墙钟粗算约 14 条/小时、约 62 音频分钟/小时（不含加载与重试，不能当 SLA）。

有趣的对照是迁移探针 p059：v1.4 的 p059_c0/c1 与 H 的旧记录 **FLAC、PCM24、帧数、ABC/semantic token 数逐位相同**，而本机墙钟分别从 230.8 s / 234.8 s 降到 199.0 s / 209.6 s。这只能说明同一路径的确定性与本机开销差异；**不是**控制变量的加速比，更不能推导 INT8 对 BF16 的加速。

## 数值：GEMV 同输入逐位一致 ≠ 无损

新采的真实激活（165 模块、2310 次调用、K=2048/6144）显示：scale 相对差 1.06e-7、量化码一致率 0.99989164（差 1 code），但**反量化相对 L2 最大 0.00151846，超过预注册的 1e-4 阈值**。按原门槛，`NUMERICS` 仍为 FAIL，不能写无损、音质非劣或“全链路无损”。同一量化输入下 165/165 个 GEMV 与 reference 输出逐位一致（agreement 1.0，rel L2 0.0），这只证明 kernel 算术一致，抵不掉量化误差。

## 还缺什么，哪些话现在不能说

- 384 条生成/1536 次 ASR/1920 个指标值/192 选优尚未齐；Q3O 的 24 GB placement 尚未冻结。因此本稿**不报告**最终 PER、SongBench、MuQ-MuLan、AllMusicCaps、Q3O 分数，也不比较音质。
- 没有同机 BF16 基线；不报“同机 BF16→INT8 加速比”或非劣。
- 没有 native ROCm vLLM 证据；ASR 后端明确是 `transformers-rocm-fallback`（若后续按计划完成）。
- 没有独立逐 replay 钩子的 AR 主图计数；当前只把真实响应的 `cuda_graph`/`deepselect_step_graph` 与组件级图捕获 PASS 分开报告。
- 24 GB 结论受 WDDM 共享回填限制；没有纯 24 GB 驻留或“全部长曲无忧”的结论。
- 没有上游合并、没有 AMD 官方认证、没有作者签字；B4-Safe 的 rows=1 旧结论不适用于锁定 INT8 kernel（两侧 kRowsPerWarp 都是 4）。

## 给作者与 AMD 的核对清单

1. H128 量化的具体实现与 scale/Hadamard 边界（`*.v`、9/16/17 down、prefill BF16）是否与作者预期一致；
2. 研究补丁的 `quantize_act_h128` 融合路径与作者的激活复用如何分别归因；
3. B4-Safe 的 rows=1 表述更正，以及保留 BF16 的 linear 路径（locked BF16 rows=4）是否值得单独测 dispatch；
4. 24 GB 下 WDDM 共享回填的可接受性与长期稳定性；是否作者有更成熟的按阶段卸载/offload 建议；
5. 完整 384/1536/1920 的评测和 Q3O 全长容量方案仍需本任务后续补齐后才可作为联合发布依据。

## 复现与许可

最短路径、模型 SHA、命令与恢复方法见 `README.md` / `QUICKSTART_WSL2.md`；原始数据与逐项证据见 `EVIDENCE_INDEX.md`。YuE2 权重按模型卡为 CC BY-NC 4.0；SGLang、Flash Float、WildSongBench 及评测资产分别遵循各自许可与署名。本机试听包使用另备原创歌词并排除在 WSB 之外；不发布 WildSongBench 原始歌词、识别文本或受限音频。本稿为送审稿，不是已发布博客，也未上传或提交 PR。
