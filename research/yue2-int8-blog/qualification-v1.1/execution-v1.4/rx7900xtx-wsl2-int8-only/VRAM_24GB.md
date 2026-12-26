# VRAM_24GB — RX 7900 XTX 24 GB / WSL2 容量、共享显存与修复证据


> **更新（2026-12-25T01:45Z）：** 本文件正文是 01:13Z 的快照（4/384）。其后 supervisor 完成 B_p175_c0/c1，正式 B 记录增至 **6/384**（均 EOS/EOS；墙钟 304.69 / 232.85 s，音频 302.36 / 249.88 s；累计墙钟 1560.80 s / 音频 1618.11 s，合计离线 RTF **0.9646**；torch peak 23,334 / 25,196 MiB；Windows shared 3.14 / 5.87 GiB）。与此同时，一个**非 WSB 的原创试听探针**（listening1）在 NAR 处 >9 min 无进展后中止（INCIDENTS.md / INC-001，不计入任何分布或分母）。supervisor 已暂停，当前 PENDING 项目未变；请以 `STATUS.json`、`generation_runs_B.jsonl` 为准。

**Campaign:** `YUE2-INT8-1.4-RX7900XTX-WSL2-B`  
**状态:** 实测进行中；本文的容量数字全部来自本机 RX 7900 XTX 24 GB、Windows 11 + WSL2 和 ROCm 10.1.0 的 v1.4 运行，未混入 H（W7900D 48 GB）的计时或峰值。H 只用于提出待验证假设。

## 0. 一页结论

- 本机 PyTorch/HIP 报告的设备是 **AMD Radeon RX 7900 XTX, gfx1100, 25,728,102,400 B（24,536.2 MiB / 23.96 GiB），48 CU**，不是 W7900D。
- H 的 76 条记录显示峰值从 22,332 → 45,590 MiB 增长，且 76/76 条 NAR shape key 互不相同。源码核算表明两个缓存池可累积约 11.85 GiB（8 个 VelocityGraph）+ 最多约 21.4 GiB（4 个容量桶 × 每桶 4 个 GraphAR session）。这些只是 **H 上的源码假设**，不是 v1.4 的运行结果。
- v1.4 引入并强制了源码补丁 **0003-v14-24gb-memory-controls.patch**（`SGLANG_YUE2_CAPACITY_24GB=1`）：NAR 仅保留 1 个 velocity shape（换形状时同步淘汰→关闭→GC→empty_cache→重捕获）；AR GraphSessionPool 全局 idle 上限 1 个、换容量桶先淘汰 idle；补上池满 fallback 丢失 query_chunk_size 的修复；逐阶段 `YuE2_MEM24GB` 遥测。
- P0（40.96 s 音频，ABC 128/semantic 1024，截断，只作容量探针）首请求峰值 reserved **16,972 MiB**，max allocated **16,298.7 MiB**；随后 3 条同形稳态请求峰值 18,164 / 18,140 / 18,112 MiB，不再增长。Windows 独立计数器：dedicated 峰值 **19.765 GiB**，shared 峰值 **1.136 GiB**。
- 形状切换 4 条（semantic=1024,768,1024,512）捕获 4 次、淘汰 3 次、始终 `shape_count=1`、`busy_fallbacks=0`、`evicted_replays=192`，全量成功；说明修改后的淘汰/重捕获路径可用。
- 首批两条 **正式** WSB 候选 B_p187_c0/c1 都成功（eos/eos，实际音频 279.92 s / 309.56 s）。但容量非常紧：c0 torch max reserved **23,170 MiB**，Windows dedicated 峰值 23.419 GiB、shared 2.543 GiB；c1 torch max reserved **25,790 MiB**，Windows dedicated 22.665 GiB、shared **5.885 GiB**、committed 峰值 **28.659 GiB**，Windows 可用物理内存最低约 8.5 MB。**c1 是通过 WDDM 共享显存回填完成的，不能写成纯 24 GB 显存驻留。**
- 服务器退出后 dedicated 回落到约 **1.33 GiB** 的桌面基线（本机开始运行前约 1.33–1.46 GiB）。这一回落是交接（gen → scoring → Q3O）的硬检查：必须等旧 worker 真正退出并回到基线。
- 结论：24 GB 下完整长曲生成“能成”，但第二批 SOTA 峰值已经依赖共享显存。必须报告 WDDM 迁移；进一步的长期稳定性和 Q3O 仍需继续实测。Q3O 的 24 GB placement 目前为 **PENDING_CAPACITY_PROBE**，H 的 34/14、44.21 GiB 数值一律不继承。

## 1. 计量口径（不可相加）

| 口径 | 来源 | 本机示例 / 说明 |
|---|---|---|
| torch allocated / reserved | `torch.cuda.memory_allocated/reserved()` + `max_memory_*`，worker 内每阶段 `YuE2_MEM24GB` | 进程内 PyTorch 分配；`max_reserved` 含 allocator 缓存，不能当作实际驻留 |
| torch `mem_get_info` | HIP 设备读数（WSL / DXCore） | total 25,728,102,400 B；空闲时约 24.5 GB |
| Windows dedicated / shared / committed | Windows `Win32_PerfFormattedData_GPUPerformanceCounters_GPUAdapterMemory`，AMD LUID `0x00000000_0x00013AF9_phys_0`，1 Hz | 含桌面/其他进程基线（dedicated ~1.33 GiB）；与 torch 不可相加。shared 是 WDDM 回填，不是专用 24 GB |
| host free RAM | Windows `Win32_OperatingSystem.FreePhysicalMemory` | 与 WSL RAM（MemTotal 24,607,700 kB）分开记录 |
| 系统基线 | WSL `/proc/meminfo`；Windows 计数器 | WSL 23.47 GiB；32 GiB 物理 RAM；16 GiB swap；memlock hard 64 MiB |

**规则：** 不把 allocated+reserved 相加，不把 Windows shared 写成专用显存，不将 H 的 48 GB sysfs 峰与 v1.4 的 24 GB 数字拼接。所有峰值标注来源和时间窗。

## 2. 计量点与原始证据

- P0 首次：`evidence/probes/p0/probe_summary.json`，原始 server log：`evidence/probes/p0/server.log`（含逐阶段 `YuE2_MEM24GB`）。
- P0 稳态 4 条：`evidence/probes/p0-steady/probe_summary.json`、`windows_sampler_analysis.json`、`server.log`；Windows 原始 1 Hz 样本：\`/mnt/c/Users/Rocm/Desktop/YuE2/ops_logs/p0_steady_gpu_sampler.jsonl\`（本地证据，不在公开包）。
- P0 shape-switch 4 条：`evidence/probes/p0-shapes/probe_summary.json` + `windows_sampler_analysis.json` + `server.log`。
- 正式 pair B_p187 c0/c1：`generation_runs_B.jsonl`、`evidence/probes/formal_b187_pair_windows_memory.json`、`evidence/probes/formal_b187_pair_gpu_sampler.jsonl`；server log 在私有 state `state-v14/wsb/ledger/server_logs/`。
- 设计/冻结：`design/CAPACITY_POLICY_24GB.json`（sha256 `5f493778…`）、`design/PROTOCOL_FREEZE.json`、`patches/0003-v14-24gb-memory-controls.patch`（sha256 `479a184f…`）。

## 3. P0 探针（非正式分母）

### 3.1 首请求（冷服务）

参数：上游 `song.json`（sha256 6b590fc4…），cot=full，CFG=1.0，ODE32，ABC 上限 128，semantic 上限 1024，legacy VAE core=1024 halo=16；种子 831001。两阶段均达到上限（truncated，属于容量探针，不是正式 WSB 数据）。

| 阶段 | allocated MiB | reserved MiB | max_allocated MiB | max_reserved MiB | mem_free MiB |
|---|---:|---:|---:|---:|---:|
| after_base_model_load | 6,926.0 | 6,936.0 | 6,926.0 | 6,936.0 | 16,079.8 |
| after_model_load | 8,180.1 | 8,182.0 | 8,180.1 | 8,182.0 | 14,910.1 |
| after_vae_load / after_load | 8,687.8 | 8,696.0 | 8,687.8 | 8,696.0 | 14,395.1 |
| ar_session_acquired (capacity=1536) | 8,855.8 | 8,876.0 | 8,855.8 | 8,876.0 | 14,185.8 |
| after_abc | 8,891.0 | 8,922.0 | 8,898.0 | 8,922.0 | 13,990.7 |
| after_semantic | 8,891.0 | 8,922.0 | 8,898.0 | 8,922.0 | 13,943.2 |
| nar_fused_weights_built | 10,682.6 | 10,714.0 | 10,682.6 | 10,714.0 | 12,147.6 |
| velocity_graph_captured | 11,003.4 | 11,196.0 | 11,075.6 | 11,196.0 | 11,650.9 |
| after_nar / after_session_release | 11,003.4 | 11,196.0 | 11,075.6 | 11,196.0 | 11,685.3 |
| after_vae_decode | 11,258.5 | 15,892.0 | **16,298.7** | **16,972.0** | 6,976.6 |

首请求 client_wall=33.203 s，audio=40.9587 s；ABC 2.354 s、semantic 13.778 s、NAR 7.223 s、VAE 4.257 s；HTTP 200，WAV FLOAT 48 kHz stereo 可解码。峰值 reserved 16,972 MiB，来自 `response.peak_memory_mb` 与 worker 遥测相互一致。

### 3.2 同形稳态 4 条（同一 server）

| request | client_wall s | torch peak memory_mb | NAR s | VAE s |
|---:|---:|---:|---:|---:|
| 0 | 25.98 | 16,972 | 6.70 | 3.12 |
| 1 | 21.84 | 18,164 | 5.90 | 0.46 |
| 2 | 21.92 | 18,140 | 5.90 | 0.54 |
| 3 | 21.85 | 18,112 | 5.92 | 0.47 |

- 第 2 条起稳定在 ~18.1 GB（reserved 高水位不再上涨）；第 1 条首请求的 16.97 GB 是冷启动低值，不是稳态。
- `nar_velocity_pool`：shape_count 始终 1，captures 1，hits 0→1→2→3，replays 64→128→192→256，evictions 0，fallbacks 0，busy_fallbacks 0。
- 同形 4 条期间 AR session 复用（capacity 1536），未见跨桶累积。
- Windows 1 Hz 采样：dedicated 峰值 **19.765 GiB**，shared 峰值 **1.136 GiB**，committed 峰值 **21.012 GiB**；dedicated 最小 1.299 GiB。

### 3.3 shape-switch 4 条（同一 server）

semantic 上限序列 1024 → 768 → 1024 → 512（abc 128；其它同 P0）：

| request | semantic cap | client_wall s | torch peak_mb | evictions | captures | evicted_replays | shape_count | busy_fallbacks |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1024 | 25.94 | 16,972 | 0 | 1 | 0 | 1 | 0 |
| 1 | 768 | 18.53 | 15,756 | 1 | 2 | 64 | 1 | 0 |
| 2 | 1024 | 22.87 | 18,216 | 2 | 3 | 128 | 1 | 0 |
| 3 | 512 | 13.72 | 14,154 | 3 | 4 | 192 | 1 | 0 |

NAR 的 `query_chunk_size=1024` 对长 shape 生效（P0 短 shape 为 None）；`fast_path=true` 始终是 `session-fast`，没有回退到 reference/eager；4 条均 HTTP 200。Windows 采样 dedicated 峰值 15.097 GiB / shared 1.183 GiB / committed 19.625 GiB（窗口内 113 样本）。这直接支持“换形状淘汰 → 释放 → 重捕获”路径有效；**不**表示跨 8 条真实长曲必然稳定。

## 4. 正式 pair 实测（B_p187_c0 / c1）

两条均走冻结的 WSB 协议：cot=full、CFG=1.0、ODE32、ABC≤4096、semantic≤9000、legacy VAE、48 kHz stereo；在同一个新 server 上先 warmup（26.0 s）再顺序生成两条（BS=1，concurrency=1）。

| slot | seed | audio s | client_wall s | ABC tok / EOS | semantic tok / EOS | torch peak_mb | max allocated MiB | FLAC sha256 |
|---|---:|---:|---:|---|---|---:|---:|---|
| B_p187_c0 | 831188 | 279.9187 | 275.402 | 2435 / eos | 6998 / eos | 23,170 | 19,564.0 | a55192cdaefbed7c… |
| B_p187_c1 | 831206 | 309.5587 | 339.253 | 3162 / eos | 7739 / eos | 25,790 | 19821.7 | 40a30fb5021926e9… |

`max allocated` 来自 server log 的 after_vae_decode（`max_allocated_mib`）；B_p187_c0 的 `max_reserved_mib=23170`，B_p187_c1 为 25790。warmup 的 after_vae_decode 峰值是 16298.7 / 16972。

Windows 独立采样（按每个 `started_utc..finished_utc` 窗口）：

| slot | 窗口样本 | dedicated 峰值 | shared 峰值 | committed 峰值 | host free 最低 | 判定 |
|---|---:|---:|---:|---:|---:|---|
| B_p187_c0 | 267 | **23.419 GiB** | **2.543 GiB** | **26.077 GiB** | 0.51 GB | dedicated 已接近 23.96 GiB，且 shared 回填 |
| B_p187_c1 | 327 | 22.665 GiB | **5.885 GiB** | **28.659 GiB** | **0.0085 GB** | torch reserved 25.19 GiB > 24.54 GiB；明显 WDDM 共享回填 |

服务退出后 dedicated 回落：全局样本最后值 **1.3324 GiB**（与启动前 ~1.33 GiB 一致）。因此 handoff 基线应看 Windows dedicated 回落，而不是 torch allocator 的 reserved。

### 4.1 后续 p059 pair（supervisor 自动批，同一新 server 2 条）

| slot | audio s | client_wall s | torch peak_mb | Windows dedicated 峰值 | shared 峰值 | committed 峰值 | host free 最低 |
|---|---:|---:|---:|---:|---:|---:|---:|
| B_p059_c0 | 236.879 | 198.99 | 22,716 | 22.918 GiB | 2.543 GiB | 25.571 GiB | 2.23 GB |
| B_p059_c1 | 239.519 | 209.62 | 25,020 | 21.860 GiB | 5.885 GiB | 27.857 GiB | 0.092 GB |

两条均 eos/eos；c0 的 FLAC sha256 以 `10b1fbdc…` 开头，与 H 的旧校准哈希相同（仅说明跨平台轨迹可复现，不把 H 行计入 v1.4）。c1 再次出现 5.885 GiB shared 回填。连同 B_p187 pair，本报告写作时正式完成 **4/384**，全部来自 v1.4 本机；后续批次继续走 supervisor + pause/resume。

**必须如实写出的限制：**

1. 24 GB 卡能完成这两条长曲，但 B_p187_c1 的实际峰值超过了 24 GiB 的专用显存：torch max reserved 25,790 MiB，Windows committed 28.66 GiB，shared 最高 5.88 GiB。它依赖 WDDM 共享显存回填（并伴随 Windows 可用物理内存接近 0、可能的换页/抖动）。
2. 这是“本机、这两条输入、这个 runtime/补丁版本”的容量结论；不能推导出所有 384 条都能靠 shared 回填稳定完成。
3. 第一轮 pair 之后我们保持 `max_consecutive_requests_before_restart=2`（一个 server 最多两条）作为初始冻结策略。若后续出现 OOM/超时，必须按新容量版本处理，隔离旧记录，不静默改阈值或丢样本。
4. 没有做“纯 24 GB 驻留”主张；没有把 shared 计入 dedicated。

## 5. 瓶颈、源码修复与归因

源码/实测依据（完整分析见 `design/VRAM_ADAPTATION_DESIGN.md`；补丁 `patches/0003-v14-24gb-memory-controls.patch`）：

| 结构 | 原始行为 | v1.4 修复（gate=24GB） | 实测效果 |
|---|---|---|---|
| `nar_fast.VelocityGraphPool` | 最多保留 8 个 shape 的捕获图；池满后的 `SessionNAR` fallback 丢失 `query_chunk_size` | 只保留 1 个 active shape；shape miss 时按 LRU 等待/淘汰：sync → close → gc → empty_cache → 重新捕获；in-use 图绝不淘汰；fallback 显式传 `query_chunk_size` | shape-switch 4 条：captures=4/evictions=3/shape_count=1/fallbacks=0；长曲 query tile 1024 生效 |
| `cuda_graph.GraphSessionPool` | 每个 (branches, capacity) 桶可保留 4 个 idle session；桶数不设上限 | 全池 idle 总上限 1，跨桶；新分配前淘汰其它桶 idle；借出的 session 不淘汰；容量/预算/reopen 语义不变 | 同形 4 条复用；正式 pair 在 warmup 后出现 `graph_session_evicted`，随后 capacity=13824 复用；无 OOM |
| NAR fused 权重 | 持久缓存 ~1.75 GiB；图会读取其地址 | 保持默认不释放（`SGLANG_YUE2_CAPACITY_FREE_NAR_FUSED=0`）；可选路径会先 drop 图再释放，属实验选项，未启用 | `nar_fused_weights_built` 只发生 1 次；未改变数值路径 |
| 165 INT8 模块的 BF16 原始权重 | 仍为 prefill 常驻（约 2.445 GiB） | 未在 v1.4 第一阶段移动/卸载（风险高：prefill/NAR reference 会用），仅在设计中列出下一步 | 归属为“未做”，不能声称释放 |
| 遥测 | 原只有 sysfs（WSL 不存在）→ peak_vram_bytes=0 | 新增 worker 逐阶段 `YuE2_MEM24GB`（带 gate 的子计数）与独立 Windows 1Hz GPU 计数器采样 | 本文所有峰值来自两套独立观测 |

**什么解释了峰值：** 实测阶段（P0）：base 6.93 GiB → model 8.18 → VAE 8.69 → AR session 8.86 → NAR fused 10.68 → velocity graph 11.00 → VAE decode 16.30 GiB allocated。长曲的 7000/7741 帧 NAR KV 与 VAE 峰值显著更高，正式 pair 到 23.17–25.79 GiB reserved。我们**没有**把这些归因于“某单一 kernel”；只把可直接观测的 allocator/Windows 计数器拿出来对账。

## 6. 容量修复的验证清单

- [x] 1 个 active velocity shape + LRU 淘汰后重捕获（4 条 shape-switch 实测）。
- [x] 同形 4 条 steady，峰值稳定而不是线性增长。
- [x] 正式长曲 2 条成功，EOS/EOS，无截断，FLAC/PCM24 可解码，sha256 已入账。
- [x] Windows dedicated 在 server 退出后回落至 ~1.33 GiB。
- [x] 所有 gate 值进入 server identity 的 `execution_environment`、preflight、RUNTIME_FINGERPRINT。
- [x] 未改采样、ODE、精度、上下文或 token 上限；未把 fallback/eager 计入目标路径。
- [ ] 8 条混合形状/长曲连续请求的整条轨迹（待 supervisor 在后续正式批次覆盖）。
- [ ] Q3O 24 GB placement / 全长容量（PENDING_CAPACITY_PROBE，另见 `design/EVALUATOR_PLAN.md`）。
- [ ] 连续多个 server 重启周期的 8 条稳定性（待）。

## 7. 复现

```bash
# 激活隔离运行时 + v1.4 固定环境（含容量 gate）
source /home/rocm/yue2-int8-blog-1.4/runtime-rocm101/activate_rocm101.sh
D=/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.4/rx7900xtx-wsl2-int8-only
source "$D/env_v14.sh"

# 预检（含 WSL/GPU/权重/源代码/容量 gate）
python3 "$D/scripts/preflight_rocm101.py" --require-idle

# P0 探针（非正式分母）：4 条同形 + 4 条 shape-switch
python3 "$D/scripts/probe_p0.py" --tag p0 --requests 4 --port 30085
python3 "$D/scripts/probe_p0.py" --tag p0_shapes --requests 4 --sem-cycle 1024,768,1024,512 --port 30085
```

正式 batch 使用 `ops/run_formal_batch_v14.sh`（带 Windows 1Hz GPU 采样）与 `v14_supervisor.py`（单实例、心跳、暂停/恢复），见 `README.md` / `EVIDENCE_INDEX.md`。


## Q3O 24 GB capacity probe (2026-12-27)

Frozen planner at measured free VRAM 23.26 GiB chooses 13 resident / 35 streamed layers; streamed expert bytes are 39.38 GiB, above host MemTotal 23.47 GiB and 64 MiB memlock. Q3O stays 0/PENDING. See analysis/Q3O_24GB_CAPACITY_PROBE.md and analysis/q3o_capacity_probe_24gb.json.
