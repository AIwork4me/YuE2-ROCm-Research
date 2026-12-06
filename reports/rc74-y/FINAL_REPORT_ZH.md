# MISSION RC7.4-Y 最终科研与工程报告

执行环境：真实 AMD Radeon PRO W7900D 48 GB（gfx1100，Unique ID
`0xb06d0be3ca5604d6`），ROCm driver 7.1.3.31500000，HIP 7.14.60850，
Ubuntu 24.04 / Linux 6.8。所有质量、性能、Q3O 与稳定性数字均来自本轮真实
GPU 执行；未使用历史成绩冒充新实验。

## 结论摘要

1. **官方 WildSongBench 已按字节精确恢复**：`m-a-p/WildSongBench@e361b85a8d7365d3079fa9647641a87ce3c8c5b5`，192 prompts，prompts/Manifest/评测器 tar 的 SHA-256 与历史冻结契约一致。
2. **官方评测器为 R0 精确恢复 + R2 ROCm 兼容重建**：release `2026.09.09.2`；104/104 代码文件、175/175 资产通过官方校验；评分数学、权重、选择、聚合未改。
3. **五项指标 5/5 已在本轮 16 首全新 Pilot 上测得**（官方 selected 集 4 Prompt × 2 Arm；Q3O 另对 S3 全 8 候选评分，S0 因音频逐字节相同按身份映射）。
4. **B4-Safe 数值与采样保持成立**：8/8 配对 FLAC 完全相同，16/16 自然双 EOS，0 截断。
5. **B4-Safe 真实 HTTP Client E2E = 0.97799 RTF（1.022× 实时）**，B3 重建 = 1.1116 RTF；同音频配对加速 1.1366×。
6. **Q3O 在 48 GB 上打通**：selected 均值 4.5833/5（官方 4.6819，−0.099，落在预注册 −0.25 的 Pilot 筛选界内）；峰值显存 44.26 GiB，全曲输入，无截断。
7. **PER 仍有实质差距**：selected 22.67% vs 官方 192 首 8.44%；但对同 4 Prompt 的官方 per-prompt 参考为 14.32%，差距 +8.35pp，根因是 ASR 后端差异、空转写/4096 截断模式与运行时差异，而非 B4-Safe。
8. **MuLan 0.3853 vs 0.5068、AllMusicCaps 0.3459 vs 0.4054**：在极端长度 Prompt 上低于官方聚合；无同 Prompt 官方参考，不能宣称等价，也不能归因于 B4-Safe。
9. **生产 Worker 已接入真实生成入口**：`run_wsb.py` 使用 slot flock、quarantine、partial、验证后发布；NFS 不支持 `renameat2`，以带收据的两阶段提交实现 no-clobber 发布并通过真实 NFS 资格测试。
10. **RC7.5 未授予**：12 次基础 Soak 已 12/12 通过；100 次扩展 Soak、取消/超时矩阵、第二物理主机、外部独立评审、CUDA/vLLM 等价性未完成，且绝对质量仍有差距。诚实结论为 `RC75_ADMISSION_NOT_GRANTED_MULTIPLE_BLOCKERS`。

## 1. 官方 Dataset 是否恢复？

是，`EXACT_CONTENT_RECOVERED`。历史失败原因是使用了 **Model API**（`/api/models/...` 返回 404）。本轮改用 **Dataset API**：

```
/api/datasets/m-a-p/WildSongBench -> 200
revision e361b85a8d7365d3079fa9647641a87ce3c8c5b5
prompts.jsonl               1b554a82…
reproduction_manifest.jsonl 859e5225…
evaluation/wsb_metrics.tar.gz bd550b36…
```

Persistent 副本在 `/workspace/rc74y_evidence/dataset/`；新目录解压恢复演练
104/104 通过（`RESTORE_DRILL_RESULTS.json`）。192/192 Prompt、语言 98 en /
94 zh、顺序、seed 公式均核验。

## 2. 本地评测器是否恢复/重建？五项身份

| Metric | 恢复身份 | 说明 |
|---|---|---|
| SongBench | `OFFICIAL_EXACT` | 官方代码 + 权重，R0 |
| PER | `ROCM_COMPATIBILITY_QUALIFIED` | 官方公式/权重；Qwen3-ASR-1.7B；vLLM CUDA→transformers ROCm，batch 1（patch 0011） |
| MuQ-MuLan | `ROCM_COMPATIBILITY_QUALIFIED` | 官方 MuQ-MuLan-large / MuQ / XLM-R，R0 权重 + ROCm runtime |
| AllMusicCaps | `ROCM_COMPATIBILITY_QUALIFIED` | 官方 AMC/Omarrq/MPNet 权重 |
| Q3O | `ROCM_COMPATIBILITY_QUALIFIED` | 官方 `PaperQ3OScorer`/权重/选择/解析不变；judge engine 为 ROCm transformers/SDPA thinker-only + hybrid CPU offload |

评测器 bundle 与官方协议是否等效：**在声明范围内等效**。所有评分数学、
权重、候选选择、聚合均未修改；差异仅在执行引擎与环境（torch 2.10 ROCm、
ASR batch 1、Q3O judge engine），均已独立补丁、SHA 门禁并在
`release.json` 披露。**未证明**与 CUDA/vLLM 数值等价。

## 3. 全新 16 首 Pilot

冻结 4 Prompt：EN short #120、EN long #101、ZH short #31、ZH long #22；
各 2 个官方 seed；S0 与 S3 各 8 首 = 16 首。全部重新生成，无截断：
16/16 natural dual EOS；S0/S3 配对 8/8 FLAC 逐字节相同。

## 4. 五项质量成绩（selected；官方 192 参考）

| 指标 | S3 B4-Safe | S0 B3 重建 | 官方 YuE2 192 | 说明 |
|---|---:|---:|---:|---|
| SongBench Avg ↑ | **6.8436** | 6.8436 | 6.7316 | Pilot 通过筛选界 |
| Q3O (0–5) ↑ | **4.5833** | 4.5833 | 4.6819 | 在 −0.25 Pilot 界内 |
| MuQ-MuLan ↑ | **0.3853** | 0.3853 | 0.5068 | 低于绝对筛选界 |
| AllMusicCaps ↑ | **0.3459** | 0.3459 | 0.4054 | 低于绝对筛选界 |
| PER ↓ | **22.67%** | 22.67% | 8.44% | 同 4 Prompt 官方 14.32% |

S0 数值由音频逐字节相同映射（不冒充独立运行）；单候选跨进程 S0/S3 完全
一致。Pilot 不能作为总体非劣效性证明。

## 5. B4-Safe 数值、采样与性能

* 真实权重固定轨迹：96 steps × 2 requests × rows1/fused 组合，全部
  `max_abs_err=0.0`、`max ULP=0.0`。
* 全新 Pilot：8/8 FLAC 相同，16/16 EOS，0 截断。
* 全曲 HTTP Client E2E：S3 **1804.30 s** / 1844.91 s 音频 = **0.97799 RTF
  （1.022× 实时）**；S0 2050.80 s = 1.1116 RTF；加速 **1.1366×**。
* 关键路径：Semantic AR 74.8%，ABC 16.1%，NAR+VAE 残差 9.1%。语义 AR 为
  带宽受限，每步读取约 7.2 GB 权重，约 370 GB/s（峰值 864 GB/s 的 ~43%）。

## 6. PER / Q3O 与官方差距解释

**Q3O**：4.5833 vs 4.6819（−0.099）。全曲输入（audio_frames 17,860–
21,984，即 178.6–219.8 s），greedy，1024 token 输出，全部 stop；峰值
44.26 GiB；无截断、无 invalid score。差距在 4 个极端 Prompt 的噪声范围，
需 192 首全量才能下结论。

**PER**：selected 22.67%，官方同 4 Prompt 14.32%，+8.35pp。根因：
1) ROCm batch-8 transformers 路径 32/32 次重复全部撞 4096 token 上限
   （PER 49.88%），patch 0011 已强制 batch 1；
2) 仍有 1 个候选 4/4 截断、1 个候选 4/4 空转写（PER 100%），按协议保留；
3) CUDA vLLM 与 ROCm transformers 非逐位等价；
4) Pilot 为极端长度样本，官方同 Prompt 已高于 8.44% 聚合；
5) B4-Safe 与 B3 音频完全相同，故差距不是 B4-Safe 造成。

## 7. 生产 Worker 与稳定性

* `run_wsb.py` 已接入 Atomic lifecycle；`rc807r1_gen_worker_atomic` 同步使用
  能力化发布。
* 真实目标 NFSv4.1：flock/fsync/mkdir/no-clobber PASS；`renameat2
  RENAME_NOREPLACE` 返回 EINVAL。实现 `TWO_PHASE_COMMIT_NFS`（独占 mkdir →
  硬链接/复制 → fsync → `PROMOTION_COMMIT.json`），失败 fail-closed；NFS
  资格测试与 11 项单元生命周期全部通过。
* 12 次基础 Soak：**12/12 PASS**（0 失败，1865.6s，峰值显存 27.6 GiB，全部 TWO_PHASE_COMMIT_NFS 发布，见 `stability/BASIC_SOAK_RESULTS.json`）。
* 100 次扩展 Soak：NOT_RUN（资源/时间），未伪装为 PASS。
* 取消/超时、服务端崩溃：NOT_RUN；Worker 崩溃/partial 恢复：PASS。
* 并发：两进程同 slot 互斥 PASS；多 HTTP 客户端隔离 NOT_RUN。
* 跨会话：P1 新进程、P2 新目录恢复 PASS；P3 新容器无权限，如实记录。
* 第二主机：SECOND_HOST_NOT_RUN。

## 8. 因果（Y03）

* B4-Safe：kernel → numerics → logits → sampling → token → audio 的差异链
  **不存在**（逐位相同），因果链以“零效应”闭合。
* B4-Graph：历史 55.375 max-abs 是 stale prefill buffer 测量错误；gfx1100
  无 DeepSelect，无可观测 step-graph logits，first-divergence/干预
  **NOT_ESTABLISHED**。不阻塞 B4-Safe。
* RNG：fresh seed 可复现；不 reseed 复用会漂移；reseed 后恢复；不同 seed
  不同。step-graph RNG NOT_RUN。

## 9. 性能与时长研究

* B4-Safe 之后瓶颈：Semantic AR。未发现新的端到端合格候选；1.5×/2× 均未
  达到（当前 1.022×，需再提升 1.47×/1.96×）。
* rocprofv3 trace 受运行时 ABI 不匹配阻断（host rocprofv3 1.1.0 无法附加
  wheel 内 ROCm 7.14.1：`undefined symbol hsa_amd_vmem_export_fabric_handle,
  version ROCR_1`）；关键路径来自生产 HTTP 阶段计时，未把 profiler 数据当作
  性能成绩。作者 PR 中 step graph/DeepSelect/fused decode/fast NAR/FA3 在
  gfx1100 不适用，未移植。
* ABC-only 时长：ABC 小节/BPM 估计时长 R²=0.9949、MAE=1.86 s；语义 token
  与音频严格 25 帧/s。D3 选择在 180s±10s 命中率 11.4%→14.8%，30/40/60/120s
  为 0%（自然时长下限 130 s）。95% 产品目标未达到；需要 plan 再生/编辑或
  时长条件后训练。

## 10. RC7.5 准入

`RC75_ADMISSION_NOT_GRANTED_MULTIPLE_BLOCKERS`

主要阻断：扩展 Soak、取消/超时、第二主机、外部独立评审、CUDA/vLLM 等价性、
绝对质量差距（MuLan/AMC/PER）与全量 192 Prompt 验证。B4-Safe 本身数值与
采样保持已达标；Q3O/SongBench 在 Pilot 上接近或超过官方参考。

## 11. 回答 20 个必答问题

1. Dataset 恢复：是，精确。
2. 评测器：R0 精确 + R2 ROCm 重建。
3. 五项身份：见 §2。
4. 等效：声明范围内等效；未证明 CUDA 等价。
5. 错误 API：是，Model→Dataset 已修正。
6. 全新 16 首：是。
7. 五项成绩：见 §4。
8. B4-Safe 保持：8/8 FLAC、16/16 EOS、0 截断。
9. HTTP E2E：0.97799 RTF（1.022×）。
10. PER/Q3O 差距：见 §6。
11. Worker：已接入真实入口。
12. 12/100：基础 Soak 12/12 PASS；扩展 100 未运行。
13. 跨会话/主机：P1/P2 PASS，P3 无权限，第二主机 NOT_RUN。
14. G30：B4-Safe 零差异闭合；Graph NOT_ESTABLISHED。
15. 新瓶颈：Semantic AR（~75%，带宽受限）。
16. 新性能候选：无；B4-Safe 仍是最佳合格候选。
17. ABC-only：预测准确、选择有小幅收益；产品目标未达成。
18. 距 1.5×/2×：当前 1.022×，需再提升 1.47×/1.96×。
19. 准入：NOT_GRANTED_MULTIPLE_BLOCKERS。
20. 待做：768 全量、扩展 Soak、取消/超时、第二主机、CUDA 等价、Graph
    可观测、时长条件控制/后训练。

## Mission Scoreboard

| Mission | Scientific Verdict | Engineering Verdict | GPU Evidence | PR | Remaining Blocker |
|---|---|---|---|---|---|
| Y00 | PASS | PASS | CPU/FS + asset hashes | PR-A | 无（R2 范围已声明） |
| Y01 | PARTIAL | PASS_CHAIN | 16 songs + 5 metrics + Q3O 44.26 GiB | PR-B | 绝对质量差距；全量 192 |
| Y02 | PARTIAL | PARTIAL | 16 pilot + 12 soak | PR-C | 扩展 Soak/取消/第二主机 |
| Y03 | PARTIAL | PASS_B4_SAFE | 96-step bitwise + RNG matrix | PR-D | Graph 不可观测 |
| Y04 | NEGATIVE (no 1.5×) | PASS_BEST_CANDIDATE | 8 matched songs | PR-E | rocprof trace/bandwidth |
| Y05 | PARTIAL | NEGATIVE | 176 historical + 8 ABC | PR-F | 时长控制未达产品目标 |
| Y06 | PASS (internal) | PENDING | evidence index | Summary | 外部独立评审 |

## 证据索引

`reports/rc74-y/recover/`, `eval/`, `stability/`, `cause/`, `perf/`, `song/`；
持久化原始证据 `/workspace/rc74y_evidence/`；全局账本
`campaign/rc74-y/`。

## GitHub Draft PR 交付

| PR | 范围 | 链接 |
|---|---|---|
| #47 | Y00 评测器恢复与持久环境 | https://github.com/AIwork4me/YuE2-ROCm-Research/pull/47 |
| #48 | Y01 B4-Safe 五指标科学质量 Pilot | https://github.com/AIwork4me/YuE2-ROCm-Research/pull/48 |
| #49 | Y02 生产 Atomic Worker 与稳定性 | https://github.com/AIwork4me/YuE2-ROCm-Research/pull/49 |
| #50 | Y03 数值因果 | https://github.com/AIwork4me/YuE2-ROCm-Research/pull/50 |
| #51 | Y04 端到端性能 | https://github.com/AIwork4me/YuE2-ROCm-Research/pull/51 |
| #52 | Y05 完整歌曲与时长控制 | https://github.com/AIwork4me/YuE2-ROCm-Research/pull/52 |
| #53 | Y06 汇总、准入裁决与证据索引 | https://github.com/AIwork4me/YuE2-ROCm-Research/pull/53 |

全部为 Draft，未合并；未向用户产品仓库推广任何未完成 RC7.5 全量验证的 Runtime。
