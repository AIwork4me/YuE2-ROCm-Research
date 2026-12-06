# RC7.5 最终科学报告（中文）

生成时间：2026-12-06T13:00Z
硬件：AMD Radeon PRO W7900D，gfx1100，48 GB，Unique ID `0xb06d0be3ca5604d6`
总体结论：**`RC75_SCIENTIFIC_QUALIFICATION_NOT_MET__CAPACITY_BLOCKED`**
（Gate A 仅因 NFS 容量失败；Gate B 因 0/768 新生成而未达成。）

## 一、22 个必答问题

1. **此前在 `/data` 的历史资产是否已恢复到 NFS？**
   是。`armA_state_20261116T1145Z.tar.gz`（7,670,242,173 B，SHA-256
   `45e7c0f9…c32da7`）已复制到
   `/workspace/rc75/recovery/historical_archives/` 并校验通过。历史 armB
   384 个 WAV 已无损转 FLAC（逐文件 PCM 解码 SHA 相等），保留原有 WAV
   SHA/FLAC SHA/PCM SHA 收据。另有 90 个 legacy 实验证据文件（762 MiB）
   已复制到 NFS。
2. **当前 NFS 实际容量？** 25 GiB quota，报告时已用约 22 GiB，剩余
   **3.0 GiB**；inode 充足。
3. **本轮重要科研产物是否都有持久化副本？** 在已完成范围内是：数据
   tarball、evaluator 身份、补丁、依赖锁、armA/armB、pilot、qualification
   原始评分与音频 fixture 均在 NFS。768 首新歌未生成。可重建的模型权重和
   venv 缓存仍在 `/data`，已有固定 revision/SHA 或构建 recipe。
4. **Native ROCm vLLM ASR 是否恢复？** 是。vLLM 0.19.1+rocm724 从固定
   tag v0.19.1 源码构建，torch 2.10.0+rocm7.14.1，真实 gfx1100 执行
   Qwen3-ASR-1.7B，4 次重复协议跑通。
5. **PER Batch=8 截断的源码级根因？** 不是模型强制截断。冻结
   `eval_worker.py` 的 receipt wrapper 用 padding 后的 batch 张量宽度
   `row.shape[0]` 判定每行 `finish_reason`；一个 loop 行会把整批标成 4096。
   同一 8 条音频在 batch1/batch8 的真实无 EOS 行都只有 1/8（`wsb_101_r1`）。
6. **空转写及 Batch=1 剩余截断？** `wsb_120_r1` 在 transformers 与 vLLM
   下都输出 `language None<asr_text>` 并在 token 3 EOS，4/4 为空，是真实的
   双引擎模型行为（RC5.1 全 384 中仅 2/384 如此），不是可修复的后端 bug。
   `wsb_101_r1` 的 transformer 重复循环在 vLLM 下得到完整 2118 字符转写。
7. **PER 与官方 8.44% 的真实差距？** 历史全 192：vLLM ROCm 选中集
   micro PER **8.4488%**（官方 8.44%，+0.009 pp）；transformers 为
   17.7699%。四个极端的 Pilot Prompt：vLLM 选中均值 **14.92%**，官方同四
   Prompt 参考 14.32%（+0.60 pp）；transformers 22.67%。
8. **差距来源？** Pilot 上：ASR 引擎替换（transformers→vLLM，同音频）
   **+7.75 pp**；官方 Prompt composition（同四 Prompt 14.32% vs 192 的
   8.44%）+5.88 pp；vLLM 对官方同 Prompt 残差 +0.60 pp；batch 选择漂移
   +0.46 pp；B4-Safe 0.00 pp。全 192 上引擎效应约 +9.32 pp。
9. **MuLan 是否对齐？** 历史全 192：0.509395 vs 官方 0.5068（+0.0026），
   在 ROCm 范围内判定 `EVALUATOR_ALIGNED`。Pilot 0.3853 是 4 个极端长度
   Prompt，不是总体估计；官方无逐 Prompt MuLan 参考，无法独立分解。
10. **AllMusicCaps 是否对齐？** 历史全 192：0.405181 vs 官方 0.4054
    （−0.0002），`EVALUATOR_ALIGNED`（ROCm 范围）。
11. **五项评测器达到 E0/E1/E2 哪级？** 五项均通过 E0（官方源码/权重/
    协议身份）和 E1（执行、拒绝错误输入、聚合）。E2：MuLan/AMC 64 音频
    ×2 进程 128/128 精确；SongBench 64/64 值精确；PER 选中值跨进程 8/8
    精确；Q3O 同音频重复精确。**CUDA 跨厂商 E2 未建立**。
12. **ROCm vLLM 与 ROCm Transformers 是否等效？** 否。同音频 PER
    选中集 22.67% vs 14.92%（+7.75 pp）；全 192 为 17.77% vs 8.45%。
13. **CUDA 与 ROCm 等效性是否得到实验支持？** 否。无 NVIDIA 主机，
    `CUDA_CROSS_VENDOR_EQUIVALENCE_NOT_ESTABLISHED`。
14. **Q3O 是否在 48GB 完整执行？** 是。全曲 21,984/17,860/24,940/25,416
    frames（100 Hz），4/4 `stop`，0 非法分，峰值 44.42 GiB < 47.98 GiB；
    同音频两次运行分数均 4.833333。
15. **768 首是否全部生成？** 否，**0/768**。25 GiB quota 无法容纳约
    15.4 GiB 新 FLAC + 收据余量；用户明确暂不扩容。
16. **S0/S3 有多少配对音频逐字节相同？** RC7.4-Y Pilot 8/8 FLAC 逐字节
    相同（16/16 自然双 EOS）。768 新 campaign 未生成，不能外推。
17. **五项评测覆盖率？** 新 768：全部 0%。资格/历史：PER 8 候选（vLLM
    两进程）+ 历史 192 分析；MuLan/AMC 64 音频；SongBench 8 音频；Q3O 1
    次重复 + 4 个选中收据。均明确标注，不再冒充 FULL。
18. **两组 Official Selected 192 最终成绩？** RC7.5 未产生新的 192 选中
    集，因此没有新成绩。历史 RC5.1 全 192：SongBench 6.736891、MuLan
    0.509395、AMC 0.405181、PER(vLLM) 8.4488%、Q3O(旧截断 judge)
    4.393986。
19. **B4-Safe 是否保持实时性能？** 历史冻结收据为 RTF 0.97799、1.022×、
    相对 B3 1.1366×；本轮未重跑性能 campaign，故没有 768 全量性能统计。
    8 对配对音频逐字节相同，未发现质量回归。
20. **是否达到 RC7.5 Scientific Qualification？** 否。Gate A 仅容量失败；
    Gate B 因无 768 新生成/评测未达成。已完成的质量校准与评测器等效性
    证据成立。
21. **未解决问题？** NFS 扩容、NVIDIA CUDA 参考、官方 CUDA-PER 选中集
    对应的 MuLan/AMC 重评、Q3O corrected full-192、vLLM 0.19.1 与 0.14.0
    差异、ASR knife-edge 的精确 kernel 算术、vLLM 批内 2/8 候选的轻微
    greedy 非确定性（选中值不受影响）。
22. **是否具备进入用户产品仓库资格？** 否。Gate C 未执行，且无 768
    全量证据；不得发布为用户产品成绩。

## 二、最终质量记分板（历史全 192 与 Pilot）

| Metric | Official YuE2 | W7900 全 192 | Pilot S0 | Pilot S3 | S3 vs Official（同口径） |
|---|---:|---:|---:|---:|---:|
| SongBench | 6.7316 | 6.736891 | 6.8436* | 6.8436* | +0.1120（4 Prompt） |
| Q3O | 4.6819 | 4.393986† | 4.5833* | 4.5833* | −0.0986 |
| MuLan | 0.5068 | 0.509395 | 0.3853* | 0.3853* | −0.1215（极端样本） |
| AllMusicCaps | 0.4054 | 0.405181 | 0.3459* | 0.3459* | −0.0595（极端样本） |
| PER | 8.44% | 8.4488%（vLLM） | 14.92%* | 14.92%* | +0.60 pp（官方同四 Prompt 14.32%） |

`*` Pilot S0 与 S3 音频 8/8 逐字节相同，S0 值由音频 identity 映射，非独立重评。
`†` RC5.1 旧 judge（30 s 截断）；corrected full-length 未跑全 192。

## 三、任务状态

| Task | Status | Actual GPU Evidence | NFS Evidence | Scientific Verdict |
|---|---|---|---|---|
| F00 Asset Protection | PASS | 否 | armA SHA/armB PCM 收据 | RESCUED |
| F01 PER Alignment | PASS（科学） | ASR batch/empty 复现、vLLM 2×8 首 | reports/rc75/per | PARTIALLY_ALIGNED |
| F02 MuLan/AMC | PASS（ROCm） | 64 音频×2 进程 | reports/rc75/mulan_amc | EVALUATOR_ALIGNED |
| F03 Equivalence | PARTIAL | 精确重复、Q3O 全曲 | reports/rc75/equivalence | ROCm PASS；CUDA NOT |
| F04 Evaluator Freeze | FROZEN | 是 | RC75_EVALUATOR_FROZEN.json | ROCm scope |
| F05 768 Generation | BLOCKED | 否 | FULL_768_GENERATION_AUDIT.json | CAPACITY |
| F06 Full Evaluation | BLOCKED | 否 | FULL_FIVE_METRIC_AUDIT.json | CAPACITY |
| F07 Analysis | PARTIAL | 历史+Pilot | OFFICIAL_ALIGNMENT_REPORT.md | ALIGNED(历史)/未完成(768) |
| F08 Performance | NOT_RERUN | 历史收据 | PERFORMANCE_CONFIRMATION.md | 1.022× historical |

## 四、证据根

`/workspace/rc75/`、`/workspace/rc74y_evidence/`、
`/workspace/YuE2-SGLang-ROCm/reports/rc75/`、`/workspace/YuE2-SGLang-ROCm/campaign/rc75/`。

本报告不把历史成绩冒充 RC7.5 新生成结果，不把 ROCm 内部一致性冒充
NVIDIA/AMD 跨厂商等效，不把 8 对配对结果外推到 768。
