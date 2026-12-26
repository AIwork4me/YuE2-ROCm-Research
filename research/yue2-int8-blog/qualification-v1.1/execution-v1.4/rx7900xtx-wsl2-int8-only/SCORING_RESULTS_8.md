# SCORING_RESULTS — 前 8 条正式 B 候选（4 指标；非全量）

**快照：** 2026-12-25T02:29Z（UTC）  
**Campaign:** YUE2-INT8-1.4-RX7900XTX-WSL2-B  
**评测器:** wsb_metrics-2026.09.09.2-rocm101-patched-v14（由 WildSongBench 2026.09.09.2 bundle SHA bd550b36… 重建；release code 104/104 gate PASS）  
**统计范围:** **8/384** 正式候选（4 个 prompt pair）的 **4/5** 指标；**不是全量 WSB**，不得当作最终质量结论。  
**缺失:** Q3O（8/8 candidates pending；24GB full-length placement unresolved）；其余 376 条候选及对应 ASR/指标未完成。failures.jsonl 的 8 条全部为 `metric_absent: Q3O`。

## 1. 数据与计数

| 量 | 当前 | 目标 |
|---|---:|---:|
| 正式生成 B | 8 | 384 |
| 真实 ASR repeats | 32（8×4） | 1,536 |
| 候选指标值（PER/SongBench/MuQ-MuLan/AllMusicCaps） | 32（8×4） | 1,920（含 Q3O） |
| 候选指标值（含 Q3O） | 0/8 Q3O | 1,920 |
| 已选 prompt 数 | 4 | 192 |
| 已选 4 指标值 | 16 | 960（五指标） |
| Selected Q3O | 0 | 192 |

**输入/证据:** asr_repeats_B.jsonl (32 rows), metric_results_B.jsonl (32 rows), candidate_scores_B.csv (8 rows), selected_192_B.csv (4 rows), evidence/scoring/coverage.csv, coverage_summary.json, failures.jsonl；receipts 在私有 state-v14/wsb/scores/B/receipts/。  
**ASR 后端:** 全部 32 repeats 为 transformers-rocm-fallback（冻结评测器 patch 0007/0011 路径；batch=8，asr_internal_batch=1）。未用 native vLLM，未混用后端；NATIVE_PER 未通过/未验证。  
**evaluator identity:** 所有 metric/repeat/candidate 行的 evaluator_identity、evaluator_id 相同：wsb_metrics-2026.09.09.2-rocm101-patched-v14；config_id qualification-v1.4；runtime fingerprint 308577162…。

## 2. 候选级结果（未加权的 8 条；Q3O 留空=PENDING，不是 0）

| slot | PER | SongBench | MuQ-MuLan | AllMusicCaps | Q3O | selected |
|---|---:|---:|---:|---:|---:|---|
| B_p004_c0 | 0.05502846 (5.50%) | 6.532120 | 0.610478 | 0.419973 | PENDING | False |
| **B_p004_c1** | **0.04174573 (4.17%)** | **7.071035** | **0.653814** | **0.356963** | PENDING | **True** |
| B_p059_c0 | 0.09297297 (9.30%) | 6.703550 | 0.577332 | 0.457108 | PENDING | False |
| **B_p059_c1** | **0.05837838 (5.84%)** | **6.824362** | **0.580546** | **0.449625** | PENDING | **True** |
| B_p175_c0 | 0.38356164 (38.36%) | 6.513102 | 0.574870 | 0.256865 | PENDING | False |
| **B_p175_c1** | **0.21347032 (21.35%)** | **6.456089** | **0.499906** | **0.336757** | PENDING | **True** |
| **B_p187_c0** | **0.24260355 (24.26%)** | **6.549218** | **0.482126** | **0.232411** | PENDING | **True** |
| B_p187_c1 | 0.99802761 (99.80%) | 6.345355 | 0.314703 | 0.364787 | PENDING | False |

（PER 为字面比例；0.0584=5.84%。每候选 4 个 real repeats；candidate_scores_B.csv 的 selected 字段：4 个 True，与 selected_192_B.csv 4 行一致。）

## 3. 选优（按预注册 tuple）

选优函数：per-prompt 在 c0/c1 中取 min (PER, edits, abs(hyp-ref), candidate_index)；每槽 4 repeats 先取 min (PER, edits, abs(hyp-ref), repeat_index)。本轮选的 4 个 winner：

| prompt | winner | PER tuple (PER, edits, |hyp-ref|, idx) | SongBench | MuQ-MuLan | AllMusicCaps | selection_id |
|---|---|---:|---:|---:|---:|---|
| 4 | B_p004_c1 | (0.041746, 22, 6, 1) | 7.071035 | 0.653814 | 0.356963 | 06fd5a59… |
| 59 | B_p059_c1 | (0.058378, 54, 16, 1) | 6.824362 | 0.580546 | 0.449625 | 06fd5a59… |
| 175 | B_p175_c1 | (0.213470, 187, 12, 1) | 6.456089 | 0.499906 | 0.336757 | 06fd5a59… |
| 187 | B_p187_c0 | (0.242604, 246, 80, 0) | 6.549218 | 0.482126 | 0.232411 | 06fd5a59… |

**选中 4 prompt 的仅作描述统计（n=4；无 CI，不能外推 WSB）：**

- micro PER = 100 × (22+54+187+246) / 全部 selected reference phonemes = **15.2304%**
- mean SongBench = **6.725176**；mean MuQ-MuLan = **0.554098**；mean AllMusicCaps = **0.343939**；Q3O = PENDING
- 全 8 候选（未选优）micro PER = 29.5033%。**不要把 unselected 的 average 当 selected 表。**
- bootstrap 20,000 次预注册需要完整 192 选优后才有意义；本轮不计算最终 CI，不给非劣判断。

## 4. 必须保留的异常与解释边界

- **B_p187_c1 的 ASR：4/4 repeats truncated=true, finish_reason=length, generated_tokens=4096, valid_tokens=0, eos=false, hyp_phonemes=2, edits=1012**，PER=0.9980。按预注册规则不丢弃、不补 zero：它是“ASR 达上限/EOS 失败”的观测，status=complete 但 asr_all_terminated=false。它告诉我们该候选（以及可能的 ASR 行为）是弱项，但不能单凭 PER 判定音频质量；应作为异常保留并在后续人工/诊断中复查。它被选优规则淘汰（c0 PER 0.2426 胜 c1 0.9980）。
- 全部 32 repeats 都是 status=complete；4 个 p187_c1 repeats 是仅有的 truncated。4 个 repeats 对同一 candidate 的 PER 数值完全一致（temperature=0 / greedy）；仍是 4 次独立 ASR 调用（batch_seconds 等见 receipts），不是复制粘贴。
- ASR 后端是 transformers-rocm-fallback（vLLM._C 导入有 libcudart 缺失警告后走文本 transformers 路径）。因此不写 native ROCm vLLM，也不把本结果与 native 路径比较。
- 评测用的音频：8 条都是正式 B 候选（generation_runs_B.jsonl），每个 48 kHz stereo FLAC hash 在 candidate_scores_B.csv 中绑定；PER 输入为完整音频，ASR 4 repeats，不截短输入。
- Q3O 缺失是指标阶段，不是音频截断。failures.jsonl 8 条全部是 Q3O pending；没有删除任何候选/重复。
- 还有 376 条正式 B 尚未生成；当前 8 条为 4 个 prompt pair，非随机/非分层抽样，**不能外推总体**。

## 5. 复算命令

```bash
D=/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.4/rx7900xtx-wsl2-int8-only
python3 "$D/analysis/recompute_scores_v14.py" --root "$D"
python3 "$D/scripts/validate_v14_cpu.py"
sha256sum -c "$D/MANIFEST_SHA256.txt"
```

独立复算：analysis/recomputed_scores_summary_v14.json（candidate_rows=8, asr_repeats=32, metric_rows=32, selected_rows=4, errors=[]）。
