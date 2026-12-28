# YuE2 INT8 1.6 工程稿复核说明

[工程稿](BLOG_DRAFT_ZH.md) · [23 项验收](FINAL_ACCEPTANCE.json) · [作者待确认事项](AUTHOR_REVIEW.md) · [原定性能分析](V16_F07_ABLATION_REPORT.md) · [远端校验](REMOTE_VERIFICATION.json)

## 自然歌曲的两种时间口径

两组均为 INT8，R 使用作者原始 Python 激活量化，B 使用 HIP 融合量化 B0。下表来自 F07 的 24 对自然歌曲。与 384 首 B0 整曲评测使用不同样本，不能合并分母。

| 量 | R | B |
|---|---:|---:|
| 客户端累计耗时，秒 | 4,928.460478 | 4,570.320315 |
| 累计输出音频，秒 | 4,753.608008 | 4,889.728008 |
| 加权 RTF，即累计耗时除以累计输出时长 | 1.036783 | 0.934678 |

原定主指标是总耗时之比 1.0784×，95% CI [0.9403, 1.1999]。区间包含 1，保留原判。B 的累计音频长 2.86%，故另列**事后探索**。加权 RTF 比值 R/B 为 1.1092，95% CI [1.0546, 1.1545]。单位音频耗时下降 9.85%，95% CI [5.18%, 13.38%]，按每秒音频计算少用 0.1021 秒。12 条提示中 11 条方向一致，逐一剔除提示后比值在 1.1004–1.1374 之间。

按提示成对聚类重采样 20,000 次，每次保留提示下两颗种子以及两种实现。每次先累加时间再计算比值，取 2.5% 和 97.5% 分位数。与原始检验复用随机流。输出长度、内容和结束位置可受推理路径影响，归一化无法恢复相同的生成任务。样本量为 12 个提示簇，额外指标未经预注册，未作多重检验校正，禁止据此改写主结论或声称稳定整曲提速。

[逐提示数据](analysis/f07_v16/NATURAL_RTF_BY_PROMPT.csv) · [完整估计和区间](analysis/f07_v16/NATURAL_RTF.json) · [脚本](scripts/v16_natural_rtf.py)

## 公开数据的复现范围

本次只做 CPU 复核。原有生产内核、模型、音频、候选表、选优名单和门槛保持原状。历史文档中的绝对路径、实验时间、输入哈希和预注册记录描述原机。请以当前公开版本的清单校验下载内容。文档中的固定数据链接指向本次公开数据提交，最终验收与回执请从 PR #58 最新版本读取。回执校验其父提交，避免要求文件包含自身提交哈希。

- [变换清单](analysis/PUBLIC_PROJECTION.json)记录 376 个源文件及对应导出文件的 SHA-256，含 v1.4 的 1 项、v1.5 的 98 项和 v1.6 的 277 项。仅在 #58 的当前文件树调整历史版本的公开副本。原始工作分支、旧提交及其余历史对象不属于此次清理范围。
- ASR 文本、歌词、可逆 token 等字段仅保留哈希或必要统计。29 份含 token 的 NPZ 以成员摘要代替。F07 轨迹保留配对差异位置与长度。可以复算评分聚合、选优和时延，无法从公开摘要重建语音识别、逐字比对或音频。
- Graph 事件中的一个输出文件名字段由 `target` 更名为 `profile_output`，以 gzip 存储。公开版解压后摘要为 `0fef5b69e2e2ef3d45f04db9e6cc0eb28edd8fa1833ad778480b80dd48386942`，原采集摘要以 `fd94fa63` 开头。两者计数一致。F08 从 45,284 条公开事件重新计算，排除预热后为 18 次请求，42,547 次 AR 回放和 1,152 次 NAR 回放。计数来自软件钩子。
- F07 主表验证从 152 条记录还原 76 对数据，使用记录中的 token 摘要比较序列，复核分派、固定预算、自然歌曲和分层区间。原机私有会话日志中的启动耗时不在公开复算范围内。F04、F05 的原始音频与 ASR 推理需原机资产。
- RX 7900 XTX 原始记录的 Q3O 为 0/384。后续 [8060S 评分与联合复核](../blog-review/README.md)补齐同一批音频的 384 项分数，不回填原始单机账本。工程稿可供作者讨论，完整科学验收和 AMD 正式发布审核尚未通过。

## 公开副本第二轮清理

针对独立审计发现的额外字段，公开副本移除了 F04 转录数组和提示标题，18 份回放的逐步 token 排名、14 份 CSV 中的可逆序列列、历史文档中的转录摘录及音频传输清单中的本机路径。逐步 argmax 数组已改存为不一致位置和总步数，保留 9,435 步中有 213 处不同、首次不同在第 728 步的核对依据。旧的逐 token 分析需要原始受控输入。已更新导出清单与数值包源摘要，数值结果不变。

第一轮 376 项映射仅覆盖第一轮导出范围，其他调整由当前 SHA-256 清单覆盖。以 [联合审阅包](../blog-review/README.md)列出的两个严格数值目录准备对外附件。大目录仍包含路径或摘要，历史提交和 PR 差异仍可能包含原文。

## 在干净检出中复核

在仓库根目录使用 Python 3 和 NumPy。校验器会运行 F07、F08、F10、全部 23 项状态结构检查及相对链接检查，结果输出至工作树外。公开导出前后摘要的对应关系需要受控的原始数据才能重新生成。

```bash
F=research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final
python3 -B "$F/scripts/v16_remote_verify.py" --clone "$PWD" --sha "$(git rev-parse HEAD)" --out /tmp/yue2-public-check.json
python3 scripts/public_evidence_guard.py
python3 research/yue2-int8-blog/scripts/verify_public_package.py --package research/yue2-int8-blog
```

**English summary.** The planned natural-song elapsed-time comparison remains inconclusive. The exploratory duration-normalized ratio is 1.1092 (95% paired prompt bootstrap interval 1.0546–1.1545). Generated duration is an outcome of each path. The estimate does not establish a matched-work speedup, numerical equivalence or a comparison with BF16. The published data support aggregation checks. Original audio and private ASR inputs are required for new inference.
