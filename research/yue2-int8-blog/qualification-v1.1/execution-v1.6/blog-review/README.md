# YuE2 INT8 联合技术审阅包

[中文工程稿](../rx7900xtx-blog-final/BLOG_DRAFT_ZH.md) · [五项得分及 95% 区间](numeric/five_metrics_ci.csv) · [逐首 Q3O 分数与权重](numeric/q3o_384.csv) · [独立复算结果](SOURCE_RECOMPUTE.json) · [数据来源](sources.json)

**工程稿可以交给王翼和 AMD 审阅。** 384 首候选的五项分数已齐全。结论适用于这套生成和评分流程。INT8 数值等价、VAE 选优稳定性和 AMD 正式发布审核仍有独立的验收要求。

## 同一批音频，两台设备分工

RX 7900 XTX 在 Windows + WSL2 上生成两个候选，共 192 条提示。生成链路采用 YuE2 INT8 H128 B0，原生 vLLM PER 和其他三项分数沿用冻结账本。Radeon 8060S 只补充 Q3O，未参与这里的生成计时。Q3O 的 Qwen3-Omni-30B-A3B-Instruct 评审模型使用 BF16。控制端在 WSL2 CPU 上运行，推理工作进程使用 Windows 原生 ROCm、PyTorch 2.12.0+rocm7.14.1 和 MATH SDPA，42 层常驻、6 层流式。该协议独立列报，没有用历史 W7900D 分数补空。

| 样本 | 微平均 PER ↓ | SongBench | MuQ-MuLan | AllMusicCaps | Q3O（0–5）| 有效单元 |
|---|---:|---:|---:|---:|---:|---:|
| 全部候选 | 17.755349% | 6.709830 | 0.501164 | 0.405755 | 4.702172 | 1,920 / 1,920 |
| 每条提示选一首 | 8.410751% | 6.720979 | 0.503760 | 0.409897 | 4.709890 | 960 / 960 |

全量 Q3O 的 95% 区间为 [4.621309, 4.774462]，选优集为 [4.628486, 4.783624]。两组嵌套，不能把选优前后的差值解释成模型改进。不同评分器的分值不求和。Q3O 属于模型评分，不能代替人类偏好研究。

## 复核了什么

1. [RX 数值包](../closeout-rx7900xtx-final/public_evidence/)含 384 条生成记录、384 条候选记录、1,536 次 ASR 结果和 1,536 个四指标单元。[原验证器](RX_NUMERIC_VERIFICATION.json)完成 350 项检查。各候选取四次 ASR 中的最佳结果，每条提示在两个候选中按 PER、编辑数、音素长度差绝对值和候选序号顺序选优，192 项均与历史名单一致。Q3O 不参与。
2. [Windows R3](https://github.com/AIwork4me/YuE2-ROCm-Research/tree/53c0241740adb755a2b84da2574e608c3c7e1ca6/research/yue2-int8-blog/qualification-v1.1/execution-v1.6q/radeon8060s-q3o/windows-native-r3) 的[独立检出复验](R3_REMOTE_VERIFICATION.json)完成 9 项检查，清单 56 项。新增的联合脚本按候选编号、提示索引、种子、FLAC 和 MP3 摘要连接两批记录，同时核对已记录的 PCM 摘要、完整采样数、特征帧数和逐首平台自检。没有重新解码音频。
3. 每首按适用维度的权重复算 Q3O，再对歌曲求算术平均。调性按 MIREX 允许小数分值，20 首权重为 5，均分 0.650，另 364 首不适用，权重为 0。PER 用总编辑数除以总参考音素数。置信区间按语言分层，以提示为单位重采样 20,000 次，种子 74074。两候选保持配对。8 个样本组的 40 行点估计与区间均在 1e-12 容差内复现。
4. 比较 223 条同音频记录，177 条的 Q3O 分数完全相同。8060S 减去 W7900D 的配对平均差为 +0.0171，95% 区间为 [−0.0039, +0.0382]。区间包含零，不足以证明等价。单条样本的 7 步固定输入对照中，GPU 与 CPU 首选 token 一致 7/7，前五集合一致 7/7，顺序一致 6/7。没有验证全模型在所有输入上的等价性。
5. 最后一次工作进程日志记录 270 次完成，复用 114 份既有评分，共 384 份。零重试只适用于最后一次监督器尝试。先前日志中有中断记录。Q3O 评审推理累计约 14.65 小时，不能算进音乐生成 RTF。正式评分未截短输入，生成端有 10 个候选触及至少一种生成上限，全部保留在分母中。

## 不用 GPU 的复核方法

从本目录运行，依赖 Python 和 NumPy。原机音频、提示词、模型权重和转录均不需要。无参数模式读取本目录与同级 RX 数值包。带参数模式还会逐首校验 Windows 原始证据，并复算跨设备对比。

```bash
python -B ../closeout-rx7900xtx-final/verify_closeout.py --receipt /tmp/yue2-rx-check.json
python -B verify_joint.py
python -B -m unittest -q test_joint
python -B ../closeout-rx7900xtx-final/scripts/scan_strict.py numeric
```

如需核对音频身份和跨设备比较，可在仓库中取出与本报告固定绑定的 R3 版本。

```bash
git fetch --depth=1 origin 53c0241740adb755a2b84da2574e608c3c7e1ca6
tmp=$(mktemp -d)
git worktree add --detach "$tmp/r3" 53c0241740adb755a2b84da2574e608c3c7e1ca6
python -B verify_joint.py --r3 "$tmp/r3/research/yue2-int8-blog/qualification-v1.1/execution-v1.6q/radeon8060s-q3o/windows-native-r3"
```

## 稿件和证据的边界

原 RX 单机验收的 `Q3O=0/384` 描述当时取消的 GPU 任务，原始 23 项裁决不变。这里记录的是两台设备产生的联合评分，不能声称在 RX 7900 XTX 上单机完成五项。没有重跑 BF16 生成对照，不主张量化无损、质量不劣、纯 24 GB 显存运行或流式首音延迟。模型试听引用[作者演示](https://yiakwy-xpu-ml-framework-team.github.io/AMD-sglang-yue2/)。

对外准备材料时，请选用本目录的 numeric 和同级 RX 的 public_evidence 两个数值目录。两个目录均通过严格数据扫描。代码仓中的原始实验目录仍含环境路径与摘要，旧提交和 PR 差异可能展示已删除的内容。仓库历史没有改写。发布范围、数据授权和联合署名请遵循作者与 AMD 的审阅结论。

**English editorial note.** On this RX 7900 XTX workstation, the 384 offline generation requests produced 24.09 hours of audio in 22.60 hours of cumulative client time. The duration-weighted RTF was 0.9382 and 308 requests finished in less time than the audio duration. Q3O was scored separately on Radeon 8060S using native Windows ROCm and a WSL2 control process. All five metrics cover the same 384 candidates and 192 native-PER selections. The study does not establish a speedup over BF16 or numerical equivalence.
