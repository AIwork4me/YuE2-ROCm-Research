# RC7.3-B 最终报告 — W7900 证据重验证、全新工作区评估器与物理发布闭环

**日期：** 2026-12-03（原始 W7900D 主机，同物理设备 0x14588db1c8f9ccba）
**仓库：** https://github.com/AIwork4me/YuE2-ROCm-Research（任务期间由 YuE2-SGLang-ROCm 更名）
**分支：** `mission/rc73-b-w7900-physical-closure`（RC7.3-A `5d59f5b` 的前向继承；PR #23 保持不动）
**结论速览：** `RC73_DEVELOPER_REFERENCE_CONDITIONAL_READY`（G46 时长控制范围明确除外；详见 §T）

---

## A. 执行判定（Executive Verdict）

| 领域 | 判定 | 依据 |
|---|---|---|
| CPU 证据闭环 | **GO** | B01–B05 全部完成于原始主机 |
| 冻结证据完整性 | **GO** | 83,390/83,390 全哈希验证（B01）；实验后复验再次 83,390/83,390（B11.3） |
| 突变保障 | **GO** | 31/31 期望码 KILLED 真实重执行；pristine PASS 0 问题；原件零污染（B03） |
| Q3O Processor 正确性 | **GO** | 边界矩阵 + 源码级根因 + 最小复现器（B04） |
| 全新工作区评估器 | **GO** | 四个新 venv、冻结清单逐包安装、532 包版本一致（B05） |
| 物理五指标试点 | **GO**（同主机） | 24/24 确定性回执字节一致；Q3O 8/8 token 级一致（B06） |
| PER 异常发现 | **GO（诊断）** | 双机制分离并以四位小数复现全部历史单元（B08）；正式 PER 8.702155% 不变 |
| 取消/恢复 | **GO** | ACTIVE_CANCELLATION_PASS + UNFINISHED_SLOT_RESUME_PASS + 评估器恢复（B09） |
| 发布就绪 | **CONDITIONAL_READY** | G57 由实际门导出；G46 FAIL 保留 |
| 独立验收 | **未达成（如实）** | 无 CUDA 对照、无第二主机、无作者/AMD 验收 |

## B. 精确 Git 状态

- 起点：RC7.3-A HEAD `5d59f5b`（PR #23，open）。终点（本报告提交时）：本分支 HEAD（见 PR 页 check 记录）。
- PR #22（RC7.1–RC7.2，head `1cf5837`）与 PR #23（open, mergeable clean）状态经 REST API 复核；本任务未自合并、未 force-push、未打 tag。
- 任务期间仓库被所有者更名为 **YuE2-ROCm-Research**（301 重定向已验证，全部 SHA/PR 编号不受影响）；远端 URL 已更新。任务期间另有并行操作者向 main 合并 PR #24（RC800-803，`4276f5c`）——与本分支无冲突，已如实记录。
- 本地遗留：`mission/w7900-q3o-rocm-48g-full-scoring`（`da4ed3e`，未推送的探索分支）与其 stash `rc7-m0-preserve-q3o-wip` 完整保留，未被本任务消费。
- 历史脚本 vs 实际执行差异（如实披露）：RC7.2 审计器执行哈希 `301767d7` ≠ 提交版 `93ddeb53`（后者复现了全部结果）；`rc71_run_per.py` 提交版的 manifest 提取丢弃 `seed/target`（历史执行保留了它们）。两处差异均已用提交版重跑验证等价。
- CI：本分支关键提交的 check-run（cpu + q3o-moe-cpu-numerics）经独立 REST 记录绑定（`B10_CI_RECEIPT.json`）；最终 head 的检查在推送后于 PR 页核验（避免自指 CI 声明）。1cf5837 与 5d59f5b 的远端 CI 亦为绿（API 复核）。

## C. 冻结证据完整性

- B01（任务开始）：分配 83,390 / 验证 83,390（83,381 常规文件 + 9 个树内符号链接按目标内容验证）；modified=0、missing=0、error=0；manifest Git blob `2b97224a` 身份绑定；唯一物理文件 83,382。
- 两个已披露的存储/工具契约发现：(1) 9 个冻结符号链接条目——历史 manifest 记录的是目标内容（哈希逐一匹配），链接身份本身不可由 manifest 证明；(2) NFS 读取触碰 ctime + 客户端属性缓存导致 v1 竞争检查器假阳性（捕获的 stat 元组证明只有 ctime 变化）——v2 工具按强制身份（dev/ino/size/mtime）守卫并以内容哈希为准。
- B11.3（任务结束复验）：**再次 83,390/83,390、0/0/0** —— 本任务未改动任何历史科学工件。

## D. 全量原始证据审计（B02）

- 384/384 生成回执：种子契约、冻结生成身份 `7b931087…`、runtime 树、模型哈希、GPU UUID、ODE 步数、cot=full、FLAC 哈希 + 全解码（有限 PCM、48 kHz 立体声、时长对账）——新硬化审计器 `--decode-audio` 重跑 ALL-PASS 0 问题。
- 1,536 个 ASR repeat 槽位、min-PER repeat 选择、官方 best-of-2 重推导 192/192 零失配；MP3/FLAC/PER 行链路 384/384 绑定。
- 五指标独立重算与发布值**逐位一致**：SongBench 6.74099、PER 8.702155%、MuLan 0.507012、AMC 0.407567、Q3O legacy 4.363322 / corrected 4.699324；parser replay（官方冻结代码）双臂 0 失配。
- 完成分类（互斥）：both_eos 374 + 截断带语义 EOS 4 + 截断带 ABC EOS 1 + 仅截断 5 = 384。

## E. 突变重验证（B03）

pristine PASS 0 问题；31/31 以期望 violation code 真正 KILLED（M01–M20 + M07a/b + N01–N10），逐行注入指纹证明、原件冻结哈希核验；与 RC7.2 存储矩阵逐行一致。RED 14-vs-15 裁定：机器可读记录（RC7.1 原始 + RC7.2 RED 复跑）一致为 15，叙述漏计 M13（同为 FileNotFoundError 类）——报告性少计，数据无分歧。新增 7 项真实执行路径语义测试（异常→HARNESS_ERROR 永不计 KILLED 等）。

## F. Q3O CPU Processor 回归（B04）

固定 transformers 4.57.6 实测边界矩阵：legacy 路径对一切 >30 s 输入截断为 3000 帧/390 占位符（RC7.1 缺陷逐位复现，355 s 输入 3000/390/30.0 s 与 RC7.2 wsb_112_r1 记录一致）；corrected 路径保留全长（35500/4615/355.0 s）；hop 边界、空输入（双侧 fail-closed）、48 kHz 误传（静默重解释，已披露）、多音频输入、上下文探针（~2500 s 才触及 32768）。源码级根因：`WhisperFeatureExtractor.__init__` 无视 config 的 `n_samples=4800000`（死字段）且 `chunk_length` 缺省 30 s；processor 的 `padding=True` 注释具有误导性。最小复现器（CPU、无歌词、无权重下载）全 6 项断言通过；上游 issue 草案 PREPARED_NOT_SUBMITTED。

## G. 全新工作区评估器（B05）

干净检出 @`2f0b0b9`；bundle 复制（排除旧 venv）`verify_release`/`verify_assets` PASS；模型哈希 22/22（Qwen3-Omni）+10/10（Qwen3-ASR）。四个全新 venv 从冻结清单安装：metrics/eval/key 与历史 **0 行差异**，per-asr 仅 pip/uv 名称规范化差异；vllm 0.19.1+rocm724 从固定源码树构建为真实 wheel（消除历史环境对 /tmp 可编辑安装的依赖）。11 个非 pypi AMD/ROCm wheel 按固定安装的 RECORD 逐文件 sha256+size 验证重构（下载通道被出口策略阻断，已全量披露）。688 项 CPU 测试电池全绿；`rc73_eval_profile.py` 提供 q3o-legacy / q3o-corrected 显式选择（不同臂身份、不同输出根、身份绑定恢复）。

## H. 物理五指标试点（B06，8 prompts × 2 候选预注册名册）

- PER：64 ASR 槽位，10/16 候选逐位一致，6/16 小差（批组成敏感 + 单 repeat 波动——均为 RC7.2 已记录机制）；官方 best-of-2 选择 8/8 零翻转。
- SongBench / MuLan / AllMusicCaps：**24/24 回执与历史字节一致**。
- Q3O corrected：**8/8 分数一致且 8/8 原始判分对象字节一致**（token 级复现；全新臂身份 `ed29a97e`）。
- 资源：Q3O 34 GPU 层 + CPU-resident MoE（42.3 GiB CUDA + 16.8 GiB meta），每曲峰值 43–45 GiB，均值 115.3 s/曲；ASR 引擎加载 48 s。

## I. Q3O 物理回归（B07，12 曲配对名册）

Q0（历史 legacy）/Q1（历史 corrected）/Q2（全新 corrected）：**12/12 分数一致、12/12 input_ids 身份一致、12/12 生成 token 流一致**（配对均差 0.0）。名册含降分例（071_r1 5.0→3.0、014_r0 2.6→1.6）、假无人声例（035_r1）、近极限例（119_r1 348 s）、不变例（191_r0）、355 s 例（112_r1）。合成后期音频诊断（60 s：前 30 s 近静音、30–60 s 880 Hz 音）：legacy 答复声音止于 ~00:30，corrected 答复连续音至 ~00:59——30 秒后信息仅在 corrected 路径到达模型。

## J. PER 根因（B08）

冻结矩阵（X1 批 1 / X2 精确官方 8 曲窗口 / X3 A0 音频）在全新工作区执行：
- X1 与 RC7.2 b1 **七项全部四位小数一致**（含确定性标记 145_r1 1.7349）；
- X3 与 RC7.2 A0 单元逐一一致（088 0.9865、120_r0 0.0216、145 0.0247）；
- X2 复现官方批上下文的全部空转写异常（145 的 1.7411 vs 1.7349 微差已披露为引擎全局状态效应）。
机制裁定：**音频级吸引子**（085_r1、120_r1，任意批次/任意战役音频皆空）；**音频级 B3 特异**（120_r0、088——A0 同种子恢复）；**批上下文敏感**（089_r0、121_r1——官方 8 曲窗口内空、批 1 近完美）；环境差异被排除（全新环境逐位复现）；scorer/parser 缺陷被排除。新观察：批 1 下首 repeat 空、2–4 恢复（token [4,270,270,270]）。GEMV 因果链（B08.3）按范围规则未执行，G30 保持 NOT_ESTABLISHED。正式 PER 8.702155% 不变。

## K. 取消/恢复（B09）

- 根因：rc71 驱动 SIGINT=优雅排空（飞行中请求跑完）；gpu_lifecycle 600 s 排空期限后 SIGKILL 驱动（历史 -9 的由来）；定制 `/v1/audio/generations` 端点不在 srt `/abort_request` 覆盖内 → 诚实取消边界为客户端侧。**POSIX 发现：后台异步作业继承 SIGINT=SIG_IGN（评估器进程无视 SIGINT；SIGTERM 4 s 生效）**。
- 新版本化驱动 `rc73_campaign_driver_active_cancel.py`（合成歌词名册）：SIGINT 于飞行中请求 → 套接字强关 → journal `interrupted(active-cancel)`（abort after 6.0 s）→ 无回执（槽位可恢复）→ 秒级退出；恢复：完成曲复用 1、中断槽 quarantine(partial) 后重生成、4/4 完成、零重复零丢失 → **ACTIVE_CANCELLATION_PASS + UNFINISHED_SLOT_RESUME_PASS**。
- 评估器（Q3O rescore）：SIGTERM 4 s 退出、1 有效回执 + 3 未完成、恢复 identity-bound（复用 1 新评 3）、篡改身份回执被拒并重评（92 s，贪心解码同分）。

## L. 性能对账（B02.5）

分母语义确立：RC7.1 campaign wall 26.26 h（排除服务器启动，含 1.75 h 批内间隙）vs RC5.1 请求占用和 30.38 h（RC5.1 自述含会话间加载间隙）。历史 **+15.7% 为混合分母比较**（已裁定不得作为同分母口径发布）；同口径（请求占用）为 **+23.93%**；RC5.1 真实 campaign-wall 口径不可算（间隙总量未留存），下界 +15.7%。VAE 78.37 s→3.04 s（-96.1%）；RTF 每候选均值 1.0074/聚合 1.0256；自然完成子集另计。

## M. 门控台账（B10）

`scripts/rc73_gate_ledger.py`（57 门全部由证据导出，零硬编码 PASS；历史 rc72 生成器与报告原样保留）。当前汇总：**38 PASS / 3 PASS_WITH_FINDINGS / 2 PARTIAL / 1 BLOCKED_EXTERNAL / 3 NOT_ESTABLISHED / 7 NOT_RUN / 1 NOT_APPLICABLE / 1 FAIL(G46) / 1 PENDING(G56 最终头) / G57=CONDITIONAL_READY**。21/21 负控制证明：缺失、损坏、篡改、陈旧、自声明证据一律无法产生 PASS；G57 在 G46 FAIL 下永不出 READY，任一强制 FAIL 直接 BLOCKED。

## N. 安全与许可（G49/G50）

新鲜 HEAD key-scan 干净（CI 绿、fail-closed 探测器未改）；授权主机上的 ground-truth 层报告**历史** `reports/w7900_rc7_2/FINAL_REPORT_ZH.md` 存在一处文本窗口（自 1cf5837 起；CI 无授权数据时该层自动关闭——1cf5837 远端 CI 绿与此不矛盾）。五个历史受限内容 blob 仍可达：权利处置保持开放。无 force-push、无历史改写。新证据全部为合成内容（B04/B07 诊断、B09 新作歌词）。

## O. 上游贡献（B11.1）

全部 **PREPARED_NOT_SUBMITTED**：B04 处理器最小复现器 + 评估器 issue 草案（含精确版本、期望 vs 实际、无歌词无 GPU）；RC7.2 的 SGLang/MIOpen/评估器包原样保留。未提交原因：外部提交需所有者授权。不将 MIOpen FAST 表述为普适优势；不以聚合点估计声称统计非劣性。

## P. 独立复现

本机即原始 W7900 主机（GPU 唯一 ID 逐字匹配 RC7.2 记录）——B05/B06 属**同主机**开发者复现。第二主机（G47）与独立人类（G48）未运行：外部任务包已备（RC7.2 reproduction 包 + B04 复现器）。不同 GPU UUID 本身也不构成独立人验证——已如实区分。

## Q. 剩余阻塞项

技术：G46 时长控制 FAIL（范围明确除外）。硬件/外部：G21/G23/G32（无授权 CUDA 主机）。独立：G47/G48。权利：G49/G50（五个 blob + 一处历史报告窗口的所有者处置）。授权：G53–G55（作者/AMD 验收与发布批准）。CI：G56 最终头 PR 检查需推送后核验。范围决策：发布须所有者正式批准"排除可靠时长控制"的开发者参考范围。

## R. 开发者复现命令

```bash
# 1) 冻结证据全量验证（只读）
git show 1cf5837fdc37742e34bd3288a1b8ac7515cfc43d:reports/w7900_rc7_2/00_FROZEN_EVIDENCE_MANIFEST.json > manifest.json
python3 scripts/rc73_verify_frozen_v2.py manifest.json          # 期望 PASS 83,390/83,390

# 2) 全新评估器工作区（B05 快速开始，详见 B05_DEVELOPER_QUICKSTART.md）
git clone --branch mission/rc73-b-w7900-physical-closure https://github.com/AIwork4me/YuE2-ROCm-Research.git
rsync -a --exclude=.venvs <wsb_metrics>/ $FW/evaluator/
# 四个 venv 按冻结清单安装；非 pypi wheel 重构或 AMD 索引直装

# 3) 五指标评估（显式臂选择——不再静默 legacy）
python3 scripts/rc73_eval_profile.py --profile all-corrected \
    --repo $FW/repo --evaluator-root $FW/evaluator \
    --per-venv $FW/venvs/per-asr/bin/python --campaign <dir> --out <out> --exec
python3 scripts/rc73_eval_profile.py --profile all-legacy ...   # RC7.1 数值复现

# 4) Q3O 处理器边界/复现（CPU，无 GPU 无歌词）
MODEL_PATH=<固定快照> python reports/w7900_rc7_3_b/B04_UPSTREAM_MINIMAL_REPRODUCER.py

# 5) 取消/恢复（生成，合成歌词名册）
python3 scripts/rc73_campaign_driver_active_cancel.py --runs <dir> --run-id <id> \
    --generation-identity <identity.json> --manifest <synthetic_manifest.jsonl>
#   SIGINT → 活动取消；同命令重跑 → 恢复（评估器：SIGTERM 中断，身份绑定恢复）

# 6) 发布门控台账（证据导出 + CI 回执）
python3 scripts/rc73_gate_ledger.py --ci-receipt reports/w7900_rc7_3_b/B10_CI_RECEIPT.json

# 7) 变异保障全量重验证（隔离副本）
python3 scripts/rc72_mutation_harness.py --campaign <campaign> --eval <eval> \
    --trusted-root <trusted_root.json> --workdir <workdir> --out <out.json>
```

## S. 最终资源状态

- GPU：零 KFD 进程、VRAM 回基线 26.7 MB、BDF 锁已释放（最后持有者于 05:37:34Z 释放；其后各评估器进程均正常退出）。
- 本任务无遗留服务器、无残留 GPU 内存、无后台作业、无未释放锁；未终止任何无关进程。
- 大型工件均位于 /data/yue2/rc73/（保护根之外）；/tmp 足量。

## T. 发布建议

**支持**（同主机开发者参考范围）：冻结完整性、原始证据审计、突变保障、Q3O 处理器正确性与修正臂物理可复现性（token 级）、全新工作区安装与五指标物理试点、PER 机制闭环、活动取消/未完成槽恢复、证据导出门控、源固定复现命令。
**不支持**：可靠时长控制（G46 FAIL，范围除外）；官方 CUDA Q3O/PER 等价；完整统计非劣性（试点 CI 失败维持原判）；第二主机/独立人类复现；作者/AMD 验收与发布批准（全部 PREPARED_NOT_SUBMITTED）；对历史 RC7.2 数值的任何改动（本任务零改动，实验后全量复验为证）。
**发布条件**：所有者正式批准排除时长控制的范围 + G49/G50 权利处置；在此之前保持 CONDITIONAL。
