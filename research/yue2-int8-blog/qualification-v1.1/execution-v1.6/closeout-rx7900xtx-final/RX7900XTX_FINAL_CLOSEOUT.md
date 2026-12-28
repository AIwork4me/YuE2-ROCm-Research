# RX7900XTX_FINAL_CLOSEOUT — YuE2 INT8 1.6 最后一次收尾

> **联合评测更新**　[RX 7900 XTX 生成与 8060S 评分的五项结果](../blog-review/README.md)已覆盖 384 个候选和 192 个选优。下文的四项范围与 Q3O 取消状态仅指 RX 单机任务。
> The [joint review](../blog-review/README.md) adds Windows-native R3 Q3O scores. The original RX-only acceptance decisions below remain unchanged.
> Historical audit findings below refer to the checked snapshot. [Current verification](../blog-review/RX_NUMERIC_VERIFICATION.json) covers the rebuilt numeric release. The receipt for the main tree is [here](../rx7900xtx-blog-final/REMOTE_VERIFICATION.json).

> 执行时间：2026-12-28（Asia/Shanghai）·仓库：`AIwork4me/YuE2-ROCm-Research` · PR #58 · 本轮新增 GPU 实验：**0 GPU-hours**。
> 本报告所有数字均由本轮在隔离副本上重新读取原始账本并独立复算；历史审阅值仅作对照。差异保留实测值并追溯来源。

## 0. 一屏结论（先回答四个问题）

1. **现在能否正式释放 RX 7900 XTX？**
   - **作为实验资源：可以释放。** 本轮没有运行任何 GPU、模型加载、音频生成、ASR、VAE、F07 采样、B3、BF16 或 Q3O；收尾所需的验证已全部在 CPU 完成，没有必须继续占用 RX 7900 XTX 的待办（资源状态见 §8）。
   - **作为对外正式发布/验收：不可以。** 远端冻结树、Git 历史仍有未清理的原文/ token 序列/文本摘要暴露；远端验证回执仍为 `PENDING_PUBLIC_TREE_CHECK`；PR #58 仍是 open draft、无审阅；作者确认与 AMD 编辑审核未完成；科学门本身也并非全 PASS。**正式发布 = BLOCKED。**

2. **是否还有任何必须使用 GPU 才能解决的问题？**
   - **本轮收尾范围内：没有。** 全部必需复算、取证、CI 根因、公开审计、脱敏账本和资源检查都能且已经在 CPU 完成；没有任何未决的收尾问题会因为再跑一次 GPU 而改变答案。
   - 如果未来要改变科学结论（例如重新定义 H128 舍入参考、重做 VAE 数值/全量质量、完成 Q3O 或全五指标 WildSongBench），那属于**新的、需另行批准的研究**，不是本 closeout 的待办，也不在本轮 0 GPU-hour 预算内。

3. **哪些技术结论已经可以用于 AMD 官方 Blog？**（完整英文表述与证据见 §6）
   - 在单台 RX 7900 XTX 24 GB / gfx1100、ROCm 10.1.0、PyTorch 2.14.0+rocm10.1.0 上，384 个正式候选的离线累计音频约 **24.09 h**、逐请求累计墙钟约 **22.60 h**、加权 **RTF 0.9382**；**308/384（80.2%）** 逐首 RTF < 1，P50 0.9109、P95 1.1062。**这是离线整曲生成，不是流式首音，也不是每首均快于实时。**
   - 固定预算 F07：1024 token **1.1632× [1.1305, 1.1807]**、2048 **1.1817× [1.1608, 1.2225]**、4096 **1.2006× [1.1259, 1.3238]**；自然长度 **1.0784× [0.9403, 1.1999]（跨 1，未证明明确提速）**；总体分层 **1.1164× [1.0190, 1.1967]**。比较对象仅为 **R_legacy（原始 Python 激活量化） vs B0（HIP 融合量化）**，两者都是 INT8；不能据此计算 INT8 相对 BF16 的收益。
   - 自然长度**事后探索性**加权 RTF：R 1.03678、B 0.93468、R/B **1.10924 [1.05457, 1.15445]**（12 个 prompt 簇 × 2 对，20,000 次簇 Bootstrap）。必须同时写明：生成时长是两条推理路径的结果，归一化不能恢复“相同工作量”；单臂区间也是探索性；主结论仍是预注册的总耗时比区间跨 1。
   - 固定轨迹 AR replay：8/8 有效、48,888 个计时步，R 1,018.76 s → B 840.90 s，**1.2115×**，耗时下降约 **17.46%**。
   - 独立插桩子阶段：激活量化 step 均值 11.8036 → 1.7732 ms，**约 6.66×**（四位小数 6.6567×）；INT8 GEMV 5.9591 → 5.8019 ms，**1.0271×**。这是独立插桩 pass 的子阶段，不是端到端，也不能把阶段倍数相乘。
   - VAE：48 个真实 latent 的逐样本稳态中位数之和 1,644.677 → 112.619 s，**14.60×**（同一 Legacy VAE FP32 实现、固定 latent 稳态）；51/51 数值阈值通过（最差 max_abs 1.908e-4，最低 SNR 109.11 dB），但 **PCM24 逐位相同 0/51**，原生 PER 选优 **1/24 翻转**，fallback 6/24；VAE_NUMERICAL_QUALIFICATION=**NOT_CLEAN**，不能写“无损/质量不劣”。
   - 四个指标的全量与选优 192（原生 PER 选优；选优指标就是 PER，不是另外三项）：见 §4 表。Q3O 在 RX 7900 XTX 为 **0/384**、`CANCELLED_BY_USER`；**不是五指标 WildSongBench**。
   - gfx1100 目标 GEMV kernel 静态反汇编 **16 条 `v_dot4_i32_i8`**、0 条 WMMA；只是静态计数，不是动态每步执行次数。
   - HIP Graph：预热排除后 **18 个请求、42,547 次 AR 回放、1,152 次 NAR replay、0 次 eager fallback**；另有 35 次 eager decode step（首样本/尾部正常路径，不是回退）。
   - B0 仍是生产；B1 实际执行且与 R_exact 逐步位相同，但对 R_oracle 不通过；B2 对 R_oracle 精确但对 R_exact/forced replay 不通过、未采用。**没有 INT8 数值全通过结论。**
   - F05：`OMP_NUM_THREADS` 单因素使 E1（59.0211%）复现为 D（51.2476%），holdout8 8/8；inner batch 2/4/8 改变 7/8 focus slots，但 batch 8 **不能**复现历史 W7900D H（0/8）；跨平台历史原因 UNPROVEN。
   - F06：12 个异常 = 8 个确定性重复循环 + 4 个空输出（非静音）；evaluator defect=false，冻结协议下无需重跑。

4. **哪些事项仍然阻塞正式公开发布？**
   - **冻结远端整树（5bcc5adb）严格脱敏 FAIL。** 旧 guard 通过（0），但本轮严格扫描发现：`texts` 原始 ASR 文本数组 336 个/1,344 个字符串（约 1.57 MB）；18 个 `worker_result.json` 的 `top_rows` 含 162,323 条、约 97.4 万个 token ID；14 个 CSV 含 343,770 个 token-ID 单元；`strict_top1_R_B0.npz` 含 2×9,435 个 top-1 token；另有 prompt title/heading、`VLLM_ROCM_BUILD.md` 中的 transcript 摘录、`per_parity_study_cpu.json` 中 6 段完整文本、Q3O manifest 中 768 个绝对路径单元，以及 `prompt_sha256` 878、`lyrics_private_sha256` 151、`style_private_sha256` 151、`text_sha256` 1,213、`private_record_sha256` 9,216 等文本派生摘要。详见 §2.3 与本目录 `audit/RESIDUAL_LEAK_INVENTORY.json`。
   - **Git 历史不可由新树清除。** d8dde012、38b054d0、021dc201、ff65263d、452b5c3 及其祖先仍包含原始文本/证据；PR #58 的净 diff（约 175 MB）包含 2,410+ 行（抽样 300 个长模式）命中的删除敏感行；**不要把 PR diff 作为公开附件**。
   - **远端回执/清单/PR 文本不同步。** `REMOTE_VERIFICATION.json` 在 5bcc5adb 仍是 `PENDING_PUBLIC_TREE_CHECK`；`PUBLICATION_MANIFEST.json` 的 `commit_sha/head_sha_at_manifest` 仍指 f3e53b9；PR #58 body 仍写 ff65263d/021dc20/1,387；PR 仍是 draft、0 review、0 comment。
   - **作者/AMD 决策未完成。** H128 双重舍入 vs 单次 RNE 规范、B0 披露口径、贡献分工待王翼确认（§7）；AMD editorial review 未通过（`AMD_EDITORIAL_REVIEW_READY=NO`）。
   - **科学验收门本身不是全 PASS。** `INT8_ACTIVATION_NUMERICS=FAIL_UNRESOLVED_REFERENCE_INCONSISTENCY`、`INT8_NUMERICAL_QUALIFICATION=NO_GO`、`VAE_NUMERICAL_QUALIFICATION=NOT_CLEAN`、`VAE_WINNER_STABILITY=NOT_CLEAN`、`VAE_REPEATABILITY=PASS_WITH_DEVIATION`、`FULL_FIVE_METRIC_WSB=NOT_COMPLETED`；`BLOG_CLAIMS.md` 尚无自然长度加权 RTF 的 claim 行。
   - **交付资料已提交 GitHub 供审阅。** 按用户 2026-12-28 的指示，closeout 目录通过 GitHub API 以快进方式提交到 PR #58 分支（`5bcc5adb → 1e567f30 → 7945b056 → fba25347`，随后文档同步提交）；未强推、未合并、未重写历史、未删除远端内容，也未提交仓库外的本地风险笔记。`#59` 是 8060S 的独立任务（只读状态：open，checkpoint，Q3O 0/384，平台阻塞），不阻塞也不参与 RX 7900 XTX 资源释放。

### 状态总表

| 范围 | 状态 | 依据/说明 |
|---|---|---|
| GPU 实验（冻结） | **PASS** | 0 新 GPU-hours；v1.6 已冻结数据完整；科学门结果保持 NO_GO/NOT_CLEAN，不因本轮改写 |
| 本地复算 | **PASS** | 350 项校验 + 9 个合成测试；干净目录 exit 0；见 `receipts/local_verification.json` |
| 新脱敏数值证据包 | **PASS** | 19 个数据文件、4.0 MB；MANIFEST 校验通过；严格扫描 0 findings |
| 冻结远端整树 5bcc5adb | **FAIL** | 旧 guard 0，但严格扫描发现 §2.3 所列原文/序列/摘要 |
| 历史暴露 | **BLOCKED** | 历史提交与 PR diff 含原始敏感内容；需治理/清理决定与授权 |
| GitHub 交付（closeout 目录） | **PASS** | PR #58 分支新增 closeout 目录（内容提交 `1e567f30` / 回执 `7945b056` / 验证刷新 `fba25347`，随后文档同步提交）；冻结 E 树未改；仅提交脱敏包与脚本/报告 |
| 远端 CI | **PASS** | closeout head 的 2 workflows × {push, pull_request} = 4/4 success（run 52209712781 / 52209712795 / 52209726782 / 52209726816，attempt 1）；5bcc5adb 原 4/4 success 亦保持 |
| 远端验证回执 | **PENDING** | 树内回执仍 PENDING；本地干净重建验证 PASS，但未推送/未重生成回执 |
| 联合 Blog 起草 | **PASS** | 英文表述、限定、证据路径与复算命令已起草（§6）；未发送，待作者/AMD 审核 |
| 王翼确认 | **PENDING** | 5 组问题已起草（§7），未发送 |
| 正式公开发布 | **BLOCKED** | 上述脱敏、历史、回执、PR 状态与作者/AMD 审核未关闭 |
| 资源释放 | **PASS** | 队列 pending=0/running=0；无 GPU worker；见 §8 |

## 1. 冻结边界、仓库身份与版本链

- **隔离方式**：原始工作区 `/home/rocm/yue2-int8-blog-1.4/repo` 保持只读（HEAD `ff65263d`，0 个 tracked 修改）；未在其上写入或切分支。本轮用 GitHub API 的 tarball 与本地仓库对象在 `/home/rocm/closeout/repo` 重建了**字节级一致**的 `f3e53b9` 与 `5bcc5adb` 两个提交（tree SHA 分别等于 GitHub 返回的 `70cb04cd…` 与 `b98e2d4f…`，重建 commit SHA 与远端完全一致），并在隔离 clone 中工作。原工作区、原始账本、原始分支均未改。
- **远端基线**：PR #58 head = `5bcc5adb363faf54c7cb07c8129e454820169535`；base = `452b5c3ce5d098576ff98f460c84f54272be03f5`（PR #57 head）；历史审阅基线 = `ff65263d7e70bc29c63c59181a0d2020bc87a3ed`。截至 2026-12-28T01:08Z 复核，远端 head/检查未变化。
- **本地 closeout 基线**：`validation/yue2-int8-v16-blog-final` 远端 head 与本地重建 `5bcc5adb` 一致；本报告与脱敏数值包作为**新增 closeout 目录**提交在隔离分支，未回写旧快照、未改冻结 v1.6 证据文件（E 树）。

### 1.1 四个历史提交的账本/清单/回执核对

| commit | 正式候选账本 `candidate_scores_B.csv` 等 | MANIFEST | 回执 | 本轮结论 |
|---|---|---|---|---|
| `d8dde012` | **缺失**（仅 RTF_FULL_384 / winner_changes / FINAL_ACCEPTANCE / F07 RAW+CI 等） | 缺失 | 缺失 | 旧快照不完整，不能作为正式数据出处 |
| `38b054d0` | 已加入（candidate_scores_B 等） | 1,376 条；**23 条摘要不符**；0 缺失/重复/LFS | 缺失 | WIP 中间态，不能作回执依据 |
| `021dc201` | 存在（sha256 与后续不变；candidate_scores_B = `58b7a00c…`） | **1,387 条全部通过**；manifest sha `7f88e8f0…` | 缺失 | 清单本身已可逐文件复验，但无回执 |
| `ff65263d` | 存在（同上） | 1,387 条全部通过（sha 同上） | `REMOTE_VERIFICATION.json`：verdict PASS、`expected_sha=021dc20`、manifest_sha256=`7f88e8f0…`、0 missing/mismatch/dup、无 LFS 指针 | 仅证明 021dc20 树；**旧快照不等于当前 5bcc5adb** |
| `f3e53b9` | 存在（同上；公开数值投影） | 1,395 条；新 manifest | 回执被重置为 `PENDING_PUBLIC_TREE_CHECK` | 公开导出锚点 |
| `5bcc5adb` | 存在（同上） | 1,395 条全部通过；manifest sha `ba2aa948…`（本条已实测 1,395/1,395） | 仍 `PENDING_PUBLIC_TREE_CHECK` | 远端当前 head；严格脱敏仍 FAIL |

- **本轮实际读取复验**（不是引用旧回执）：`021dc201` 与 `ff65263d` 的 1,387 条逐文件 SHA-256 全部通过；0 缺失、0 重复路径、0 摘要不符、0 个 Git-LFS 指针；manifest 自身 sha256 = `7f88e8f0…`，与回执字段一致；`38b054d0` 的 1,376 条中 1,353 通过、23 摘要不符（无回执）；`d8dde012` 无 manifest。
- **当前 5bcc5adb 清单**：1,395 条全部通过（0 missing/mismatch/bad path/extra；0 LFS）；`MANIFEST_SHA256.txt` sha256 = `ba2aa94863b03671e305a9f88ef266686bd1b2afed85f48c400ed46957c28ad3`；`PUBLICATION_MANIFEST.json` 一致。
- **正式账本 `candidate_scores_B.csv`**：384 行、25 列；sha256 `58b7a00cb9413dc5584d7304a1e4810274475bb4bfc88354e4ff7f458d72f551`，自 38b054d0 起未变；本轮用它重建了 192 选优与全部评价汇总。`selected_192_B.csv` sha256 `4a45a029…`。

### 1.2 硬件、模型与执行身份（逐批确认，排除 W7900/W7900D/gfx1151）

| 项目 | 实测/核对值 |
|---|---|
| GPU | **AMD Radeon RX 7900 XTX**，gfx1100，48 CU，总显存 **25,728,102,400 B（23.96 GiB）** |
| 主机/运行时 | Windows 11 Pro + WSL2 Ubuntu 24.04.3；ROCm 10.1.0；PyTorch 2.14.0+rocm10.1.0；HIP 7.16.26385；驱动 32.0.32029.2010 |
| 模型 | base `m-a-p/YuE2-3B` rev `8f24312f…`，model.safetensors sha `1d55c42c…`；INT8 delta repo `yiakwy-xpu-team/YuE2-3B-INT8-H128` rev `039ec60a…`，ar_int8.safetensors sha `20a95c25…`；VAE Legacy rev `b54118f0…`，sha `b6d28362…` |
| B0 扩展 | `yue2_int8_block_gemv_12c4e7fc6b19df56`；kernel `gemv_int8_block_kernel` + `quantize_act_h128_kernel`；device code sha `62b4d39c…` |
| 384 候选 | campaign `YUE2-INT8-1.4-RX7900XTX-WSL2-B`；384/384 `status=success`、`attempts_used=1`、48 kHz；runtime identity 唯一；无 W7900D 行混入 |
| F07 v1.6 | campaign `YUE2-INT8-1.6-F07-PERF-RB`；152 行、76 对；38 个独立 session，38/38 identity validation PASS；每行 device 均为 RX 7900 XTX/gfx1100/25,728,102,400 B |
| 排除 | 旧 reports/PHASE6 的 `runs/wsb_full`、W7900/W7900D、gfx1151 数据均未参与本报告任何数；`winner_v13_w7900d` 仅作为继承列保留在冻结账本，未被本轮复算/使用 |

注意：Windows WDDM 下部分候选的 `torch` reserved/committed 超过 24 GiB（有 shared/committed 回填）；**24 GB 是显卡规格，不是“纯 24 GB 驻留”**。

## 2. P0 — 公开证据与 CI

### 2.1 CI 根因（按 workflow/run/attempt/job/step 定位）

- 检查的 workflow（`.github/workflows/ci.yml` 的 `cpu-tests/cpu`；`yue2-int8-blog-cpu.yml` 的 `yue2-int8-blog-cpu/verify`）均在 `pull_request` 与 `push`（`validation/**`）触发；`actions/checkout@v4` 使用默认 ref：**pull_request 检出的 refs/pull/58/merge 合并树；push 检出分支 head**。
- **历史候选 ff65263d**（4 个失败 check，attempt 均为 1）：
  - `yue2-int8-blog-cpu / verify`：run `52177031147`（pull_request，job `161345393401`）与 run `52177024289`（push，job `161345372116`）；失败步骤均为 **#5 Public evidence guard**；pull_request 实际检出的合并提交 `07fad52`（Merge ff65263d into 452b5c3）。
  - `cpu-tests / cpu`：run `52177031154`（pull_request，job `161345393397`）与 run `52177024367`（push，job `161345372814`）；失败步骤均为 **#5 Block text-bearing WildSongBench evidence**；pull_request 检出同一合并树 `07fad52`。
  - 四个失败的根因**相同且唯一**：`scripts/public_evidence_guard.py` 在候选树报 **23,153** 条 blocked structured evidence findings（日志仅含路径/字段名，如 `lyrics`，不含字段值）；后续步骤被 skipped。
- **PR #57/实际基线 452b5c3**（4 个失败 check）：run `52049544996`（cpu-tests push，job `160937073420`）、`52049544980`（verify push，job `160937073204`）、`52049549756`（cpu-tests pull_request，job `160937087988`）、`52049549748`（verify pull_request，job `160937087915`）；同样失败在第 5 步 guard，日志报 **11,059** 条 findings。两个旧 run 的日志归档 API 返回连接错误，但 job/step 与失败计数可从 API 读取；其余日志已保存本地受限目录。
- **当前 5bcc5adb**（4/4 success）：run `52190748119`（cpu push，job `161389630384`）、`52190759002`（cpu pull_request，job `161389664496`，合并树 `2de5c4f`）、`52190748093`（verify push，job `161389630512`）、`52190759050`（verify pull_request，job `161389664807`，合并树 `2de5c4f`）；attempt 均为 1。两个 workflow 的 guard、16 个公共证据测试、3 个 package 测试、62-request verify 等全部成功。
- 结论：**旧 #58 候选失败不是多个独立原因；当前远端 CI 已真实变绿（4/4）**。但 CI 只证明旧 guard 覆盖范围通过，不代表严格脱敏通过（见 §2.3）。

### 2.2 同一检查器的历史计数、范围变化与 12,094 净增归因

在隔离 worktree 对三棵树运行**同一版本检查器**（旧版 `452b5c3` 的 guard；新版 `5bcc5adb` 的 guard）：

| 树 | 旧 guard findings | 新 guard findings | 备注 |
|---|---:|---:|---|
| 452b5c3（#58 基线/PR57 head） | **11,059** | 17,301 | 旧字段 `text/raw_text/raw_chunks/lyrics/target` |
| ff65263d（#58 候选、审阅基线） | **23,153** | 35,688（35,659 字段 + 29 NPZ token 数组） | 净增 **12,094** |
| 5bcc5adb（当前远端 head） | **0** | **0** | 旧/新 guard 均为 0 |

- 旧审阅 `23,153 − 11,059 = 12,094` 已复现；基线 findings 在候选中全部仍在（0 消失），12,094 全部来自 v1.6 新增文件。
- **9,216 次**：三份 v1.6 ASR 重复文件（`asr_repeats_B.jsonl`、`asr_repeats_native_B.jsonl`、`native_v15/asr_repeats_B.jsonl`）各 1,536 条记录 × `text`/`raw_text` 两个字段 = 3 × 1,536 × 2。
- **剩余 2,878 次**（按字段/文件实测归因，不是笼统计入 token 字段）：
  - `text` +1,667：`analysis/f05/native_raw_gen.jsonl` 1,536 + 其余 10 个文件 131（f06 实验 3×32=96、batch_validation 12、supp_per_v0 8、reference_v15_supp 8、diag_d1 4、f04 prereg 1、probe_retry.jsonl 1、probe_retry_compare 1）。
  - `raw_chunks` +888：33 个文件 = 2×200 + 13×32 + 18×4。
  - `style_target` +192：2 个聚合文件各 48 + 96 个 receipt 各 1。
  - `lyrics` +75：25 个请求 × 3 个文件（plan/request/request_payload）。
  - `target` +56：fallback_v0_records 48 + records_v0 8。
  - 合计 1,667 + 888 + 192 + 75 + 56 = **2,878**；9,216 + 2,878 = **12,094**。
- 新 guard 规则变化导致的不可比部分（同树同范围下）：基线 11,059→17,301（+6,242）；候选 23,153→35,688（+12,535 = 12,506 个新字段命中 + 29 个 NPZ token 成员）。新增字段命中包括 `llm_token_ids`（基线 4,608/候选 9,216）、`token_ids`（1,549/3,098）、`prefix`（25/50）、`abc_ids`（25/50）、`fallback_*` 与 `loop_block_*` 等；NPZ 仅在候选被识别出 29 个 token 数组。

### 2.3 严格扫描发现：当前远端树仍不满足任务的公开脱敏要求

旧 guard 只扫 tracked JSON/JSONL/gzip JSONL 的固定字段名与 NPZ 成员名前缀；它**不扫 CSV 主体、不扫任意嵌套字段名、不扫长字符串列表、不扫 `top_rows` 内的 token ID、不扫 prompt/lyrics 摘要**。本轮用更严格规则扫描 5bcc5adb 完整树（3,419 个 tracked 文件）后，发现并复核：

| 类别 | 实测 | 位置示例（相对仓库） |
|---|---|---|
| 原始 ASR 文本数组 `texts` | **336 个数组 / 1,344 个字符串 / 1,572,916 字符** | `research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final/analysis/f04_vae_v16/V16_F04_QUALITY_ANALYSIS.json`（192/768 字符串）、`…/reference_v1_arms.json`（144/576） |
| `top_rows` 中 token ID | **18 个 worker_result.json，162,323 条，约 973,938 个 token ID**（`top1` + `top5_ids`） | `execution-v1.6/.../analysis/f01_v16/forced_replay/B1_audit/worker_result.json`、`f02_v16/indep/**`、`repeat/**`、`f03_v16/forced_replay/**`、`f04/forced_replay/**` 及 v1.5 对应副本 |
| CSV 的 token-ID 列 | **14 个 CSV，343,770 个单元**（`ref_top1/cand_top1/toprows_*` 等） | `analysis/f02_v16/compare_{R_B0,R_B1,Rold_B0,Rold_B1,B0_B1}.csv`、`indep/**/compare_R_B1.csv`、`repeat/compare_*.csv`、`f03_v16/B2_REPLAY_VS_REXACT.csv`、`f05_v16/tables/stageB/E_first_divergence*.csv` |
| NPZ top-1 token 数组 | `strict_top1_R_B0.npz`：`sr`、`sb` 各 9,435 个 int32 token ID | `execution-v1.6/.../analysis/f02_v16/diag_step27/strict_top1_R_B0.npz` |
| prompt 标题/heading | `selected_prompts_24.csv` 24 个标题（247 字符）；`PREREGISTRATION_V16_F04.json` 25 个 heading（319 字符） | 同目录 f04_vae_v16 |
| 文档/独立 JSON 原文 | `VLLM_ROCM_BUILD.md` transcript 摘录 1 处；`evidence/gfx1100/per_parity_study_cpu.json` 6 段完整文本 4,105 字符 | 根证据与 v1.5 报告 |
| 私有绝对路径 | `Q3O_AUDIO_TRANSFER_MANIFEST.csv`：`flac_path` 384 + `q3o_audio_path` 384 = 768 个路径单元 | v1.5 目录 |
| 短文本可查摘要 | `prompt_sha256` **878**（11 文件）、`lyrics_private_sha256` **151**（151 文件）、`style_private_sha256` **151**（151 文件）、`style_target_private_sha256` **192**（98 文件）、`audio_path_private_sha256` **294**（7 文件） | f02 状态/请求、f04 质量、f07 slot_plan/raw/catalog、formal_requests 等 |
| 其他文本/序列摘要（单向，仍建议评估） | `text_sha256` 1,213；`text_private_sha256` 3,324；`token_ids_private_sha256` 3,098；`private_record_sha256` 9,216；`raw_chunks_private_sha256` 988；`continuation_token_sha256` 788；`prompt_token_sha256` 500；`abc_tokens_sha256` 200；`semantic_tokens_sha256` 198 等 | v1.5/v1.6 ASR、f05_v16 results/summary、f06 实验等 |
| 重复副本 | 全库 ≥1 KiB 完全相同内容的组 372 个、额外副本 483 份；如 6 份 ASR 重复文件、F/native_v15 的 candidate/generation/metric 副本、v1.5/v1.6 f04 block_level.npz 等 | 见 `audit/RESIDUAL_LEAK_INVENTORY.json` |

**客观结论**：`public_evidence_guard.py` 的 0 findings 只说明旧规则覆盖范围通过；按任务要求的“移除原始转录/歌词/敏感提示词/text/raw_text/llm_token_ids/可逆序列/重复副本，且不发布可反查文本摘要”标准，**冻结远端整树 5bcc5adb 仍 FAIL**。按任务约束，本轮没有修改原始证据树、没有重写历史、没有把含敏感删除行的 PR diff 作为附件。

### 2.4 本轮交付的严格脱敏数值包（独立可复算）

- 新包位置：本目录 `public_evidence/`（不改冻结 E 树）。它只从**已公开的冻结结构化证据**读取，白名单导出 19 个数值文件（约 4.0 MB），包括 384 候选生成/评分、1,536 ASR repeats、1,536 metric 行、152 F07 行、97,776 replay 步、512 插桩步、19 Graph 请求、621 VAE timing 行、51 VAE 数值行、96 VAE quality arms、ISA/硬件身份、预期值、来源摘要；完整列表见 `README.md`。
- **按构造移除**：所有原始文本/歌词/prompt/标题、`texts`、`top_rows`、token ID 列、token 序列、文本派生摘要（含 prompt/lyrics/style/path 摘要）、私有路径、重复记录/副本。保留稳定匿名 ID（`B_pNNN_cX`、`prompt_index`、`seed`、`repeat_index`）、配对/聚类/重复测量/选优关系、音频时长、编辑计数、分母、评分与计时。
- **重复与回归测试**：`python3 scripts/build_public_ledger.py` 采用显式白名单与 `dedupe()`：精确重复按稳定键去重并计数，冲突重复 fail-closed；`tests/test_public_ledger.py` 用合成数据覆盖文本/摘要/token 剔除、嵌套长文本、重复记录、选优并列规则、Bootstrap 确定性、扫描器正反例（9 个测试）。
- **严格扫描器**：`python3 scripts/scan_strict.py public_evidence` 在 20 个文件上 **0 findings**；对冻结树运行会检出上述残余（不打印值）。
- **独立复算干净目录**：将本目录复制到空目录后运行 `python3 verify_closeout.py --receipt …`，退出码 **0**；350 项校验通过、9 个合成测试通过、包内 19 个数据文件 + MANIFEST 校验通过；见 `receipts/local_verification.json`。
- **范围声明**：这是**账本复算**，不是从音频重新评测；不读取模型/音频/私有目录，不需要 GPU。

### 2.5 暴露范围（当前树 / 历史 / PR diff / Actions 日志 / 附件）

- **当前树（5bcc5adb）**：guard 0；严格扫描 FAIL（§2.3）；新 closeout 数值包严格扫描 PASS。
- **历史提交**：`452b5c3`、`d8dde012`、`38b054d0`、`021dc201`、`ff65263d` 及其祖先仍含原始文本（历史 guard finding 分别为 11,059 / 23,153 等；Git 对象不可由新树清除）。**已脱敏的最新树不会清除历史内容。**
- **PR #58 差异**：`git diff 452b5c3..5bcc5adb` 约 175.2 MB，134,702 行删除、903,468 行新增；用 300 个长敏感模式抽样，删除行中 2,410 行命中。PR 页面/补丁会显示被删除的敏感行，**不得作为公开附件或 AMD 审阅附件**。
- **Actions 日志**：检查 12 个目标 run、68 个日志文件；guard 日志只输出文件路径、字段位置（如 `lyrics`）和计数，无字段值；对 2,311 个 ≥40 字符非摘要敏感模式匹配 0 个文件。Action artifacts 无。
- **PR 审阅/评论/附件**：PR #58 无 review、无 issue comment、无附件；PR body 只含锚点/标题等，不含原文/歌词/转录值，但 body 的版本锚点已过期（见 §0/§9）。

## 3. P1 — F07 预注册复算与自然长度归一化探索

### 3.1 预注册复算（原始 Python INT8 vs HIP 融合 INT8）

- 原始 F07 导出 152 行 = 76 个有效配对：fixed_1024 20、fixed_2048 20、fixed_4096 12、natural 24；152/152 `status=success`、`int8_enabled=true`、`quant_dispatch_proof_ok=true`。R_legacy：`mode=reference, fused=false, quant_ref=legacy, symbol=null`；B：`mode=fused, fused=true, quant_ref=exact, symbol=quantize_act_h128`；extension `12c4e7fc6b19df56`、模型/VAE/配置逐对一致，**唯一改变实现是激活量化**。
- 原始私有 ledger 交叉核对：`state-v16/f07/ledger/runs.jsonl` 152 行、38 sessions、38 warmups、152 attempts、38 identities PASS；公开导出与私有数值字段 0 差异；0 排除。
- Bootstrap：20,000 次、seed 160726（`SeedSequence(160726).spawn(18)`）；按 `prompt_index` 成簇有放回抽取，簇内保留全部 seed/pair 观测，两臂共用抽中簇；overall 按 4 个 group 分层，每组使用各自 RNG 流后相加总量；percentile 95% 线性插值。独立实现与 `V16_F07_CI.json` 完全一致。

| 组 | 配对数 | 加速比（和之比） | 95% CI | 审阅报告值 | 差异 |
|---|---:|---:|---|---|---|
| fixed_1024 | 20 | 1.163222 | [1.130547, 1.180684] | 1.1632 [1.1305, 1.1807] | 0（打印精度内） |
| fixed_2048 | 20 | 1.181736 | [1.160814, 1.222456] | 1.1817 [1.1608, 1.2225] | 0 |
| fixed_4096 | 12 | 1.200558 | [1.125876, 1.323781] | 1.2006 [1.1259, 1.3238] | 0 |
| natural（总耗时主指标） | 24 | 1.078362 | [0.940322, 1.199900] | 1.0784 [0.9403, 1.1999] | 0；**跨 1，主结论不显著** |
| overall 分层 | 76 | 1.116432 | [1.019025, 1.196721] | 1.1164 [1.0190, 1.1967] | 0 |

- 结论保持：fixed 三组与 overall 的 CI 排除 1.0；natural 主指标 CI 跨 1，不能宣称自然长度稳定提速。固定预算组存在 token/长度差异（equal-sequence n=0），不能外推为相同工作量。

### 3.2 自然长度归一化（事后探索，独立复算）

- 数据：同一批 F07 natural 24 对，12 个 prompt 簇 × 每簇 2 对（2 seed，每 seed 两臂）；缺失 0、零/负时长 0、重复 key 0；两臂 prompt/seed/语言完全配对；未与 384 正式候选拼接或合并分母。
- 公式：`加权 RTF = Σ生成耗时 / Σ有效音乐时长`；`加速比 = 原始组 RTF / HIP 组 RTF`。耗时用逐请求 `client_wall_s`，音频用导出的 `audio_seconds`（6 位小数秒，未用汇总舍入值；用全精度 `yue2_audio_seconds` 复算差异 <1e-8 秒，结论与四位小数不变）。
- 点估计（未舍入记录）：**R 耗时 4,928.460478 s、音频 4,753.608008 s → RTF 1.036783；B 耗时 4,570.320315 s、音频 4,889.728008 s → RTF 0.934678；R/B = 1.109241**。
- Bootstrap：与 F07 主检验复用随机流（`SeedSequence(160726).spawn(18)[12]`），20,000 次按 prompt 簇有放回抽取 12 簇，两臂共用同一抽样索引，保留簇内两 seed 全部配对与重复簇权重，每轮重新计算两臂总量比；percentile 2.5/97.5。

| 指标（事后探索，除非注明） | 估计 | 95% CI | 说明 |
|---|---:|---|---|
| 主指标：耗时比 ΣR/ΣB（预注册） | 1.078362 | [0.940322, 1.199900] | **跨 1，保持不显著** |
| 原始组加权 RTF R | 1.036783 | [0.992776, 1.076343] | 单臂区间新增、探索性；跨 1 |
| HIP 组加权 RTF B | 0.934678 | [0.876923, 0.985900] | 单臂区间新增、探索性；**整体低于 1** |
| R/B 加权 RTF 比（加速比） | **1.109241** | **[1.054575, 1.154454]** | 探索性；区间 >1 |
| RTF 相对下降 | 0.098483 | [0.051751, 0.133790] | 探索性 |
| RTF 绝对差（R−B） | 0.102105 | [0.052988, 0.138383] | 探索性 |
| 生成音频时长变化 (B−R)/R | +0.028635 | [−0.042034, 0.123840] | B 平均长 2.86%，是结果变量 |

- 补充：12 个 prompt 中 11 个方向一致（B 的 RTF 更低）；逐簇剔除后比值范围 [1.100360, 1.137377]；Bootstrap 中 B RTF<1 占 99.34%、R RTF<1 占 5.08%、ratio>1 占 99.995%。
- 解读边界：生成时长/结束位置受推理路径影响，归一化是**事后探索**，不能恢复相同生成任务/质量等价；速度比区间 >1 不能替代 HIP 组绝对 RTF<1 的检验；新增单臂区间均为探索性。未调参追值；原探索性协议不存在，方法已明确记录（seed、簇数、抽样单位、依赖版本）。

## 4. P1 — 384 个正式候选、ASR 1,536 与 192 选优

### 4.1 累计时间与加权 RTF（4 阶段完整账本）

- 384 个正式候选（192 prompts × 2）：全部 `status=success`、`attempts_used=1`、48 kHz；无失败、无重试；**预热请求不在 384 行账本中**（F07 预热另计，384 是继承的 v1.4 唯一正式生成账本，未重新生成）。8 条 ABC cap、6 条 semantic cap、并集 **10 条**候选至少一个截断，全部保留、未剔除。
- 包含阶段：ABC AR、semantic AR、NAR、VAE decode + write；`client_wall_s` 为逐请求客户端墙钟（含 HTTP 往返，不含服务启动/warmup/重试），不是并发墙钟时间。
- 实测：累计音频 **86,728.528 s = 24.0913 h**；累计请求墙钟 **81,364.538 s = 22.6013 h**；加权 **RTF = 0.938151952953704**；逐首 RTF<1 **308/384 = 80.21%**；P50 0.910882、P95 1.106166、min 0.726559、max 1.223540。约 24.09 h 与 0.938 核对一致。
- 选优队列（非计时结果）：v14 fallback 选优 192：加权 0.931221、RTF<1 160/192；v15/v16 native 选优 192：加权 0.927402、P50 0.904756、P95 1.061447、RTF<1 164/192；差异来自 55 个 winner flip 的队列组成变化，不是加速。**不要宣称每首均快于实时或支持实时流式生成。**

### 4.2 Native ASR 1,536 → 384 映射与 192 次选优

- `asr_repeats_native_B.jsonl` 1,536 行 = 384 候选 × 4 个 `repeat_index∈{0,1,2,3}`；backend 全部 native；每行 `per = edits / reference_phonemes`；每个槽 4 个 repeat 的数值字段完全一致（all-4-identical）。冻结规则：每个候选由 `(PER, edits, |hyp−ref|, repeat_index)` 取最优；实测 384 个最优 repeat_index 均为 0。
- 192 次选优：对 192 个 prompt 的 c0/c1 用 `(PER, edits, |hyp−ref|, candidate_index)` 重选，重建 192 个 winner；与 `selected_192_B.csv` 的 192 行、`candidate_scores_B.csv` 的 192 个 `selected=True` 完全一致；选优使用的指标是 **native PER**（其余三项不参与选择）。55 个 fallback→native prompt 选优翻转（110 个 slot 对称差），仅为评测器差异。
- 四项指标（Q3O 缺测；384 候选 `status=partial`，`missing_reason=missing_metrics:Q3O` 属预期）：

| 样本 | 微平均 PER（编辑数/参考音素数） | SongBench | MuQ-MuLan | AllMusicCaps |
|---|---:|---:|---:|---:|
| 全部 384 候选 | **17.755349%**（55,081 / 310,222） | **6.709830** | **0.501164** | **0.405755** |
| 选优 192（native PER 选 1） | **8.410751%**（13,046 / 155,111） | **6.720979** | **0.503760** | **0.409897** |

- 核对：1,536 条 metric 行 = 384×4（PER/SongBench/MuQ-MuLan/AllMusicCaps 各 384）；PER 分子/分母来自账本真实 `edits/reference_phonemes`，未从既有 PER 反推编辑数；SongBench 为 8 个数值 subscore 的均值（与 Global Avg 相同）；MuQ-MuLan 取 `sub_scores.mulan`；AllMusicCaps 取 `sub_scores.allmusiccaps`；`metric_results` 与 `candidate_scores` 逐项一致。**两行差异含选择效应，不能归因于量化；仅四指标，非五指标 WildSongBench。**
- Q3O：`CANCELLED_BY_USER`、`0/384`、`in_scope=false`；PR #59 是独立 8060S 任务（open，checkpoint，Q3O 0/384，平台阻塞），本报告只列状态，不混用数据。

## 5. P1 — 其他技术证据（逐项独立核对）

### 5.1 激活量化/GEMV 子阶段精度差异（本轮发现并保留）

- 未舍入逐 step 数据（8 轨迹 × 32 步 = 每臂 256 个 instrumented steps，独立 pass）：quant step 均值 R **11.80361856 ms**、B **1.77319257 ms** → 比值 **6.65670427**；GEMV 均值 R **5.95912998 ms**、B **5.80187707 ms** → 比值 **1.02710380**。
- 仓库 `V16_F07_REPLAY.json` 写的是 `6.656666` 与 `1.027095`；这是**先用四位小数舍入均值再相除**（11.8036/1.7732=6.6566659；5.9591/5.8019=1.0270946）的结果；若用界面显示三位小数 11.804/1.773 得 6.6576。**按未舍入记录，四位小数仍是 6.6567× 与 1.0271×**，Blog 可按证据写约 **6.66×**；差异只在第 5–6 位小数，已在包内 `results_expected.json` 同时保存两类比值。
- 这只是单独插桩 pass 的子阶段，不能当端到端、不能与 VAE 14.60× 相乘，不能外推到所有歌曲/所有阶段。

### 5.2 固定轨迹 AR replay（长度控制）

- 8 条轨迹、每臂 48,888 个计时步（每轨迹排除 16 步 warmup）；合计 R **1,018.761087 s** → B **840.900478 s**，比值 **1.21151208**，耗时下降 **17.45852%**，节省 177.860609 s；8/8 轨迹 sequence/prefix/step 数完全一致（49,024 sequence tokens）。Top-1 序列哈希不同的是随机采样结果，不用于一致性主张。

### 5.3 静态 ISA（目标内核归属）

- 用 ROCm 10.1 自带 LLVM 24.0.0git `llvm-objdump` 独立反汇编原始 `.o`：生产 B0 `device_gfx1100.o` sha `62b4d39c…`，`gemv_int8_block_kernel` 体内 **16 条 `v_dot4_i32_i8`**、0 条 WMMA；`quantize_act_h128_kernel` 体内 0 条；整个 device code 合计 16 条。
- B1 clean（device sha `bfa419f8…`）与 audit（`d6effd9f…`）同样各 16 条（均在 GEMV 内核），0 WMMA；B0/B1 extension 名与 `.so`/object 哈希见 `V16_F01_B1_RESULTS.md` 与包内 `isa_summary.json`。**仅静态计数；动态 per-instruction DOT4 未测。**

### 5.4 HIP Graph 生产路径（warmup 口径）

- 公共事件 45,284 条（解压后 sha `0fef5b69…`；压缩文件 sha `5a629d6d…`）；19 个插桩请求含 1 个 `f02_warmup`。预热排除：**18 请求、42,547 AR replay、1,152 NAR velocity replay、0 eager fallback**；ar_accounting 19/19 对齐，observed=expected=43,701（全部）。
- 为核对旧“0 eager fallback”：reconciliation CSV 的 `eager_fallback_events` 合计 0；同时原始事件有 **35 个 eager_decode_step**（19 个首样本 + 尾部等正常 eager 路径），不是 fallback。topk 51 次均在 `fused_small_k`；AR captures 8、NAR captures 9、recapture 0、evictions 15。全部仅限所测 18 个请求；是 worker 软件钩子，不是硬件计数器/rocprof。

### 5.5 VAE（48 真实 latent 速度 + 51 数值 + 选优翻转）

- 速度按 48 条真实 latent 的逐样本稳态中位数求和：V0 **1,644.6774835 s** → V1 **112.618908 s**，**14.60391965×**（约 14.60×）；边界 3 个输入只参与数值检查，不纳入速度；cold 时间另列，未混入。
- 数值：51/51 输入通过全部 8 个继承阈值（48 真实 + 3 边界）；真实输入最差 max_abs **1.907944679e-4**（B_p090_c0）、最低 SNR **109.112684 dB**（B_p092_c1）；边界 1023/1024/1025 全通过；**PCM24 逐位相同 0/51**，FP32 逐位相同 0/51。
- 质量/选优：原生 PER 选优 **1/24 翻转**（prompt 12）；fallback **6/24**（71,75,103,105,114,149）；V0 ASR 新截断记录：native `B_p012_c1` 4/4 截断（V1 native 0 截断；fallback 两版均 4/4），fallback 新增 `B_p071_c0`；native 截断臂 V0 7 / V1 6，fallback 8 / 9。V0 两进程可重复性仅 **17/51**（34/51 单进程），V1 51/51；故 `VAE_NUMERICAL_QUALIFICATION=NOT_CLEAN`，不写“无损/质量不劣/独立解码器”。

### 5.6 F05 / F06 摘要（既有 CPU 复算）

- F05：E0 probe（OMP 未设，torch threads 12）PER **59.0211%**（615 edits/1203 hyp/645 gen）；仅设 `OMP_NUM_THREADS=8` 后 **51.2476%**（534/1111/590）且与 D 精确一致；holdout8 8/8 D 精确；完整环境去掉 OMP 回到 E1；inner batch 2/4/8 改变 7/8 focus slots；B8 对历史 W7900D H 的 metric exact **0/8**（focus8 与 p065_orig8 均 0/8）；首次 token 分歧在 index 101（margin 0.0 vs 0.25）；CPU STFT feature float32 max diff 1.19e-7，bf16 26/4,236,672 元素不同；历史跨平台原因 UNPROVEN；预算内 A_I8_full NOT_COMPLETED。
- F06：12 个异常 = 8 个 4/4 确定性重复循环 + 4 个空语言输出（非静音）；E0 frozen 重放 48/48 字段一致；evaluator engineering defect=false、formal results rerun required=false；敏感性实验仅探索性，不形成新 formal 结论。

### 5.7 B0 / B1 / B2 对两个参考语义（给王翼的实测事实）

| 比较（激活码 / 2,310 calls，6,164,480 codes） | 码不符 | 协议/尺度 | 阈值结果 |
|---|---:|---|---|
| R_exact vs B0 | 0 | scale 0；dequant 0 | 4/4 PASS（主捕获） |
| R_oracle vs B0 | 25 | scale max rel 0.00534759；dequant rel L2 0.000768508 | scale/dequant FAIL |
| R_exact vs B1 | 0 | 0；0 | 4/4 PASS（主捕获与扩展 24,657,920 codes 均 0） |
| R_oracle vs B1 | 25 | 0.00534759；0.000768508 | scale/dequant FAIL |
| R_oracle vs R_exact | 25 | 0.00534759；0.000768508 | 同一组 10 calls/10 blocks；R_exact 经 float64→float32→bf16 双重舍入 |
| R_legacy vs B0 | 668 | dequant 0.00151846 | dequant FAIL（继承） |

- 扩展 4 请求 24,657,920 codes：R_exact vs B0 1 个码不符（B_p031_c0，dequant 1.96597e-4 已 >1e-4）；R_exact vs B1 0；R_oracle vs B1 143 个码不符（scale 0.00751879、dequant 0.00221836 FAIL）；R_oracle vs B0 144；R_oracle vs R_exact 143。
- B2 对 R_oracle 精确（0 码不符、126/126 合成矩阵、0 scale/dequant），但对 R_exact 25 码不符（scale 0.00531915、dequant 0.000768497 FAIL），forced replay vs R_exact top1 0.973079、relL2 max 0.061319、首次非零 step 4/首次 top1 258；**B2 未采用**，生产保持 B0。
- Forced replay 9,435 步（B_p187_c0）：R_exact vs B1 top1 1.0、relL2 max 0，无非零分歧；R_exact vs B0 strict argmax top1 0.977424（213 个 top1 不符）、relL2 mean 0.0081686/max 0.0597326、首次非零 logit step 27、首次 top1 step 728（旧值 0.961738/210 为 top_rows/argpartition 平局顺序伪影；step 210 两候选并列 22.0）。
- B1 实际执行设备计数（audit build）：quant launches 1,028,306 / blocks 24,000,096；GEMV launches 1,556,610 / blocks 317,586,176（9,434 graph steps）；B0 未被加载。
- 结论：**不存在同时通过 R_exact 与 R_oracle 的候选；阈值未放宽；INT8 数值全通过不成立。**

## 6. AMD Blog — 可使用的英文技术表述、限定、证据路径与复算命令

> 以下为**建议稿**，每句都可由本轮复算或冻结账本核对；未发送、未经作者/AMD 审核。所有路径相对本 closeout 目录，冻结证据路径相对仓库根。

### 6.1 Ready-to-use English wording (with limits attached)

- **Platform.** “On one workstation with an AMD Radeon RX 7900 XTX 24 GB (gfx1100), Windows 11 + WSL2, ROCm 10.1.0 and PyTorch 2.14.0+rocm10.1.0, we evaluated the INT8 H128 YuE2 model on a frozen ledger of 384 formal candidates.” *(Evidence: `public_evidence/hardware_identity.json`; `generation_384.csv`. Note WDDM shared/committed memory exceeded 24 GB in some runs; 24 GB is the GPU specification.)*
- **Offline RTF.** “Across the 384 formal candidates, cumulative generated audio was 86,728.528 s (about 24.09 h) and the sum of per-request client wall times was 81,364.538 s (about 22.60 h), giving a duration-weighted offline RTF of 0.9382. 308 of 384 candidates (80.2%) had per-request RTF below 1; median 0.9109 and P95 1.1062. These are offline, full-song, per-request timings, not streaming or concurrency wall-clock results.” *(Evidence: `public_evidence/generation_384.csv`, `results_expected.json`; recompute: `python3 verify_closeout.py`.)*
- **Fixed-budget ablation.** “At matched settings, replacing the original Python activation quantization with the fused HIP activation-quantization kernel (both INT8) gave elapsed-time ratios of **1.1632×** (1024-token budget, 20 pairs, 95% CI 1.1305–1.1807), **1.1817×** (2048, 20 pairs, 1.1608–1.2225) and **1.2006×** (4096, 12 pairs, 1.1259–1.3238). The pre-registered natural-length elapsed-time ratio was **1.0784×** (24 pairs, 95% CI 0.9403–1.1999, including 1.0), and the stratified overall ratio was **1.1164×** (76 pairs, 1.0190–1.1967). The comparison is R_legacy vs B0 INT8 only; it does not measure INT8 versus BF16 or a whole-model speedup on all songs.” *(Evidence: `public_evidence/f07_pairs_152.csv`, `results_expected.json`; frozen methods: `…/V16_F07_ABLATION_REPORT.md`.)*
- **Exploratory duration-normalized RTF.** “As a clearly post-hoc, exploratory analysis of the same 24 natural-length pairs (12 prompt clusters, two pairs per cluster), duration-weighted RTF was 1.03678 for R_legacy and 0.93468 for B0 (exploratory prompt-cluster bootstrap 95% CIs 0.99278–1.07634 and 0.87692–0.98590, respectively); their ratio was 1.10924 (95% CI 1.05457–1.15445, 20,000 cluster resamples). Generated duration is an outcome of each inference path, so this is not a matched-work speedup, does not change the pre-registered elapsed-time verdict (CI includes 1.0), and does not establish quality equivalence.” *(Evidence: `public_evidence/results_expected.json::natural_rtf`; frozen: `…/analysis/f07_v16/NATURAL_RTF.json`.)*
- **Replay and stage timing.** “On 8 length-controlled fixed trajectories (48,888 timed decode steps, warmup excluded), the pooled AR-step ratio was 1.2115× (1,018.76 s → 840.90 s, about 17.46% less time). In a separate instrumented pass (256 steps per arm), the activation-quantization step mean was 11.8036 → 1.7732 ms (about 6.66×; 6.6567× to four decimals) and the INT8 GEMV step mean was 5.9591 → 5.8019 ms (1.0271×). These are sub-stage measurements in a separate pass and must not be multiplied into an end-to-end number.” *(Evidence: `public_evidence/f07_replay_steps.csv`, `f07_instrumented_steps.csv`, `results_expected.json`.)*
- **Quality (native PER selection, four metrics only).** “For the 384 formal candidates, micro-average native PER was 17.7553% (55,081 / 310,222 phonemes); SongBench 6.709830, MuQ-MuLan 0.501164 and AllMusicCaps 0.405755. Selecting one candidate per prompt by the frozen native-PER tuple (192 candidates) gave 8.4108% micro PER (13,046 / 155,111), SongBench 6.720979, MuQ-MuLan 0.503760 and AllMusicCaps 0.409897. The two rows differ by selection; Q3O was not measured (0/384, cancelled), so this is a four-metric study, not a five-metric WildSongBench result.” *(Evidence: `public_evidence/candidates_384.csv`, `asr_repeats_1536.csv`, `metrics_1536.csv`; recompute: `python3 verify_closeout.py`.)*
- **VAE (same implementation, fixed latents, steady state).** “On 48 real latents, the sum of per-latent steady-state medians fell from 1,644.677 s to 112.619 s (14.60×; same Legacy VAE FP32 implementation, MIOPEN find mode change). All 51 numeric inputs (48 real plus 3 boundary) passed the inherited numeric thresholds, with worst max absolute error 1.908e-4 and minimum SNR 109.11 dB; however, PCM24 was not bit-identical (0/51) and the frozen native-PER winner changed for 1 of 24 prompts. We therefore report the timing without a lossless or quality-noninferiority claim.” *(Evidence: `public_evidence/vae_timing_raw.csv`, `vae_numerics_51.csv`, `vae_quality_arms_96.csv`.)*
- **Hardware/ISA observation.** “The gfx1100 device code for the dispatched GEMV kernel contains 16 static `v_dot4_i32_i8` instructions and zero WMMA instructions (static disassembly only; dynamic execution counts were not measured). In the inherited HIP-Graph instrumentation, 18 warmup-excluded requests performed 42,547 AR replays and 1,152 NAR velocity replays with zero eager-fallback events (35 eager decode steps were deliberate first-sample/tail steps); these counts apply only to the measured requests and come from software hooks, not hardware counters.” *(Evidence: `public_evidence/isa_summary.json`, `graph_request_counts.csv`, `graph_summary.json`.)*
- **INT8 numerics disclosure (must accompany performance).** “Production remains B0. B1 was built and executed and is bit-identical to the as-implemented reference R_exact over 9,435 replayed steps, but both B0 and B1 fail two activation thresholds against the independent mathematical reference R_oracle because R_exact routes float64→float32→bf16; B2 matches R_oracle exactly but fails R_exact and was not adopted. No candidate passes both references, and no blanket INT8 numerical-qualification pass is claimed.” *(Evidence: frozen `…/V16_F01_B1_RESULTS.md`, `V16_F03_B2_REPORT.md`; details in §5.7.)*

### 6.2 Do not write (blocklist; see frozen `BLOG_CLAIMS.md` §2 for full list)

- “Lossless / bit-identical / non-inferior INT8” or “clean numerical PASS” → **false**; B0/B1 vs R_oracle fail scale/dequant; VAE PCM24 0/51, winner flip 1/24; VAE NOT_CLEAN.
- “Every song faster than real time” / “real-time streaming” / “1.066× faster than real time” → only 308/384 per-request RTF<1; offline only; streaming first-token latency not measured.
- “6.66× end-to-end / whole-model speedup” → it is a sub-stage from a separate instrumented pass; end-to-end fixed budget is 1.1632–1.2006×, natural inconclusive, overall 1.1164×.
- “Natural length speedup proven” → pre-registered CI [0.9403, 1.1999] includes 1.0; normalized RTF is exploratory post-hoc and duration is an outcome.
- “INT8 is faster than BF16” or “five metrics / WildSongBench complete” → no same-host BF16 arm; Q3O 0/384, four metrics only.
- “Pure 24 GB residency” → WDDM shared/committed memory exceeded 24 GB in some runs; 24 GB is GPU spec.
- “WMMA” or dynamic `v_dot4` execution count → static 16 only; no WMMA claim; dynamic not measured.
- “AMD/author endorsement” → PR #58 is a draft for author/AMD review; `AMD_EDITORIAL_REVIEW_READY=NO`; author confirmations pending.

### 6.3 Evidence paths and read-only recompute commands

- 新包自包含复算（仅 Python 3 + NumPy 2.3.5）：`python3 verify_closeout.py --receipt /tmp/yue2-closeout-receipt.json`（干净副本实测 exit 0，350 checks / 9 tests / 19 data files）。
- 明确包内证据：`public_evidence/results_expected.json`、`f07_pairs_152.csv`、`f07_replay_steps.csv`、`f07_instrumented_steps.csv`、`generation_384.csv`、`candidates_384.csv`、`asr_repeats_1536.csv`、`metrics_1536.csv`、`vae_timing_raw.csv`、`vae_numerics_51.csv`、`vae_quality_arms_96.csv`、`graph_request_counts.csv`、`graph_summary.json`、`isa_summary.json`、`hardware_identity.json`、`SOURCES.json`。
- 冻结 repo 只读复核命令（不写文件；`$F` = `research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final`）：
  - `python3 -B "$F/scripts/v16_remote_verify.py" --clone "$PWD" --sha <frozen-sha> --out /tmp/v16-remote-check.json`（在本轮重建的 5bcc5adb 上实测 PASS；注意 target 树自身未更新回执）
  - `python3 -B "$F/scripts/v16_f07_analysis.py"`；`python3 -B "$F/scripts/v16_natural_rtf.py" --check`；`python3 -B "$F/scripts/v16_f07_replay_analysis.py" --check`；`python3 -B "$F/analysis/f08_v16/f08_recompute.py" --check`
  - `python3 -B "$F/scripts/v16_independent_recompute.py" --out /tmp/v16-recompute.json`；`python3 -B "$F/tests/test_v16_f10_metrics.py"`；`python3 -B "$F/tests/test_v16_public_checks.py"`
  - `python3 scripts/public_evidence_guard.py`（旧 CI guard；当前树 0，但严格扫描见 §2.3）；`python3 scripts/scan_strict.py public_evidence`（本 closeout 包 0）
  - `python3 -m pytest -q tests/test_public_evidence.py tests/test_yue2_int8_blog_package.py`（本轮在重建树 16 + 3 通过）；`python3 research/yue2-int8-blog/scripts/verify_public_package.py --package research/yue2-int8-blog`（VERIFY PASS）
- 本次独立复算依赖：Python 3.12.3、NumPy 2.3.5（包 `requirements.txt`）；无 GPU/模型/音频读取。

## 7. 需要王翼确认的问题（仅起草，未发送）

1. **H128 参考激活舍入规范**：R_exact 目前经过 `float64 → float32 → bf16`（Torch float64→bfloat16 走 float32），产生双重舍入；R_oracle/B2 使用从 binary64 直接单次 RNE。请确认官方 H128 规范是哪一种，以及参考实现是否应修改/新增说明。该答案决定 `INT8_ACTIVATION_NUMERICS`/`INT8_NUMERICAL_QUALIFICATION` 的参考语义；不是要求放宽阈值。
2. **B0 文章披露口径**：当前生产保持 B0。B0 在普通捕获中对 R_exact 几乎一致，但扩展捕获有 1/24,657,920 个码差异；对 R_oracle 有 25/6,164,480（扩展 144/24,657,920）个码差异，scale/dequant 两项阈值不通过。是否同意 Blog 明确写“B0 是生产，B1/B2 未采用；无候选同时通过两个参考；不作全通过结论”？
3. **B1/B2 与 R_oracle/R_exact 的贡献归属**：请确认 B1 实际执行/位精确与 R_exact、独立 R_oracle 定位双重舍入、B2 oracle-exact 但不采用，这些工作中的模型作者、AMD、运行时/优化、验证方各自贡献与对外署名口径（可对照 `AUTHOR_REVIEW.md` / 草稿）。
4. **自然长度归一化探索与措辞**：是否同意将 1.10924× [1.05457, 1.15445] 作为明确标注“事后探索”的补充，并同时保留预注册总耗时比 1.0784× CI 跨 1、B 音频 +2.86% 与不能推断质量等价的限定？是否愿意把该探索性分析纳入 Blog 正文或仅放附录？
5. **对外发布范围**：在 RX 7900 XTX 的公开树严格脱敏完成、历史暴露处置（清理/重写或限制访问）和 AMD editorial review 之前，是否同意暂不对外发布本篇 Blog/证据？另外，Q3O（目前仅 PR #59 的 8060S 独立状态，0/384）和五指标 WildSongBench 是否明确保持缺测披露，而非等待补测？

## 8. 最终归档、原始证据可恢复性与资源释放评估

- **原工作区只读保全**：原始 WSL 仓库保持 `ff65263d`、0 tracked 修改；原始未跟踪大文件、模型/VAE、state-v15/v16 账本、队列日志均未删除或移动。
- **原始证据可恢复**：`PUBLIC_PROJECTION.json` 的 376 个输入文件 sha256 在 `ff65263d` 隔离快照全部匹配（0 bad input），当前公开文件 376 个输出 sha256 全部匹配（0 bad output）；1,387 条旧 manifest 在 `021dc201`/`ff65263d` 逐文件通过；1,395 条当前 manifest 逐文件通过；无 Git-LFS 指针（0）。私有原件（`state-v16/f07/ledger` 的 152 runs/38 sessions/38 warmups/38 identities、模型 base/delta/VAE 权重）仍在原机；F07 公共导出与私有 ledger 的数值字段 0 差异。
- **模型/身份保全**：base `1d55c42c…`、delta `20a95c25…`、VAE `b6d28362…` 与 identity ledger/RUNTIME_FINGERPRINT 一致；未加载模型。
- **队列与进程检查（本轮实测）**：`state-v16` 队列 pending=0、running=0、done=87、failed=0；无 sglang/vllm/torch worker。存在一个 **idle `gpu_queue.py daemon`（WSL PID 48，已运行约 18h46m）** 仅持有 `worker.lock` 轮询，无 GPU 作业；另有一条历史 `f04_vae_v1_pair` 的 acquire 无 finish（有 interrupted 记录，非运行中）。本报告只做检查，不依赖/不干预 8060S、不关机、不销毁任何资源；如果要彻底释放队列守护进程，可在确认后停止该 idle daemon（它不占 GPU，但会释放 `state-v16` 队列管理）。
- **最终状态**：RX 7900 XTX 实验占用可以释放；无需为收尾继续保留 GPU。正式公开发布仍待 §0/§9 阻断项关闭。

## 9. 远端最终复核（执行结束前再次查询）

- 2026-12-28T01:08Z（Asia/Shanghai 09:08）复核：`validation/yue2-int8-v16-blog-final` 仍指向 `5bcc5adb363faf54c7cb07c8129e454820169535`；PR #58 open/draft、mergeable、base `452b5c3…`，checks 4/4 pass（run 52190748119 / 52190759002 / 52190748093 / 52190759050，attempt 1）；reviews 0、comments 0。PR #57 open（head 452b5c3…）；PR #59 open（head a642f78…，checkpoint；只读、未干预）。
- **closeout 资料已推送（用户授权）**：本机无法直连 github.com 的 git transport，使用 GitHub API 创建与本地完全相同的 commit/tree/blob 对象（`1e567f3050890a2616487ddf2d184ec386b95eb9`、`7945b056548f65b4f5f8f653ee41562596e167dd`、`fba2534762b4e2f3a8f70d08043ad4826ebdf7db`），并以 `force=false` 快进更新 `validation/yue2-int8-v16-blog-final`；新 head 为 `fba2534762b4e2f3a8f70d08043ad4826ebdf7db`。新 head 的 4 个 workflow run（cpu/verify × push/pull_request，run 52209712781 / 52209712795 / 52209726782 / 52209726816）均为 success、attempt 1；PR #58 仍 open/draft、0 review/comment。仅推送 closeout 目录与脱敏数值包；仓库外 `LOCAL_ONLY_HISTORICAL_RISK_NOTES.md` 与敏感扫描模式文件未提交。随后仅追加文档同步提交（报告状态/README/远端交付回执），不再改变数值包或冻结 E 树。
- **下一步（发布前按顺序）**：(1) 以本 closeout 数值包/严格清洗规则清理冻结树并扩展 guard 覆盖 CSV/`texts`/`top_rows`/token-ID/NPZ/摘要素性，重生成 manifest；(2) 处理历史暴露与 PR diff 附件政策（不得公开含敏感删除行的 diff）；(3) 作者确认 §7 与 AMD editorial review；(4) 用最终提交重生成并核验 `REMOTE_VERIFICATION.json`、PUBLICATION_MANIFEST 锚点与 PR body；(5) 在脱敏、历史处置、作者/AMD 审核与最终回执均关闭后，再由维护者批准合并/发布；closeout 交付已推送供审阅，但不代表正式发布。

---

**本地 clean-room 验证回执**：`receipts/local_verification.json`；**严格暴露清单**：`audit/RESIDUAL_LEAK_INVENTORY.json`；**公开数值包**：`public_evidence/`；**独立复算脚本**：`verify_closeout.py`、`scripts/build_public_ledger.py`、`scripts/scan_strict.py`、`tests/test_public_ledger.py`。
