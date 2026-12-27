# FINAL_REPORT_ZH — YuE2 INT8 H128 v1.6 综合报告（F04–F07 完成前草稿）

**状态：DRAFT — F04–F07 交付前的综合草稿；不是快照，不是最终验收，不是可发布稿，不是 AMD 或作者背书。**

- **Campaign：** `YUE2-INT8-1.6-RX7900XTX-BLOG-FINAL`
- **Branch / base：** `validation/yue2-int8-v16-blog-final` / `452b5c3ce5d098576ff98f460c84f54272be03f5`（PR #57 head）
- **Evidence root（F）：** `/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final`
- **历史只读：** E = `execution-v1.5/rx7900xtx-final-qualification`；D = `execution-v1.4/rx7900xtx-wsl2-int8-only`
- **草稿截止：** 2026-12-27 ~06:30Z（14:30 CST）。**临时门来源：** `F/MISSION_STATUS.json`（`as_of_utc 2026-12-27T05:41:36Z`，`provisional: true`）。`F/FINAL_ACCEPTANCE.json` 仍是 v1.5 基线（`yue2-v15-final-acceptance/1`），不是 v1.6 验收。
- **Claim ledger：** `v16_blog_claims_draft.md`（V16-* claim ID）。**待补清单：** `v16_pending_inputs.md`（唯一 pending 权威表 + 不一致清单）。

> **阅读规则：** 本稿只使用已完成并有报告的 v1.6 证据（F01/F02/F03/F08/F10）与继承的 v1.5 native-PER 基线。F04（VAE）、F05（ASR）、F06（native 异常）、F07（R/B 消融）**尚未交付报告**，所有相关字段写成 `[[PENDING-F0x: ...]]` 占位符，**不是数字、不是 PASS/FAIL、不是方向**。不得用进行中的日志、部分文件或旧 v1.5 数值填空。

## 0. 一页裁决

- **生产保持 B0，没有新 384 全量生成。** B1/B2 均未采用；六个核心 F 基线 ledger 与 v1.5 E 字节相同（`V16-SCOPE-03`），`selected_v16_final` 由当前候选表派生并等于 `selected_v15_native`（`V16-F10-03`）。`INT8_NUMERICAL_QUALIFICATION` 临时判断 **NO_GO**（`MISSION_STATUS.json`）。
- **B1 确实在 RX 7900 XTX 上编译、加载、派发并完成全 replay。** 设备侧计数器精确：9,434 个 graph step 中 quant blocks 24,000,096 = 2,544×9,434；quant launches 1,028,306 = 109×9,434；GEMV blocks 317,586,176；GEMV launches 1,556,610 = 165×9,434（`V16-F01-02`）。B1 与 R_exact **逐位一致**：2310 capture 0/6,164,480 code 差；9,435 步 forced replay top1 1.0、relL2 0.0、max abs 0（`V16-F01-04`）。
- **独立数学参考 R_oracle 暴露了 R_exact 的 double-rounding 缺陷。** torch `float64→float32→bfloat16` 先在 float32 落到中点再 RNE；在 2310 capture 上 64 个 rotated 值差 → **25 个 code 差 / 10 blocks / 10 calls**，scale max rel **5.3476e-3**、dequant rel L2 **7.6851e-4**；B0 与 B1 都一样（`V16-F01-06`）。extended 24,657,920 codes 上 143 个 code 差（`V16-F01-07`）。**阈值未改；没有 blanket INT8 numerical PASS。**
- **1/24,657,920 残差已定位并被 B1 消除。** B_p031_c0、step 3、layer 13 `13.down`、K=6144、block-in-call 8、channel 126：R_exact code 70 → B0 code 71；B1/R_oracle code 70；`R_exact vs B1 = 0/24,657,920`（`V16-F01-08`）。
- **B2 对 R_oracle 精确但对 R_exact 失败，不采用。** 0/6,164,480、126/126 matrix；但 vs R_exact 25 code 差、scale 0.005319、dequant 7.685e-4，forced replay vs R_exact top1 0.973079 / relL2 max 0.061319（`V16-F03-01..04`）。
- **F02：** 首个非零 logit 差在 step 27，根因是 layer-26 `down_proj` block 24 ch 11 的 R_exact double-rounding，**不是 fp32 butterfly**（oracle 与 B0 一致）；因果替换恢复 rows 0..33；tie 修正后 strict top1 = **0.977424**（213/9,435），首个 strict top1 不一致在 **step 728**（旧 0.961738 / step 210 是 top_rows tie 排序 artefact）；R/B0/B1 repeat 全部逐位一致；3 条独立轨迹 29,245 步 R-vs-B1 逐位一致（`V16-F02-01..06`）。
- **F10：** 修复 189 个错 fallback PER cells（96 c0 + 93 c1；3 个真 PER tie 解释为何不是 192）；55 个 flip 不变；**110 个 selected-slot identifiers** = 55 out + 55 in（对称差；交集 137，并集 247）；RTF 重建，all-384 weighted **0.938151952953704**；selected_v15_native **0.927402193887**（P50 0.904756，P95 1.061447，RTF<1 164/192）；独立 CPU validator **100 checks / 0 errors**、**27/27 tests**（`V16-F10-01..07`）。
- **F08：** warmup 剔除后 **18 requests、42,547 AR replays（9,687 abc + 50 transition + 32,810 semantic）、1,152 NAR replays**；含 warmup 的 19 / 43,701 / 1,216 只能标注为含 warmup（`V16-F08-01`）；证据为 hook 级，不是硬件计数器。
- **质量仍是继承的 v1.5 native-PER 四指标数据（未重生成）：** all-384 micro PER **17.755349%**（55,081/310,222）、SongBench 6.709830、MuQ-MuLan 0.501164、AllMusicCaps 0.405755；selected-192 micro PER **8.410751%**（13,046/155,111）、6.720979、0.503760、0.409897（`V16-WSB-01/02`）。**Q3O = 0/384 `CANCELLED_BY_USER`；只有四指标，没有五指标 WildSongBench。**
- **临时门快照（23 门，provisional）：** 9 PASS / 1 PASS_WITH_SCOPE / 1 FAIL_UNRESOLVED_REFERENCE_INCONSISTENCY / 6 IN_PROGRESS / 6 PENDING。**没有 v1.6 最终验收。**
- **F04–F07 尚未交付：** 见 §5 的明确占位；**不得**从进行中的文件或 v1.5 旧数推断。

## 1. 范围、阈值与不变量

- **四指标范围：** 只含 **PER、SongBench、MuQ-MuLan、AllMusicCaps**；candidate 分母 384×4 = **1536**，selected 192×4 = **768**。**不是五指标 WildSongBench**；不得写 1920/960 或任何 Q3O 数字（`V16-SCOPE-01`）。
- **Q3O：** 0/384，`CANCELLED_BY_USER`，`in_scope=false`；用户因显存不足取消，证据归档、不补零、不再进行 Q3O 工作（`V16-SCOPE-07`）。
- **固定不变量：** 无同机 BF16 arm、无新 listening study、无新 demo、WDDM shared 不算 dedicated VRAM（`V16-SCOPE-06`）。
- **阈值未改：** `kernel_tolerance.json` sha256 `c5624b49…`、`vae_tolerance.json` sha256 `87a29db3…` 逐字继承；任何阈值改动都会使比较失效（`V16-SCOPE-05`）。
- **参考语义（必须分别引用）：** R_legacy = v1.4 作者 Python bf16 matmul 路径（仅报告）；R_exact = v1.5 “corrected” 的**实际实现**（fp64 matmul → torch `.to(bfloat16)`，实际经 float32 double rounding）；R_oracle = F01 独立精确整数 Sylvester–Hadamard + true single RNE；B0 = 生产 fp32 butterfly；B1 = fp64 butterfly → float32 → bf16（与 R_exact 实现一致）；B2 = fp64 butterfly → 从 float64 true single RNE（与 R_oracle 一致）。
- **表述纪律：** tolerance PASS 不等于 lossless；通过修正参考不代表原 FAIL 被抹掉；B1 对 R_exact 逐位一致不等于对 R_oracle 通过；`INT8_FORCED_REPLAY=PASS_WITH_SCOPE` 仅指 R_exact-vs-B1（非生产候选），B0 生产对 R_exact 仍是 FAIL。

## 2. 环境与基线

- **设备 / 主机：** AMD Radeon RX 7900 XTX，gfx1100，48 CU，25,728,102,400 B（23.96 GiB）VRAM；Windows 11 Pro + WSL2 Ubuntu 24.04.3；13th Gen Intel Core i7-13700K；WSL RAM 23.0 GiB + 16 GiB swap；`/dev/dxg` only、无 `/dev/kfd`（`V16-ENV-01`；`HARDWARE_SNAPSHOT.json`）。
- **运行时：** ROCm 10.1.0，HIP 7.16.26385，torch 2.14.0+rocm10.1.0，torchaudio 2.11.0.3+rocm10.1.0，Triton 3.8.0+git669b31ac.rocm10.1.0，Python 3.12.3；native vLLM 0.36.0+rocm101（Python 3.14）（`V16-ENV-02`；`ENVIRONMENT_LOCK.json`）。
- **环境 identity 的边界：** `ENVIRONMENT_IDENTITY` 临时 PASS；`ENVIRONMENT_LOCK.json` 自述是 identity record、**不是 v1.6 fresh 8/8 recheck**，v1.5 8/8 复验为继承（`V16-ENV-02`）。不得写成 v1.6 重新跑了 8/8。
- **基线身份：** F 的六个核心 v1.5 ledger 与 E 字节相同（`candidate_scores_B.csv` 58b7a00c…、`generation_runs_B.jsonl` 5d2bfb54…、`selected_192_B.csv` 4a45a029…、`asr_repeats_native_B.jsonl` 51c00f91…、`metric_results_B.jsonl` f466504b…、`WSB_STATISTICS.json` 55cfa468…）；无新 384 生成（`V16-SCOPE-03`）。F00 冻结基线 470 tracked files（`RECOVERY_CHECKPOINT.json`）；`BASELINE_INTEGRITY` 临时 PASS。

## 3. 已完成的 v1.6 证据

### 3.1 F01 — B1 真执行、R_oracle、参考缺陷与残差

**B1 构建与执行（`V16-F01-01..03`）**：clean extension source `f4036ff9…`、`.so` `6f0f6a47…`、device code `bfa419f8…`；audit build source `72145cf4…`、`.so` `a0eb519f…`、device code `d6effd9f…`；B0 extension 从 `/proc/self/maps` 消失，B1 已加载；未 monkeypatch。静态 gfx1100 ISA 每个 GEMV kernel 16 条 `v_dot4_i32_i8`（静态，不是动态计数；不是 WMMA）。设备侧审计计数器（prefill 后 9,434 graph steps）：**quant blocks 24,000,096 = 2,544×9,434；quant launches 1,028,306 = 109×9,434；GEMV blocks 317,586,176；GEMV launches 1,556,610 = 165×9,434**，与程序推导完全一致。

**2310-call capture（6,164,480 codes / 48,160 blocks）核心比较：**

| 比较 | code mismatch | agreement | max diff | scale rel max | dequant rel L2 max | 冻结 activation 阈值 |
|---|---:|---:|---:|---:|---:|---|
| R_exact vs B1 | 0 | 1.0 | 0 | 0 | 0 | 4/4 PASS |
| R_oracle vs B1 | 25 | 0.999995944508 | 1 | 5.347590985e-3 | 7.68508e-4 | scale FAIL / dequant FAIL |
| R_oracle vs B0 | 25 | 0.999995944508 | 1 | 5.347590985e-3 | 7.68508e-4 | scale FAIL / dequant FAIL |
| R_oracle vs R_exact | 25 | 0.999995944508 | 1 | 5.347590985e-3 | 7.68508e-4 | scale FAIL / dequant FAIL |
| R_legacy vs B0 | 668 | 0.999891637251 | 1 | 1.05871e-7 | 1.51846e-3 | 原 FAIL 保留（dequant） |

此外：165/165 模块、每模块前 16 行同量化输入 GEMV 对 blockwise 参考 exact agreement 1.0、rel L2 0.0；126-case 合成矩阵（403,968 codes / 3,156 blocks）B1 对 R_exact 全部 0 差、638 exact ties 0 RNE 违规。`V16-F01-04`。

**extended 4-request capture（9,240 calls / 24,657,920 codes / 192,640 blocks）：** B_p031_c0、B_p022_c0、B_p120_c0、B_p101_c0；R_exact vs B1 = **0**；R_exact vs B0 = **1**（定位见下）；R_oracle vs R_exact **143**、vs B0 **144**、vs B1 **143**；R_legacy vs B0 3096。R_oracle-vs-exact 143 差：310 rotated values、3 scale blocks、72 code blocks、scale max rel **7.51879e-3**、dequant rel L2 max **2.21836e-3**（worst seq 5530, B_p120_c0 14.o）。`V16-F01-07`。

**1/24,657,920 残差：** `B_p031_c0`（zh_short）、step 3（abc）、seq 577、layer 13、module `13.down`、K=6144、block-in-call 8（global block 12024）、channel 126、flat 1150（global 1539198）；R_exact code 70，B0 code 71，B1/R_oracle code 70；scale 三边相同 0.0018992987461388111。exact Hadamard `147639492343/1099511627776 = 0.1342773360584033` 比 bf16 midpoint 0.13427734375 低 7.6915967e-9；R_exact/oracle → 0.1337890625（code 70），B0 fp32 butterfly 恰好落在 midpoint → ties-to-even → 0.134765625（code 71）。B1 消除该残差：**R_exact vs B1 = 0/24,657,920**。即时 GEMV 传播：199/2048 outputs 差（max abs 3.042e-4、rel L2 1.684e-4）。`V16-F01-08`。

**R_oracle 的独立验证（`V16-F01-05`）：** exact integer Sylvester–Hadamard（hcoeff=181/2048）、exact dyadic 值、true single RNE、correctly-rounded fp32 scale；float64 Hadamard 与 exact rational sum 在 6,164,480/6,164,480 values 一致；bf16 decode 100% 一致；18,210 个 exact float32 half-ties 0 RNE 违规；651 个 legacy reciprocal-scale 反事实 mismatch 精确复现。

**为什么没有 blanket PASS（`V16-F01-10`）：** 阈值未改；B0/B1 对 R_oracle 在 scale 与 dequant 上 FAIL；B2 对 R_exact 与 forced replay FAIL；**没有候选同时通过两套参考语义**。临时门 `INT8_ACTIVATION_NUMERICS = FAIL_UNRESOLVED_REFERENCE_INCONSISTENCY`。

### 3.2 F02 — step-27 首差、tie 修正、重复性、独立轨迹

- **首个非零 logit 差在 step 27：** layer-26 `down_proj`（K=6144）quant call 2938（step 27, ord 104），block 24、channel 11 amax：R_exact/B1 **2.28125** vs B0/R_oracle **2.265625**；scale `0.01796259917318821 → 0.017839567735791206`（0.6897%）；该 block **53/128 codes** 变。exact Hadamard sum `−2.2734374160063453`，比 midpoint −2.2734375 高 8.4e-8；R_exact 先经 float32 落中点→RNE 取 −2.28125；B0 fp32 butterfly pre-bf16 为 −2.273437261581421 → −2.265625。**不是 fp32 butterfly 的错**；该 call 上 R_oracle 与 B0 0/6144 差，与 R/B1 差 53 codes + 1 scale。`V16-F02-01`。
- **因果替换：** 仅把 B0 在 step 27 `26.down` 的 quant 结果换成 R_exact 的 (codes, scale)，logits 行 0..33 与 primary R_exact **逐位相同**；step 34 出现第二个独立 trigger。两个 intervention 作业在成功注入并写完 logits 后，因后处理 chunk-slice bug exit 1；数字从完整 logits 离线恢复（`result_recovered.json`），固定版未重跑。`V16-F02-02`。
- **Tie 修正（strict canonical `np.argmax`）：** R_exact vs B0 top1 = **0.9774244833**（213/9,435 mismatch）、首个 strict mismatch **step 728**；legacy `top_rows`/argpartition 的 **0.9617382088**（361/9,435，step 210）是 tie 排序 artefact。105 个 strict mismatch 是等 max 的 tie；tie-aware 0.9885533（仍 <0.99）；top1 max 值相等 5,601/9,435。step 210 两边 strict argmax 均为 91（22.0 与 96750 的 tie）；step 728 R top1=17（20.875，与 23 tie），B0 top1=23。`V16-F02-03`。
- **重复性：** R_exact、B0、B1 各自在独立新进程重放完整 9,435 步，logits array SHA-256 与 primary 相同（R/B1 `603dc0f8…c9d1dc`，B0 `bccde300…31607f`），max abs diff 0，top1 1.0，top5 1.0；step median 差 ≤0.4%。`V16-F02-04`。
- **独立轨迹：** B_p185_c1 3,564 步、B_p042_c0 12,583、B_p090_c0 13,098 — 合计 **29,245 步**，R_exact vs B1 top1 1.0、top5 1.0、relL2 max 0.0、max abs 0.0、无首差；每槽 logits array SHA 相同。**只有 R-vs-B1**；B0 独立 arm 未在该报告内。`V16-F02-05`。
- **已排除：** fp32 butterfly 数值错、attention 数值差、graph-vs-eager 差（0..30 逐位同）、hook/测量扰动、单一平滑累积漂移；确认参考不一致。`V16-F02-06`。

### 3.3 F03 — B2 与生产决定

| 项目 | 结果 |
|---|---|
| B2 vs R_oracle | 0 code diff / 0 scale / 0 dequant / 0 rot_u16 diff（6,164,480 codes, 2,310 calls）；126/126 合成 matrix；4/4 activation thresholds PASS |
| B2 vs R_exact | 25 code mismatch / 10 calls；scale 0.0053191464；dequant 0.0007684970 → FAIL |
| B2 forced replay vs R_exact（9,435 步） | top1 **0.9730789613**，relL2 max **0.0613188970**，first nonzero step 4，first top1 258，254 mismatches；greedy sequence 改变 → FAIL |
| B2 性能 | interleaved K=2048 B0/B1/B2 5.888/5.906/5.815 µs；K=6144 5.950/5.998/5.634 µs；AR step median 0.0192105 vs B1 0.0192085 s — 无回归 |
| 决定 | **NOT ADOPTED；B0 继续生产**；若采用需按 F09 全量 384 重生成与全部四指标 |

`V16-F03-01..04`。未做 B2 独立轨迹/重复性、B2 extended capture、B2 专属 GEMV。

### 3.4 F08 — HIP Graph 独立复算（warmup 口径）

**warmup-excluded 头条：18 requests；42,547 AR replays = 9,687 abc + 50 transition + 32,810 semantic；1,152 NAR velocity replays。** 全部 19 requests 的含 warmup 数：19 / 43,701 AR（9,814 + 53 + 33,834）/ 1,216 NAR——必须标注含 1 个 `f02_warmup`。warmup 自身贡献 AR 1,154（127 + 3 + 1,024）、NAR 64、topk 5、1 capture。`V16-F08-01`。

19/19 逐请求 accounting OK，sum(observed)=sum(expected)=43,701；topk 51/51 `fused_small_k`（19 eager first + 24 capture_warmup + 8 capture_body）；AR captures 8（warmup-excl AR captures 7）、NAR captures 9、recapture 0、eviction 15；cache acquire 8 miss / 9 capture / 21 hit；`ar_path=step_graph` 19/19；0 eager fallback。`V16-F08-02`。**证据为源级 in-worker hook（digest c090b684…, pid 567494），不是硬件计数器、不是 rocprof；无动态 DOT4 计数。** 这是继承 v1.5 instrumented worker、在 v1.6 独立复算的结果；因为生产路径未变（B0 保持），仍适用；若采用任何生产变更须重跑。`V16-F08-03`。

### 3.5 F10 — 指标数据修复、RTF cohort、第二独立 CPU validator

- **189 个错 fallback PER cells 已修复：** v1.5 `winner_changes.csv` 的 `fallback_c0_per` 和 `fallback_c1_per` 都是 winner PER；192 行中 189 行错（96 c0 + 93 c1；3 个真 tie 提示 p015/p118/p120）。384 fallback PER 从 `D/candidate_scores_B.csv`（F 内字节相同副本）重算，384 native PER 从 F `candidate_scores_B.csv` 重算；全部等于源字符串。`V16-F10-01`。p105 fallback c0 **6.354988399071925**、c1 **0.9891724671307038**。
- **55 个 flip 不变；** 55 flip prompt = 55 out + 55 in = **110 selected-slot identifiers**；intersection 137，union 247；`flip_v13_to_native` 79 也不变。`V16-F10-02`。**110 是对称差槽位数，不是 110 次 flip。**
- **RTF 重建：** all-384 weighted **0.938151952953704**、mean 0.921263719、P50 0.910882105、P95 1.106165932、min 0.726559479、max 1.223539562、RTF<1 **308/384**、sum wall 81,364.53792 s、sum audio 86,728.528 s。Selected cohorts：v14-fallback n=192 weighted **0.9312214195494926**、RTF<1 160/192；v15-native n=192 weighted **0.9274021938873768**、P50 0.904756406、P95 1.061446744、RTF<1 164/192；v16-final 同 v15-native（派生，不 hardcode）。`V16-F10-03`。
- **cohort 变化不是速度：** 0.93122142 → 0.92740219 只是 55 个 evaluator-driven flip 造成的组成变化；同一 `client_wall_s`。`V16-F10-04`。
- **RTF 公式：** `audio_seconds = frames/48000`；`rtf = client_wall_s/audio_seconds`；weighted = `sum(client_wall_s)/sum(audio_seconds)`；P50/P95 = numpy linear interpolation (type 7)；RTF<1 用未舍入 rtf；显式三列 cohort flags 取代旧 `selected` 列（共 20 列，行序不变）。`V16-F10-06`。
- **第二独立 CPU validator PASS — 100 checks / 0 errors**；**27/27 回归测试 PASS**（c0 win、c1 win、PER tie、tie-break、fixture recompute）。`V16-F10-05`。

### 3.6 F11 图表

12 张图要求；草稿截止 **9/12 存在**：fig01–fig08 + fig12（PNG/SVG + chart_data CSV + plot script），**fig09–fig11 待补**（`V16-F11-01`）。`FIGURES_MANIFEST.json` 记录每张图的问题、n、source CSV 与 hash；chart_data README 写明分母与 caveat。图表数据只来自冻结的 F01/F02/F03/F08/F10 与 v1.5 native-PER ledger，无新 GPU 测量（`V16-F11-02`）。

## 4. 继承的 v1.5 native-PER 四指标与 RTF 基线（v1.6 已复算）

**不是 v1.6 新生成。** 六个核心 ledger F↔E SHA-256 相同（`V16-SCOPE-03`）；这里是“继承 + 复算”并保留为当前唯一正式质量数据。

| 范围 | n | micro PER | SongBench | MuQ-MuLan | AllMusicCaps | Q3O |
|---|---:|---:|---:|---:|---:|---|
| all-384 | 384 | **17.755349%** (55,081/310,222) | 6.709830 | 0.501164 | 0.405755 | 0/384 CANCELLED_BY_USER |
| selected-192（native-PER 四指标选优） | 192 | **8.410751%** (13,046/155,111) | 6.720979 | 0.503760 | 0.409897 | 0/384 CANCELLED_BY_USER |

95% CI（20,000 prompt 级、language-stratified bootstrap，seed 74074）：all-384 PER [11.550348, 26.787221]、SB [6.663082, 6.753326]、MuLan [0.487813, 0.514299]、AMC [0.385694, 0.426166]；selected-192 PER [6.906316, 10.120847]、SB [6.669672, 6.769483]、MuLan [0.490327, 0.517345]、AMC [0.388748, 0.431144]。`V16-WSB-03`。

**必须同写的诊断：** native 8 个候选 4/4 截断（32 repeats）、4 个候选空转写（16 repeats）、3 个 PER>100%（最大 B_p135_c0 1339.6%）、selected 中 2 个 4/4 截断（B_p103_c0、B_p139_c1）；生成侧 376/384 ABC、378/384 semantic 自然 EOS；10 个候选命中至少一个 cap；selected 中 2 个（B_p113_c1、B_p164_c1）。全部保留、未过滤。`V16-WSB-04`。**all-384 micro PER 不是质量估计；selected-192 也是单 campaign 描述性。**

**RTF 表（重建后）：**

| cohort | n | weighted RTF | mean RTF | P50 | P95 | RTF<1 |
|---|---:|---:|---:|---:|---:|---:|
| all_384 | 384 | 0.938151952953704 | 0.921263718994 | 0.910882104663 | 1.106165931880 | 308/384 |
| selected_v14_fallback | 192 | 0.9312214195494926 | 0.916179891006 | 0.906276204385 | 1.097198489101 | 160/192 |
| selected_v15_native | 192 | 0.9274021938873768 | 0.913346606338 | 0.904756406256 | 1.061446744478 | 164/192 |
| selected_v16_final | 192 | 0.9274021938873768 | 0.913346606338 | 0.904756406256 | 1.061446744478 | 164/192 |

**分母纪律（F10 C1）：** VAE decode 3,067.982410 s = **3.54% of audio**（86,728.528 s）= **3.77% of client wall**（81,364.53792 s）；decode+write 3,124.608480 s = **3.84% of client wall**（3.60% of audio）。RTF excl VAE 0.902119；VAE contribution 0.036033。**14.83× 是同一 Legacy VAE 的 fixed-latent steady-state 结果，不是 independent decoder、不是整曲加速。** `V16-F10-07`。

## 5. PENDING INPUTS 附录 — F04–F07：尚未交付（明确占位，不是结果）

> **该节没有数字，也不能写 PASS/FAIL/方向。** 下列所有 `[[PENDING-F0x: ...]]` 必须在对应报告交付后，从报告与原始 artifact 填入并补上 V16 claim；不得用进行中的文件、部分 JSON、日志或 v1.5 旧值替代。完整字段见 `v16_pending_inputs.md` §2–§5。

### 5.1 F04 — VAE 完整配对 / 数值 / 重复性 / winner 稳定性 — PENDING

- 状态：`VAE_COMPLETE_PAIRING`、`VAE_NUMERICS`、`VAE_REPEATABILITY`、`VAE_WINNER_STABILITY` 在 `MISSION_STATUS.json` 均为 **IN_PROGRESS**；`V16_F04_VAE_REPORT.md` 未交付。
- [ ] 完整配对：`[[PENDING-F04: COMPLETE_PAIRING_COUNTS]]`（原 7 prompts + 扩展到 ≥24 prompts / 48 latents；四臂 V0-c0/V0-c1/V1-c0/V1-c1）。
- [ ] 数值阈值：`[[PENDING-F04: NUMERIC_THRESHOLDS]]`；边界与重复性：`[[PENDING-F04: BOUNDARY_REPEATABILITY]]`；PCM24/FLAC：`[[PENDING-F04: PCM24_IDENTITY]]`。
- [ ] 配对质量：`[[PENDING-F04: PAIRED_QUALITY]]`；p105 RCA：`[[PENDING-F04: P105_RCA]]`。
- [ ] 门 verdict：`[[PENDING-F04: GATES]]`；是否有正式影响 / 需重跑：`[[PENDING-F04: FORMAL_IMPACT]]`（若 F04 报告有此项）。

### 5.2 F05 — ASR batch 1/2/4/8 与 env 隔离 — PENDING

- 状态：`ASR_BATCH_CAUSAL_EXPERIMENT`、`ASR_ENVIRONMENT_ISOLATION` = **PENDING**；`V16_F05_ASR_REPORT.md` 未交付。
- [ ] `[[PENDING-F05: BATCH_1_2_4_8]]`；`[[PENDING-F05: ENV_ISOLATION]]`；`[[PENDING-F05: GATES]]`。
- [ ] 必须区分：已展示的单机机制 vs 历史跨平台因果的未证部分；不得写未展示的 root cause。

### 5.3 F06 — Native vLLM 截断/空输出异常审计 — PENDING

- 状态：`NATIVE_PER_ANOMALY_AUDIT` = **IN_PROGRESS**；`V16_F06_NATIVE_REPORT.md` 未交付。
- [ ] `[[PENDING-F06: ANOMALY_ENUMERATION]]`；`[[PENDING-F06: FROZEN_REPRO]]`；`[[PENDING-F06: SENSITIVITY]]`；`[[PENDING-F06: FORMAL_IMPACT]]`；`[[PENDING-F06: GATES]]`。
- [ ] 若找到影响正式结果的 evaluator defect：必须新 evaluator identity + 全 384×4 Native PER 重跑；不得 cherry-pick 替换。

### 5.4 F07 — 扩展 R/B HIP fused 量化消融 — PENDING

- 状态：`R_B_PERFORMANCE_ABLATION` = **PENDING**；`V16_F07_ABLATION_REPORT.md` 未交付。
- [ ] `[[PENDING-F07: SAMPLES]]`（1024 ≥20 pairs、2048 ≥20、4096 ≥12、natural ≥24 pairs / ≥12 prompts、fixed trajectories ≥8）；`[[PENDING-F07: PRIMARY_RESULT]]`；`[[PENDING-F07: SECONDARY]]`；`[[PENDING-F07: GATES]]`。
- [ ] 不得把 v1.5 F10 的 23-pair 结果当作 v1.6 F07；不同端点分开（fixed budget / equal tokens / equal sequence / fixed trajectory）。

## 6. 临时门状态（provisional，23 门）

**来源：** `F/MISSION_STATUS.json`（`as_of_utc 2026-12-27T05:41:36Z`，`provisional: true`）。**没有 v1.6 `FINAL_ACCEPTANCE.json`。** `F/FINAL_ACCEPTANCE.json` 是 v1.5 基线（18 门，11 PASS / 5 FAIL / 1 PASS_WITH_SCOPE / 1 CANCELLED_BY_USER），不得当作 v1.6 表。

| 门 | provisional | 依据（草稿截止） |
|---|---|---|
| BASELINE_INTEGRITY | PASS | F00 baseline; F10 file/hash checks |
| ENVIRONMENT_IDENTITY | PASS | ENVIRONMENT_LOCK / HARDWARE_SNAPSHOT；v1.5 8/8 继承（无 v1.6 fresh 8/8） |
| B1_GPU_EXECUTED | PASS | V16-F01-01..02 |
| INT8_REFERENCE_VALIDATED | PASS | V16-F01-05 |
| INT8_FIRST_DIVERGENCE_IDENTIFIED | PASS | V16-F02-01..02 |
| INT8_ACTIVATION_NUMERICS | **FAIL_UNRESOLVED_REFERENCE_INCONSISTENCY** | V16-F01-06/07/10 |
| INT8_FORCED_REPLAY | **PASS_WITH_SCOPE** | V16-F01-04；**仅 R_exact-vs-B1**；B0 仍 FAIL |
| INT8_PRODUCTION_PERFORMANCE | IN_PROGRESS | F01/F03/F07 待完整 |
| VAE_COMPLETE_PAIRING | IN_PROGRESS | F04 pending |
| VAE_NUMERICS | IN_PROGRESS | F04 pending |
| VAE_REPEATABILITY | IN_PROGRESS | F04 pending |
| VAE_WINNER_STABILITY | IN_PROGRESS | F04 pending |
| ASR_BATCH_CAUSAL_EXPERIMENT | PENDING | F05 pending |
| ASR_ENVIRONMENT_ISOLATION | PENDING | F05 pending |
| NATIVE_PER_ANOMALY_AUDIT | IN_PROGRESS | F06 pending |
| R_B_PERFORMANCE_ABLATION | PENDING | F07 pending |
| HIP_GRAPH_REGRESSION | PASS | V16-F08-01..03 |
| FOUR_METRIC_COVERAGE | PASS | V16-WSB-01/02；F10 |
| WINNER_SELECTION_CORRECTNESS | PASS | V16-F10-01/02 |
| RTF_COHORT_CORRECTNESS | PASS | V16-F10-03/04 |
| BLOG_CLAIMS_AUDITED | PENDING | 本草稿未审计；final ledger 待出 |
| GITHUB_PUBLISHED | PENDING | F12 |
| REMOTE_VERIFIED | PENDING | F12 |

**临时计数：9 PASS / 1 PASS_WITH_SCOPE / 1 FAIL_UNRESOLVED_REFERENCE_INCONSISTENCY / 6 IN_PROGRESS / 6 PENDING（合计 23）。**

**临时 6 个判断：** `ENGINEERING_BLOG_READY=PENDING`；`FOUR_METRIC_SCIENTIFIC_VALIDATION=PASS_WITH_SCOPE`；`INT8_NUMERICAL_QUALIFICATION=NO_GO`；`VAE_NUMERICAL_QUALIFICATION=IN_PROGRESS`；`AMD_EDITORIAL_REVIEW_READY=PENDING`；`FULL_FIVE_METRIC_WSB=NOT_COMPLETED`。

## 7. 20 问答案骨架（当前草稿可答部分）

**Q01 — v1.6 的一句话裁决？** 生产 B0 未变；B1 已实际执行并对 R_exact 逐位一致，但独立 R_oracle 暴露 R_exact double-rounding；B2 对 oracle 精确但对 R_exact/forced replay 失败，不采用；无候选同时通过两套参考，**没有 blanket INT8 numerical PASS**；`INT8_NUMERICAL_QUALIFICATION=NO_GO`（临时）；四指标、Q3O CANCELLED_BY_USER；F04–F07 未交付。`[V16-F01-06/10, V16-F03-04, V16-SCOPE-01]`

**Q02 — 相比 v1.5 新增/推翻了什么？** B1 真执行（推翻“B1 未获得 GPU 锁”）；R_oracle 与 double-rounding 发现；残差定位/消除；B2 构建与否定；step-27 根因改判（非 fp32 butterfly）；top1 tie 修正；F10 数据修复；Graph warmup 口径；F04–F07 仍待。`[V16-F01-01..10, V16-F02-01..06, V16-F03-01..04, V16-F08-01, V16-F10-01..07]`

**Q03 — 有新的 384 生成或生产变更吗？** 没有。六个核心 ledger F↔E SHA-256 相同；无 v1.6 全量生成；B0 生产；`selected_v16_final` 派生等于 `selected_v15_native`。`[V16-SCOPE-03, V16-F03-04, V16-F10-03]`

**Q04 — 为什么生产仍是 B0，B1/B2 为什么没采用？** B1 与 R_exact 逐位一致但对我 R_oracle FAIL（25 codes / scale 5.3476e-3 / dequant 7.6851e-4）；B2 对 R_oracle 精确但对 R_exact / replay FAIL；没有候选两边都过；采用需按 F09 全量重生成。`[V16-F01-06, V16-F03-01..04]`

**Q05 — B1 真的在 GPU 上执行了吗？如何证明 dispatch？** 是。clean/audit build；B0 extension 不在 `/proc/self/maps`；设备侧 audit counters 精确匹配：quant blocks 24,000,096 = 2,544×9,434；quant launches 1,028,306 = 109×9,434；GEMV 1,556,610 launches = 165×9,434；静态 16 dot4。`[V16-F01-01..03]`

**Q06 — B1 与 R_exact、R_oracle 的关系及 forced replay？** B1 == R_exact：2310 capture 0/6,164,480；9,435 步 replay top1 1.0 / relL2 0；3 条独立轨迹 29,245 步逐位一致。B1 vs R_oracle FAIL：25 codes（main）/143（extended）、scale 5.35e-3/7.52e-3、dequant 7.69e-4/2.22e-3。`INT8_FORCED_REPLAY=PASS_WITH_SCOPE` 仅 R_exact-vs-B1；B0 vs R_exact 仍 FAIL（0.977424 / 0.059733）。`[V16-F01-04, V16-F01-06/07, V16-F02-03/05]`

**Q07 — R_oracle 是什么？它发现了什么？** 独立精确参考（不 import torch、不调 HIP）：exact integer Sylvester–Hadamard、hcoeff 181/2048、true single RNE、correctly-rounded fp32 scale。它发现 R_exact 的 torch float64→float32→bfloat16 double rounding：2310 capture 上 64 rotated 值 → 25 code 差 / 10 blocks；extended 143 差 / 310 rot / 3 scale blocks。`[V16-F01-05..07]`

**Q08 — double rounding 的规模/影响/根因？** 2310：25/6,164,480 code 差（agreement 0.9999959445，max diff 1）；scale max rel 5.3476e-3，dequant 7.6851e-4 → 2 项 FAIL。extended：143 差，scale 7.51879e-3，dequant 2.21836e-3。例：block 31765（seq 1523, 6.o, transition）一值改 amax，scale 0.0007189653→0.0007228100，16 个 code 变；step 27 的 26.down 也是该机制。`[V16-F01-06/07, V16-F02-01]`

**Q09 — 1/24,657,920 残差是什么？如何定位与消除？** B_p031_c0 / step 3 / 13.down / K=6144 / block 8 / ch 126：R_exact 70、B0 71、B1/oracle 70。exact 0.1342773360584033 距 midpoint 0.13427734375 低 7.69e-9；B0 fp32 butterfly 恰落 midpoint → tie-to-even 取上。B1 消除残差（R_exact vs B1 0/24,657,920）；immediate GEMV 199/2048 差；logits 影响未测。`[V16-F01-08]`

**Q10 — 首个 logit 差是 step 27，是 fp32 butterfly 吗？** 否。step 27 的 layer-26 down_proj block 24 ch 11：exact sum −2.2734374160063453；R_exact 的 f64→f32→bf16 落到 midpoint −2.2734375 → −2.28125；B0 fp32 butterfly 得到 −2.273437261581421 → −2.265625 = R_oracle；scale 0.6897% 变、53/128 codes 变。因果替换恢复 rows 0..33；step 34 第二 trigger。`[V16-F02-01..02]`

**Q11 — B2 的结果与不采用？** 对 R_oracle 0/6,164,480、0 rot diff、126/126；对 R_exact 25 差 / scale 0.005319 / dequant 7.685e-4；vs R_exact forced replay top1 0.973079 / relL2 max 0.061319 / 254 mismatch / 首个 top1 258；性能无回归（interleaved 5.815/5.634 µs 等）→ **NOT ADOPTED**。`[V16-F03-01..04]`

**Q12 — tie correction 是什么？旧 0.961738/step 210 还能用吗？** strict canonical np.argmax：0.9774244833（213/9,435），first 728；旧 0.9617382088（361/9,435）/210 是 top_rows/argpartition tie 排序 artefact，只能作历史值。105 个 equal-max tie；tie-aware 0.9885533 仍 <0.99。`[V16-F02-03]`

**Q13 — 重复性与独立轨迹？** 独立新进程 R/B0/B1 完整 9,435 步 logits SHA 与 primary 同，max abs 0。3 条预注册轨迹（B_p185_c1 3,564；B_p042_c0 12,583；B_p090_c0 13,098）合计 29,245 步，R-vs-B1 top1 1.0、relL2 0.0；只有 R-vs-B1，B0 独立 arm 未跑。`[V16-F02-04/05]`

**Q14 — F10 修了什么？189 / 110 / 55 分别是什么？** 189 = 错误 fallback PER cells（96 c0 + 93 c1；涉及 189/192 行；3 个真 tie）；55 = fallback→native winner flips（不变）；110 = 选择集合对称差的 selected-slot identifiers（55 out + 55 in；交集 137，union 247）。384 fallback + 384 native PER 全部重算；p105 c0 6.354988399071925 / c1 0.9891724671307038。`[V16-F10-01/02]`

**Q15 — RTF cohort 与新数字？cohort 变化是加速吗？** all-384 weighted **0.93815195**、P50 0.910882、P95 1.106166、RTF<1 308/384；v14 selected 0.93122142（160/192）；v15-native 0.92740219（P50 0.904756、P95 1.061447、164/192）；v16-final=v15-native。0.9312→0.9274 是 cohort composition，不是速度。`[V16-F10-03/04]`

**Q16 — Graph 数字（warmup 口径）与边界？** warmup 排除：18 requests / 42,547 AR（9,687+50+32,810）/ 1,152 NAR。19 / 43,701 / 1,216 含 1 warmup，须标注。topk 51/51；AR cap 8/NAR 9；0 eager fallback；hook 级，非硬件计数器；继承 v1.5 instrumented worker（因 B0 未变）。`[V16-F08-01..03]`

**Q17 — 当前正式四指标数值与 Q3O？** all-384：PER 17.755349%、SB 6.709830、MuLan 0.501164、AMC 0.405755；selected-192：8.410751%、6.720979、0.503760、0.409897；CI 见 §4。Q3O 0/384 CANCELLED_BY_USER；只有四指标，`WSB_1920_PASS` / `SELECTED_960_PASS` 的历史 FAIL 保留，不能称五指标。`[V16-WSB-01..03, V16-SCOPE-01/07]`

**Q18 — F04 VAE 的补齐结果？** `[[PENDING-F04: COMPLETE_PAIRING_COUNTS]]`、`[[PENDING-F04: NUMERIC_THRESHOLDS]]`、`[[PENDING-F04: PAIRED_QUALITY]]`、`[[PENDING-F04: GATES]]` — **F04 报告未交付；不得写结果。** `MISSION_STATUS` 四项 VAE 门 = IN_PROGRESS。

**Q19 — F05 ASR batch/环境隔离结果？** `[[PENDING-F05: BATCH_1_2_4_8]]`、`[[PENDING-F05: ENV_ISOLATION]]`、`[[PENDING-F05: GATES]]` — **F05 报告未交付；不得写结果。** 两门 = PENDING。

**Q20 — F06 异常审计、F07 消融与当前门判定/发布建议？** F06 `[[PENDING-F06: ANOMALY_ENUMERATION]]` 等（IN_PROGRESS）；F07 `[[PENDING-F07: SAMPLES]]` 等（PENDING）。当前临时门见 §6：9 PASS / 1 PASS_WITH_SCOPE / 1 FAIL_UNRESOLVED / 6 IN_PROGRESS / 6 PENDING；`INT8_NUMERICAL_QUALIFICATION=NO_GO`；`FOUR_METRIC_SCIENTIFIC_VALIDATION=PASS_WITH_SCOPE`；`ENGINEERING_BLOG_READY=PENDING`；`AMD_EDITORIAL_REVIEW_READY=PENDING`；`FULL_FIVE_METRIC_WSB=NOT_COMPLETED`。**建议：等 F04–F07 与 v1.6 FINAL_ACCEPTANCE 后再定稿；不得把本稿当最终验收。**

## 8. 不一致与交接提醒（详见 `v16_pending_inputs.md` §7）

- `F/FINAL_ACCEPTANCE.json` 仍是 v1.5 基线（18 门），没有 v1.6 FINAL_ACCEPTANCE；本稿只把 `MISSION_STATUS.json` 当 provisional。
- F 根目录的 `FINAL_REPORT_ZH.md`、`TECHNICAL_BRIEF_EN.md`、`BLOG_CLAIMS.md` 等仍是 v1.5 快照；未被本稿覆盖；最终由 lead 替换。
- 门词汇从 v1.5（18 门）换到 v1.6（23 门）；不要把两套混在同一表。
- `INT8_FORCED_REPLAY=PASS_WITH_SCOPE` 仅 R_exact-vs-B1；不得写成 B0 通过。`INT8_ACTIVATION_NUMERICS` 也不是普通 FAIL 文案，而是 `FAIL_UNRESOLVED_REFERENCE_INCONSISTENCY`。
- `ENVIRONMENT_IDENTITY=PASS` 是 provisional，`ENVIRONMENT_LOCK.json` 注明未做 v1.6 fresh 8/8。
- 状态叙述里仍写 “F11 figures2/3/4/12” 与 “F06 cap8192/contextfill no fix”，均落后于文件系统/任务状态；以文件和报告为准。
- F10 `selected_v16_final` 派生等于 v15-native；如生产变更须重导。F08 继承证据要求“若生产变更则重跑”。
- v1.5 旧句（B1 未跑、0.961738/step 210、1/24.66M 未定位、旧 fallback PER 单元格、旧 RTF selected 列）已被 V16 claim 取代；只能作为历史引用。
- F07 的 v1.5 F10 baseline 不能当 v1.6 F07；v1.6 扩展组未交。

## 9. 证据入口（F 相对路径）

| 证据 | 内容 |
|---|---|
| `V16_F01_B1_RESULTS.md` | B1 构建/执行/数值/重放/计数器 |
| `V16_F01_REFERENCE_REPORT.md` | R_oracle 设计、2310 capture、126 matrix、残差 |
| `V16_F01_REFERENCE_EXTENDED.md` | 24.66M extended、残差定位、传播 |
| `V16_F02_DIVERGENCE_REPORT.md` | step 27、tie 修正、repeatability、3 条轨迹 |
| `V16_F03_B2_REPORT.md` | B2 与 NOT ADOPTED 决定 |
| `V16_F08_GRAPH_REPORT.md` | warmup-excluded graph 复算 |
| `V16_F10_REPORT.md` | F10 修复、cohort、validator、C1–C8 |
| `analysis/f01_v16/`, `analysis/f01_ref_v16/`, `analysis/f02_v16/`, `analysis/f03_v16/`, `analysis/f08_v16/`, `analysis/f10_v16/`, `analysis/f11_v16/figures/`, `analysis/f11_v16/chart_data/` | 原始/汇总数据、脚本、图 |
| `analysis/f11_v16/drafts/v16_blog_claims_draft.md` | V16-* claim ledger |
| `analysis/f11_v16/drafts/v16_pending_inputs.md` | pending 权威表 + 不一致清单 |

*本文件是 F11 草稿，不是最终验收，也不是 AMD 或作者背书；F04–F07 及 v1.6 FINAL_ACCEPTANCE 尚未交付。*
