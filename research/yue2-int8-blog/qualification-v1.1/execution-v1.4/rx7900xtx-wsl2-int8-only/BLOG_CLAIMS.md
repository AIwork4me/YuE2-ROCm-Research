# BLOG_CLAIMS — 逐条主张、证据、状态和可写/禁写边界

**快照：** 2026-12-25T01:11Z；**campaign:** `YUE2-INT8-1.4-RX7900XTX-WSL2-B`。  
状态图例：**PASS** = 本机 v1.4 证据支持；**FAIL** = 按预注册门槛不通过；**PENDING** = 未完成/不得写结论；**CALIBRATION** = 只作跨平台历史对照，不计入 v1.4 分母；**REJECTED** = 已证伪/不能写。

| ID | 主张（可写入博客的版本） | 证据 | 状态 |
|---|---|---|---|
| C01 | 本机 GPU 为 AMD Radeon RX 7900 XTX（gfx1100，48 CU，25,728,102,400 B，23.96 GiB；非 W7900D） | `evidence/ENVIRONMENT_VERIFICATION.json`；`evidence/preflight_full.json`；`hardware` | PASS |
| C02 | 使用隔离 ROCm 10.1.0 / HIP 7.16.26385 / torch 2.14.0+rocm10.1.0 / Triton 3.8.0+git669b31ac；无旧 ROCm 7.2.4 库加载 | 同上 + `/proc/self/maps` 记录 | PASS |
| C03 | 本机是 Windows 11 + WSL2 Ubuntu 24.04，仅已 `/dev/dxg`，无 `/dev/kfd`；GPU 访问需 SONAME 链接修复 | preflight、ENVIRONMENT_VERIFICATION、`activate_rocm101.sh` | PASS |
| C04 | 发布 INT8 H128 delta 只量化 AR decode 的 165 个线性层；165 个 weight_int8 + 165 weight_scale；prefill/lm_head/V/down(9,16,17)/NAR/VAE 不量化 | 本机 `quant_config.json` + safetensors 读 keys；identity `patched_modules=165`、`keep_bf16` | PASS |
| C05 | 真实 dispatch 是 fused `quantize_act_h128` + `gemv_int8_block_kernel`（不是只设 env） | identity `quant_dispatch.mode=fused, fused=true, symbol=quantize_act_h128, extension_name=yue2_int8_block_gemv_12c4e7fc6b19df56` | PASS |
| C06 | 本次编译的 gfx1100 设备码含 16 条 `v_dot4_i32_i8`，两个 kernel 符号存在 | `evidence/isa/INT8_ISA_VERIFICATION.json`（object sha `7289797e…`，device `62b4d39c…`，so `37dacb4b…`） | PASS（静态） |
| C07 | 原生 ATen FlashAttention 接受非空 `seqused_k`；P0 与正式响应均为 attention=flash | `ENVIRONMENT_VERIFICATION.json::native_flash_attention_seqused_k`（0.004307、tail leak 0.0）；`generation_runs_B.jsonl` | PASS |
| C08 | 24GB 门控补丁 0003：NAR active velocity shape 限 1、AR idle session 全局限 1；shape-switch 可淘汰后重捕获 | `patches/0003…` `479a184f…`；P0 shape-switch captures=4/evictions=3/fallbacks=0；`VRAM_24GB.md` | PASS（P0 范围） |
| C09 | P0 稳态 4 条同形，峰值稳定：reserved 18.16/18.14/18.11 GB；不线性增长 | `evidence/probes/p0-steady/` | PASS（P0 40.96s 探针） |
| C10 | 前 4 条正式候选均 EOS/EOS：p187 c0 275.40s/279.92s、c1 339.25s/309.56s、p059 c0 198.99s/236.88s、c1 209.62s/239.52s | `generation_runs_B.jsonl`（4 rows）；`evidence/probes/*windows_memory.json` | PASS（仅这 4 条，不是 384） |
| C11 | 4 条正式候选合计客户端 RTF 0.9600（sum wall 1023.26s / sum audio 1065.87s）；逐条 0.9839/1.0959/0.8400/0.8752 | 由 `generation_runs_B.jsonl` 直接计算 | PASS（描述性，n=4） |
| C12 | 24GB 下长曲峰值超过专用显存：B_p187_c1 torch max reserved 25,790 MiB、Windows committed 28.66 GiB/shared 5.88 GiB；B_p187_c0 23,170 MiB/ded 23.42 GiB/shared 2.54 GiB | `evidence/probes/formal_b187_pair_windows_memory.json` + server log | PASS（负结果，必须写） |
| C13 | “纯 24 GB 显存驻留”/“所有长曲都可驻留 24 GB” | 与 C12 冲突 | **REJECTED**（不能写） |
| C14 | 新采激活 numerics：dequant rel L2 max 0.00151846 > 1e-4 → NUMERICS 不通过；不是无损 | `NUMERICS.md`；`evidence/performance/activation_numerics.json` | **FAIL**（按门槛） |
| C15 | 同一量化输入下 165/165 模块 GEMV exact agreement=1.0，rel L2=0.0 | 同上 `gemv_same_quant_input` | PASS（同输入算术，不是防损） |
| C16 | “INT8 H128 无损/音质非劣/同机 BF16→INT8 加速比” | 无新 A 臂；NUMERICS FAIL；未做同机 BF16 对照 | **REJECTED/PENDING**（不能写） |
| C17 | 官方评测 5 指标/全量 384/1536 ASR/1920 值/192 选优” | 当前 4/384 生成；评分未完成（见 STATUS/score 输出） | **PENDING**（到齐前不能写数字结论） |
| C18 | Q3O 30B 24GB 全长评分方案 | placement/receipt 未做；H 的 34/14 与 44.21 GiB 不可继承 | **PENDING** |
| C19 | 原生 ROCm vLLM ASR | 未验证；ASR 冻结为冻结评测器的 `transformers-rocm-fallback` | **NOT VERIFIED / 不写 native** |
| C20 | B4-Safe 的 rows=1 GEMV 是“已经激活的 INT8 路径” | `B4_SAFE_REVIEW.md`：B4-Safe BF16-only；locked INT8/ BF16 kernels 都 kRowsPerWarp=4；v1.4 未设 ROWS1/FUSED_GEMV env | **REJECTED**（H 文字需更正） |
| C21 | p059 c0/c1 的 FLAC/PCM24/帧数/token 与 H 旧记录逐位相同 | `evidence/probes/p059_h_calibration_comparison.json` | CALIBRATION only（不计 v1.4 分母） |
| C22 | p059 墙钟 199.0/209.6s 比 H 230.8/234.8s 快 → “v1.4 加速了” | 非控制实验；同机可比性不足 | **不能作加速比结论** |
| C23 | PR #55 从 REF 之后有可采纳代码修复 | `PR55_DIFF_AUDIT.md`：全部变更仅在 H 的 v1.3 数据/状态；无代码/协议修改 | 无新修复可继承；锚定 REF c6a5d2a6 |
| C24 | WDDM shared memory 被观察到；不能把它并入 dedicated | Windows 1Hz adapter counters；VRAM 表 | PASS（观察） |

## 写作时禁止使用的句子（清单）

- “YuE2 在 24 GB 显卡上可以无损运行/无损量化。”
- “24 GB 显存完全够用 / 全程不溢出。”
- “本机 INT8 比 BF16 快 X 倍 / 质量不下降。”
- “全量 WildSongBench 已完成 / PER 为 … / Q3O 为 …”（在 `generated=384` 且五指标+选优全齐前）。
- “已使用 native ROCm vLLM 跑 ASR。”
- “B4-Safe rows=1 已启用。”
- “所有加速技术均已验证生效”（AR replay hooks、fresh VAE tolerance、Q3O 等仍未复验）。
- “已上传/已合并/已被 AMD 或作者认可。”

## 之后才可能解锁的主张

待评分补齐后：五个指标/选优的 v1.4 数值、聚合 PER、bootstrap 区间、coverage 与 conclusion，必须以 `candidate_scores_B.csv`/`selected_192_B.csv` 的生成为准；任何新数字需新增一行到本文件并附 sha256，不能改口径。


## 2026-12-26T20:55Z 最新计分主张（384/384；4/5 指标；仍非全量 WSB）

| ID | 主张 | 证据 | 状态 |
|---|---|---|---|
| C25 | 384/384 候选的 4 指标完成、1536 个 ASR repeats、192 条选优 | SCORING_RESULTS_LATEST.md；candidate_scores_B.csv、selected_192_B.csv、asr_repeats_B.jsonl、metric_results_B.jsonl；analysis/recomputed_scores_summary_v14.json | PASS（仅 384 条/192 prompt，非全量） |
| C26 | 选优 192 条：micro PER=17.4069%、mean SongBench=6.716364、MuQ-MuLan=0.504464、AllMusicCaps=0.410076；Q3O=PENDING | analysis/recomputed_scores_summary_v14.json | PASS（描述性 n=192；不外推） |
| C27 | ASR 截断 repeats 所在：B_p012_c0、B_p012_c1、B_p021_c1、B_p042_c0、B_p045_c0、B_p053_c0、B_p056_c1、B_p066_c0、B_p088_c1、B_p090_c0、B_p090_c1、B_p101_c1、B_p103_c1、B_p105_c0、B_p105_c1、B_p124_c0、B_p151_c1、B_p164_c0、B_p173_c0、B_p187_c1；各 4/4，finish_reason=length，4096 tokens，保留未删 | asr_repeats_B.jsonl | PASS（观测事实；非技术坏行） |
| C28 | ASR 后端全部 1536 repeats 为 transformers-rocm-fallback，非 native vLLM | asr_repeats_B.jsonl | PASS（如实披露；NATIVE_PER 仍未过） |
| C29 | 全量 1536 ASR / 1920 指标 / 192 选优 / Q3O 已完成 | 实际 1536 / 1536 / 192 / 0 | **REJECTED**（全量仍 PENDING） |


## Q3O 24 GB capacity probe (2026-12-27)

Measured free VRAM 23.26 / 23.96 GiB (torch.cuda.mem_get_info). The frozen planner chooses 13 resident / 35 streamed layers in both layered and hybrid modes; streamed expert weights are 39.38 GiB, above host MemTotal 23.47 GiB, MemAvailable 22.4 GiB and 64 MiB memlock. **Q3O 24GB placement is NOT FEASIBLE with the frozen engine**; Q3O stays 0/PENDING (not zero-filled). 1536/1920 candidate metric values (4 of 5); 192 selected prompts use four metrics only. Details: analysis/Q3O_24GB_CAPACITY_PROBE.md and analysis/q3o_capacity_probe_24gb.json.
