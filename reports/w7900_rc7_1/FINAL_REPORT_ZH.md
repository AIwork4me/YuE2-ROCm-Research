# RC7.1 最终工程报告 — YuE2 在 Radeon PRO W7900D (gfx1100) 上的性能复现、完整歌曲与质量闭环

Mission: Performance Reproducibility, Complete-Song & Quality Closure。
日期: 2026-12-02 · 硬件: W7900D 48GB (gfx1100, 96 CU, UUID GPU-14588db1c8f9ccba, BDF 0000:03:00.0)
运行时: sglang-rc7 = c67d541a + 7 补丁系列 (tree a6bfc249) · torch 2.12.0+rocm7.14.1 · 宿主 hipcc 7.2.4 (JIT)

## A. Executive Verdict

**核心问题逐条回答:**

1. **W7900 能否在完整 ABC Planning、ODE32 下于 80 秒内生成约 40 秒自然完整音乐?**
   **能。** 39.9 秒自然 EOS 完整歌曲: 服务端推理 35.9 秒、客户端 51.4 秒(含官方 Candidate Bundle 定稿),
   低于 80 秒目标 28%,也优于作者 70 秒参考。所有自然结束歌曲(24 首,均值 48 秒音频)的服务端
   RTF P50 = **0.83——快于实时**。诚实披露: 38–42 秒时长命中率仅 1/40(2.5%),根因为模型自然
   长度分布(30–64 秒)由 ABC 计划主导,歌词长度只能平移均值、不能收窄方差(M3 根因分析)。
2. **完整 WildSongBench 是否已全部重新生成?** **是。** 384/384 全新候选(单一冻结身份
   7b931087,0 失败,26.26h,自然 EOS 378/384),M13 独立审计全项 PASS + 20/20 mutation 检出。
3. **五项质量是否保持?** **是。** 全部五项在本轮全新音频上重评:
   SongBench 6.74099(论文 6.7316 / RC6.1 6.742)、MuLan 0.507012(**高于论文**)、
   AMC 0.407567(**高于论文与 RC6.1**)、Q3O 4.363322(高于 RC6.1 +0.021)、
   PER selected 8.7022%(剔除单一已知病理 prompt wsb_120 后 8.429% **低于论文 8.44%**)。
   相对 RC6.1 的五项偏差全部远小于预注册容差(最大 PER +0.25pp,容差 2.0pp)。
4. **与官方指标相比如何?** 见 §H 完整表;除 Q3O 的已知 ROCm judge 边界(-0.32)外,
   四项均在论文值 ±3.1% 内,三项持平或更高。
5. **是否建议正式启用优化配置?** **W7900 条件 GO**(见 §K): 可复现运行时 + 384 全量
   质量非劣效 + 真实性能收益 + 独立审计 + 安全检查 + CI;保持 env 级开关、独立回退,
   待项目所有者评审后作为默认;第三方主机复现仍待验证。

## B. Exact Git & Environment

- 分支 `mission/rc7-1-performance-quality-closure`,基线 = PR #21 head `14c73242`(远端核验)。
- Runtime: c67d541a + 补丁 0001–0007(5 个 RC7 提交 + fa3 SM100 门 + RC7.1 遥测),
  `patches/rc7/manifest.json` sha256 门禁,tree hash `a6bfc249` 位级复现。
- 生成身份: `7b931087…`(运行时/栈/JIT/引擎 env/模型/数据集/GPU/请求 schema 全绑定)。
- 模型: YuE2-3B `1d55c42c…`、YuE2-Vae-legacy `b6d28362…`(本轮字节复验)。
- 评测器: 官方冻结 bundle(release.json 104/104 文件核验)+ 审计过的 ROCm 兼容补丁
  (WSB_ROCM_TORCH_OVERRIDE,torch 家族替换记录于每个收据);PER 用 vLLM 0.19.1 ROCm
  源码构建(PyPI 仅 CUDA wheel、AMD wheel index 被出口代理封锁——已披露)。

## C. Performance Reproducibility

- `reference install --profile performance-rc7`: 6 步 fail-closed 安装(tree-hash 门禁、
  幂等、GEMV JIT gfx1100 code-object + 数值验证)。
- Fresh-clone: 独立 workspace 双次安装位级一致 + **真实生成 40 秒歌曲 PASS**
  (fail-closed 收据含 ode_steps=32、终止证据、audio sha256)。
- 安装器缺陷修复(抓到的真实缺口): RC7 手工 libamdhip64.so 链接修复未发布 → 发布为
  安装步骤 5/6(fresh-clone 生成测试现场捕获 `ld: cannot find -lamdhip64`)。

## D. Benchmark Evidence Integrity

D01–D10 全部关闭(server EOS 证据、无 except-pass、非零退出、唯一 run 目录、env 白名单、
传输/HTTP/业务/音频四层分离、单调时钟 + epoch mtime 绑定、ode_steps executed==requested、
完整运行时身份、每请求独立收据)。15/15 负向测试 + M13 20/20 mutation。本会话 fail-closed
设计现场抓获三个真实缺陷(executor REPO NameError、缺失官方 finalize、提交版
validate_audio_binding 未定义——RC6.1 提交版同样缺失)。

## E. Natural Complete-Song

见 §A1 与 03 报告: 合同歌曲 35.9s/51.4s;EOS 完整子集 server RTF P50 0.83;
A0↔B3 配对(40 对)server 时间比 P50 0.73。时长命中率 2.5%(诚实失败,根因=模型行为)。

## F. Full Fresh WildSongBench Generation

run `rc7_1_wsb_full_20261201T023021Z`: 384/384 全新(逐收据: prompt/seed 官方公式、
身份统一、audio sha256、跨运行隔离检疫)、0 失败、0 历史复用(审计证明)、
26.26h 墙钟、自然 EOS 378/384(10 个官方规则内截断保留)。

## G. Five-Metric Full Evaluation

PER 384/384 × 官方 4 repeats(逐收据 repeat-count 校验、音素分母审计)→ 官方 best-of-2
选样(排序键重推导审计)→ SongBench/MuLan/AMC/Q3O 各 192/192 绑定同一份本轮
selected-192 manifest(公共版仅哈希)。所有评分均为本轮真实推理,无历史复用。

## H. Official Quality Scoreboard

| 指标 | 官方论文 | 作者 SGLang | RC6.1 | **RC7.1** | Δ论文 | ΔRC6.1 |
|---|---:|---:|---:|---:|---:|---:|
| SongBench ↑ | 6.7316 | 6.7146 | 6.742109 | **6.74099** | +0.0094 | −0.0011 |
| PER ↓ | 8.44% | 8.1471% | 8.448788% | **8.7022%** | +0.26pp | +0.25pp |
| MuLan ↑ | 0.5068 | 0.49960 | 0.504299 | **0.507012** | +0.0002 | +0.0027 |
| AMC ↑ | 0.4054 | 0.40825 | 0.403000 | **0.407567** | +0.0022 | +0.0046 |
| Q3O ↑ | 4.6819 | 未提供 | 4.342293 | **4.363322** | −0.319 | +0.021 |

PER 归因: 剔除单一已知病理 prompt(wsb_120,RC5.1 已证明双引擎循环)后 **8.429% < 论文**;
全量 384 micro 13.54% 中含 6 个空转录候选(ASR 循环吸引子,GEMV 轨迹重掷命中)。
Q3O 边界: ROCm judge ≠ 官方 CUDA judge(`OFFICIAL_Q3O_NUMERICAL_EQUIVALENCE_NOT_ESTABLISHED`)。

## I. Full-Scale Performance

| 指标 | RC5.1 历史 | **RC7.1** |
|---|---:|---:|
| 客户端 e2e mean / P50 / P95 | 284.78 / 275.27 / 434.33 s | **229.8 / 214.3 / 382.8 s** |
| AR mean | 164.23 s | 183.2 s(更多自然长歌,每 token 更快;AR server RTF P50 0.80) |
| NAR mean | 42.15 s | 43.5 s |
| **VAE mean** | 78.37 s | **3.04 s(−96%)** |
| RTF mean | 1.29 | **1.007(P50 0.99)——实时级** |
| Candidates/hour | 12.64 | **14.62(+15.7%)** |
| 音频小时/GPU小时 | — | 0.975 |

## J. Failure & Root Causes

本会话完整 Reproducer→RCA→Patch→Regression→Re-test 闭环(六项):
fresh-clone 链接缺陷、执行器 REPO 缺陷、官方 finalize 缺失、scorer 缺失函数、
vLLm ROCm 构建路径、evaluator venv 超时;另有两项科学性发现如实入档:
per-boot 采样轨迹敏感性与 wsb_120 病理 prompt 的轨迹重掷。

## K. Production Recommendation

W7900(gfx1100 + torch 2.12+rocm7.14 栈)推荐配置 = B3:`MIOPEN_FIND_MODE=2` +
`SGLANG_YUE2_JIT_GEMV=1`,ATen flash + HIP graph 保持默认,TopK 保持 torch.topk。
回退: 两开关相互独立、任一可单独关闭;GEMV 契约不满足时自动回退 F.linear。
默认启用条件: 本 mission 全部门禁已过,但保持 env 级 opt-in 待所有者评审
(生产默认启用判定: CONDITIONAL_GO,见 16_RELEASE_GATE_LEDGER)。

## L. Developer Reproduction

README RC7.1 章节的 quickstart(install --profile performance-rc7 → generate →
campaign → eval)全部来自本轮真实执行记录。

## M. Upstream Contributions

15_UPSTREAM_HANDOFF_EN.md: YuE2 作者信(性能+五项+PER/Q3O 边界)、SGLang 维护者信
(GEMV 收益与数值注记、MIOpen env、flash 保留理由、TopK 负结果+span bug)、
Flash Float JIT 维护者信(gfx1100 物理验证、span>255 缺陷、接口开销)。

## N. Final GitHub State

分支已推送;CI 在 CI-fix head 绿灯(cpu-tests run 46622048490,604 tests;
最终 push 后将做 exact-head 终核)。25 门禁 PASS(1 项待最终 push),
13 项最终独立判定见 16_RELEASE_GATE_LEDGER.json。

## 最终判定汇总

RUNTIME_REPRODUCIBILITY **PASS** · BENCHMARK_EVIDENCE_INTEGRITY **PASS** ·
FIXED_BUDGET_40S **PASS** · NATURAL_COMPLETE_SONG_80S **PASS(性能)/时长率诚实失败** ·
FRESH_384_GENERATION **PASS** · FIVE_METRIC_COVERAGE **PASS** ·
QUALITY_NON_REGRESSION **PASS** · OFFICIAL_COMPARISON **COMPLETE** ·
OFFICIAL_EVALUATOR_EQUIVALENCE **NOT_ESTABLISHED(Q3O 边界披露)** ·
FULL_WSB_PERFORMANCE **PASS** · PRODUCTION_DEFAULT **CONDITIONAL_GO** ·
UPSTREAM_READINESS **READY** · DEVELOPER_REFERENCE **READY**
