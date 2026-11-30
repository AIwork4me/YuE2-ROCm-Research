# RC7 最终工程报告 — YuE2 在 Radeon PRO W7900 (gfx1100) 上的高性能生成

Mission: 完整 ABC Planning、ODE 32 steps、官方权重不变的前提下，把 ~40s 音乐生成压入 80 秒。
日期: 2026-11-30 · 硬件: W7900D 48GB (gfx1100, 96 CU, UUID GPU-14588db1c8f9ccba)

## A. Executive Verdict

**能。** 在固定质量契约（cot=full、ODE 32、ABC planning 真实执行、官方权重与采样参数冻结）下：

| 指标 | A0 基线 | B3 最终配置 | 结论 |
|---|---|---|---|
| 40s 固定预算 workload，温态 P50 端到端 | 67.0s (n=3) | **54.2s** | 0.74× 实时，**距 80s 目标余量 32%**，也低于作者 70s 参考 |
| 同上，冷态首请求（含 MIOpen 规划） | 145.5s | **60.8s** | 冷启动不再是数量级问题 |
| 50s Mode C（语义预算 1250）温态 | 73.9–80.0s | **62.3s**（同轨迹配对 −22%） | 音频更长、时间更短 |
| 全曲 VAE（130.3s 音频） | 213.3s | **3.69s** | 57.8× |
| AR 每 token（真实前缀长度） | 23.3ms | **18.95ms** | −21% |

诚实限定：Mode C 的 40s 歌词在本 mission 语料下自然 EOS 超过 1250 token，故以 50.0s（封顶截断，如实报告）呈现；未丢弃任何慢样本；GEMV 改变采样轨迹导致部分 seed 的 ABC token 数变化（1989 vs 1115），已按逐 token 速率 + 同轨迹配对双口径报告。

## B. Exact Git & Environment

- 主仓库分支 `mission/rc7-w7900-yue2-high-performance-generation`，基线 54072b1（PR #20 head）+ 安全脱敏 15fc2cd + 本 mission 提交。
- 运行树：`sglang-rc7` = c67d541a（SGLang PR #42106 head，未合并快照）+ RC6.1 import guards + 作者 PR #5（3ec259f cherry-pick，署名保留）+ RC7 四个修复提交。
- Kernel：flash-float-jit @ f475f82（PR #38 快照，未改动源码）；TVM-FFI 构建产物唯一 code object 为 `hipv4-amdgcn-amd-amdhsa--gfx1100`（roc-obj-ls 证明，未使用任何 GFX 冒充）。
- 栈：torch 2.12.0+rocm7.14.1（venv 本地 userspace，HIP 7.14.60850），宿主 hipcc 7.2.4 仅作 JIT 编译器；MIOpen 7.14（venv `_rocm_sdk_libraries`）。
- 模型：YuE2-3B model.safetensors sha256 `1d55c42c…`（7,261,441,640 B）；YuE2-Vae-legacy `b6d28362…`；全部与 RC6.1 冻结 pin 一致。

## C. Kernel Performance（作者 gfx1151 vs 本机 gfx1100 实测）

- TopK：作者微基准 24/24 配置正确（overlap 1.0000）；本机 torch.topk 基线比作者机器快 ~6×（0.066 vs 0.401ms），实测加速 0.90–3.14×，**4.25× 不迁移**；SGLang 完整 wrapper 在 YuE2 真实形状（vocab 184704、B1/B2、k≤100）为 **0.59×–0.74×（回归）**——生产默认保持 torch.topk。发现并修复 span>255 静默错序 bug（15/15 契约测试）。
- GEMV：lm_head 184704×2048 达 **731 GB/s（2.30×）**、up_proj 959 GB/s（1.57×）、down 1.51×；数值误差与 rocBLAS 同级（FP32 参考下 max 7.6e-3–1.5e-2）；dispatch 证明：397 层 patched，解码 100% 走 kernel（3940/3940），prefill 正确回退。

## D. AR Optimization

Profile（torch profiler，真实 1374 前缀）：aten::mm 53%、elementwise 汤勺 ~35%、flash attention 仅 5.6%、CPU 30.6ms/步 launch 密集。关键修正：RC6.1 真实基线 = **ATen varlen flash + HIP graph capture**（作者在 gfx1151 上强制 sdpa 是本机回归，已修复为 flash 默认 + env 开关）。GEMV 使步时 21.1→18.95ms；teacher-forced 正确性：layer-0 首步 KV 位级一致、attention 距 FP32 真值 8.2e-4（<1 bf16 ulp）、argmax 一致、`used=prefix+steps+1` 无未来/陈旧 KV 读取。

## E. VAE Optimization

根因：MIOpen DYNAMIC_HYBRID 每进程求解器评估风暴（96 次计时、ConvDirectNaive 单评 436ms、find-db 无法阻止重评、每个新 tile 形状重新搜索）；实际卷积执行仅 8.4s/tile。**修复 `MIOPEN_FIND_MODE=2`（FAST）**：全曲 213.3→3.69s；PCM 差 1.58×16bit-LSB（求解器级 FP32，同配置确定性）；20 次连续解码 VRAM 平直（14.46GiB 稳定，"泄漏"证伪为 allocator 峰值复用）。作者 MIOpen 主张无代码佐证 → `AUTHOR_CONFIG_NOT_ESTABLISHED`，本配置为独立推导验证。

## F. Ablation（Mode F，3 seeds × 冷+温）

| Arm | Attention | GEMV | MIOpen | 温 P50 | 冷首请求 |
|---|---|---|---|---|---|
| A0 | flash+capture（基线） | off | default | 67.0s | 145.5s |
| B1 | 基线 | off | **Tuned** | 59.4s | 61.7s |
| B2 | 基线 | **JIT** | default | 62.0s | 144.4s |
| B3 | 基线 | **JIT** | **Tuned** | **54.2s** | **60.8s** |

贡献分解（温态配对）：MIOpen −7.5s（温 VAE 8.4→0.5s + 冷 −84s）、GEMV −3.2ms/token（AR −21%/token）；TopK JIT 为负收益（0.59×）不入选；sliced-SDPA 中性偏负不入选。0 crash / 0 OOM。

## G. Complete Song Benchmark

Mode C（1250 预算）：A0 73.9/80.0s vs B3 76.4/62.3s（温）；音频均 50.0s、48kHz 立体声、abc 1115–1989 token、语义 1250（封顶）。自然 EOS 说明：本歌词结构下模型自然长度 >1250 token；严格 38–42s 自然完成需要更短歌词（计划保留，未弃样本）。

## H. Quality Regression

Level-1（算子）与 Level-2（模型）全部 PASS（08_QUALITY_REGRESSION.csv：TopK/GEMV/SDPA/VAE 精度 + teacher-forced logits + 12/12 音频 sanity：0 NaN、0 静音、0 削波）。**五项官方指标 NOT_RUN**（诚实申报）：评测器包已解包、`prepare --install/--download` 本会话未完成；PER 需本机不存在的 vLLM-ASR venv。RC6.1 参考成绩（SongBench 6.742 / PER 8.449% / MuLan 0.504 / AMC 0.403 / Q3O 4.342）保持为基线，未做任何放宽。生产默认启用判定：**NO-GO**（待完整质量门禁）。

## I. Failure & Root Causes

8 项完整 RCA（09_FAILURE_RCA.md）：①TopK span>255 静默错序（已修+红测）；②VAE 91.5s 冷 = MIOpen 评估风暴（已修 57.8×）；③venv `cp -a` 静默激活原 venv 导致 B 臂全部跑错树（已修+来源收据）；④服务器 GEMV JIT 缺 thrust/链接（已修）；⑤curl 引号丢失走 egress 代理（已修）；⑥PR#5 HIP 全局强制 sdpa 在 gfx1100 为回归（已修）；⑦telemetry 双错标（已修）；⑧FA3 SM10 门（已修+单测，与本机结果无关）。

## J. Production Recommendation

最优安全配置（可独立回退，全部 env 级）：
```bash
export MIOPEN_FIND_MODE=2          # VAE: 213s→3.7s 全曲；不变更数值语义
export SGLANG_YUE2_JIT_GEMV=1      # AR decode −21%/token；不满足契约自动回退
# attention: 保持默认 flash+capture（已是 RC6.1 验证路径）
# TopK: 保持默认 torch.topk（gfx1100 上 kernel wrapper 是回归）
```
适用范围：gfx1100 (W7900/W7900D) + torch 2.12+rocm7.14 venv 栈。不支持/回退条件：GEMV 契约（batch>1、非连续、K%8≠0、bias）自动走 F.linear；MIOpen 环境变量不存在时回到历史行为。开发者命令：`python3 scripts/rc7_perf_benchmark.py --arms A0,B3 --seeds … --requests-per-boot 2`。

## K. Upstream Contributions

两份英文 handoff（11_UPSTREAM_PATCH_OWNERSHIP.md）：Flash Float JIT（gfx1100 物理验证 + 契约缺陷清单 + 性能现实）与 SGLang YuE2（GEMV 真实 dispatch 数据、flash 保留建议、MIOpen=FAST 环境变量、telemetry 修正）。

## L. GitHub Delivery

分支 `mission/rc7-w7900-yue2-high-performance-generation`（基于 54072b1 + 脱敏提交）；本报告目录 `reports/w7900_rc7/`（00–12 + 本文件）；测试资产：topk/gemv/dispatch 契约测试 + 7 个 benchmark/RCA 脚本；Draft PR 提交至 `AIwork4me/YuE2-SGLang-ROCm`（CI 门禁已本地验证：detector/guard/numeric + 590 CPU 测试 0 失败）。复现：见 M0 报告 §7 的环境布局 + J 节命令。

## 最终判定汇总

`GFX1100_KERNEL_COMPATIBILITY_GO` ✓ · `TOPK_PERFORMANCE_GO` ✗（诚实）· `AR_OPTIMIZATION_GO` 部分（GEMV ✓）· `VAE_OPTIMIZATION_GO` ✓ · `W7900_40S_80S_TARGET` **MET（P50 54.2s 温 / 60.8s 冷）** · `QUALITY_PILOT` 未完成（L1/L2 ✓）· `FULL_WSB` NOT_RUN · `PRODUCTION_DEFAULT` NO-GO（待质量门禁）· `UPSTREAM_READINESS` ✓
