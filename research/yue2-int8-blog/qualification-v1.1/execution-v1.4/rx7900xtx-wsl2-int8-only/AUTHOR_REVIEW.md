# AUTHOR_REVIEW — 给 YuE2 作者与 AMD 审阅者的问题、证据和待确认项

**送审稿，2026-12-25 快照。** 我们不是以 AMD 或作者的名义发布；没有创建 PR #55 更新、没有远端推送、没有合并或上传。  
**本机运行身份：** `YUE2-INT8-1.4-RX7900XTX-WSL2-B`（Windows 11 + WSL2 + RX 7900 XTX + 隔离 ROCm 10.1.0，B-only）。  
**证据入口：** `EVIDENCE_INDEX.md`、`PREREGISTRATION_WSL2.json`、`SCOPE.md`、`STATUS.json`、`BLOG_CLAIMS.md`。

## 1. 本次独立做了什么

- 从 `c6a5d2a6`（REF）建立独立分支 `validation/yue2-int8-blog-rx7900xtx-wsl2`，未追随 PR #55 的滚动数据更新；审计确认 REF 后 PR HEAD 的改动只在 H（v1.3）的生成/评分数据与 state，无代码或协议修复，因此无需采纳（见 `PR55_DIFF_AUDIT.md`）。
- 在本机新装隔离 ROCm 10.1.0 / PyTorch 2.14.0+rocm10.1.0，解决 WSL2 的 unversioned `librocdxg.so` 加载回退问题（`sdk_links` + LD_LIBRARY_PATH；无旧 7.2.4 库）。
- 用 H 的 0001/0002 补丁 + 新 0003 capacity 补丁（`479a184f…`），进行源树/运行时/hash 绑定；新采 P0、shape-switch、4 条正式候选、fresh INT8 numerics、ISA 反汇编和 Windows 显存 1Hz 采样。
- 两件事改变了 H 表述：
  1. **B4-Safe 的 rows=1 归属需更正**（见 §3）。
  2. **24 GB 下长曲第二候选依赖 WDDM 共享回填**（见 `VRAM_24GB.md`），不能写纯 24 GB 驻留。

## 2. H128 量化与实现：希望作者确认的点

本机独立核查：

- `YuE2-3B-INT8-H128` delta：165 个 `weight_int8` + 165 个 `weight_scale`（330 tensors）；`quant_config.json` 165 条 `tensors`。
- `keep_bf16 = ["*.v", "16.down", "17.down", "9.down"]`，`lm_head = bf16`；scope 为 AR decode 线性层；prefill 仍 BF16。我们没有修改这一约定。
- 165 patched modules 在真实 server identity 中匹配；`quant_dispatch.mode=fused`，`symbol=quantize_act_h128`，extension `12c4e7fc6b19df56`（`.so` sha `37dacb4b…`）。
- gfx1100 设备码有 16× `v_dot4_i32_i8`，两个 kernel 存在（`evidence/isa/INT8_ISA_VERIFICATION.json`）。
- 新采 numerics（`NUMERICS.md`）：dequant relative L2 max **0.00151846** > 1e-4 → 按阈值失败；相同量化输入 GEMV 165/165 逐位一致（1.0）。这不是“无损”证据。

**请确认：**

1. `quant_config.json` 的 165 层名单与 `keep_bf16` 例外是否就是发布版本的预期；9/16/17 层 down 保留的原因与 V 投影在 NAR 中的角色是否如我们理解（NAR 未量化）？
2. H128 的数学约定：Hadamard 块 128、Sylvester 归一化、权重 per-output-row / 激活 per-token-per-128-block 的 scale、`max(amax, 1e-8)/127`；上下/转置/对称符号是否有未公开约定？
3. 作者的 activation reuse（同一输入共享给 q/k/v 与 gate/up 的量化）与研究补丁的 `quantize_act_h128` 融合实现是两层工作。请确认我们应如何分配贡献/署名，以及融合实现是否可作为可上游化的 ROCm 优化。
4. prefill BF16 保留（165 个 BF16 originals）和 decode 时 INT8 的切换条件 `x.numel()==x.shape[-1]` 是否是作者设计意图；我们未更改。

## 3. B4-Safe 的更正（需要作者/研究仓库回应）

- PR #54 的 B4-Safe 是 **BF16-only** 的 rows=1 GEMV + fused QKV/gate-up 工作（旧 torch 2.12.0+rocm7.14.1 / W7900D）。
- 它的 rows=1 是 BF16 `gemv_bf16_kernel<ROWS_PER_WARP=1>`。锁定的 SGLang 源 `block_int8_gemv.cu` 和 `gemv.cu` 都是 `kRowsPerWarp=4`，没有 rows1 模板/符号/env；H 的 `SGLANG_YUE2_JIT_GEMV=1` 只把保留 BF16 的 linear 放入 BF16 GEMV rows4，而不是 rows1。
- 因此 H 的 *“Rows=1 GEMV is the INT8 gemv_int8_block_kernel path already active”* 不成立；v1.4 没有设置 `SGLANG_YUE2_JIT_GEMV_ROWS1` 或 `SGLANG_YUE2_FUSED_GEMV`。把 fused QKV/gate-up 套到 INT8 权重会绕过 delta，也不能算 B。
- 详细证据/行号：`B4_SAFE_REVIEW.md`。**请作者确认更正措辞，并说明是否希望我们对保留 BF16 的 32 个 linear 单独做 dispatch 计数。**

## 4. 24 GB 的结果与需要作者/AMD 建议的地方

- 约 24 GB 设备上，4 条正式候选（2 对）都 EOS/EOS 完成；但同一 server 第 2 条长曲（B_p187_c1）达到 torch max reserved 25,790 MiB、Windows shared 5.88 GiB、committed 28.66 GiB、host free ≈8.5 MB。它通过 WDDM shared memory 回填完成。
- 请作者/AMD 审阅：这算不算 24 GB 卡的可用性结论？有没有推荐的 **按阶段权重卸载/VAE 与 NAR 顺序** 方案（我们不希望用改变模型数值/降低预算的手段）？我们的 0003 只做池控制，**没有**移动 165 BF16 originals，也没有释放 fused NAR 权重（默认 `FREE_NAR_FUSED=0`，可选路径未启用）。
- 我们的 restart 初始策略是每 server 2 条 + 1 warmup；若增加 batch 长度，必须先看同机容量与 WDDM 共享证据。H 的 48 GB 数据/34+14 Q3O 方案不能直接用。

## 5. 现在不要下结论的部分

- 截至快照：**生成 4/384**；1536 ASR、1920 指标值、192 选优、Q3O 端到端**没有完成**。评分正在进行（评测器已由冻结 bundle + ROCm 补丁重建，独立 3.12.11 venv 构建中）。因此没有最终 PER/SongBench/MuQ-MuLan/AllMusicCaps/Q3O 数值。
- 没有 native ROCm vLLM ASR 证据；如使用冻结 evaluator 的 transformers backend，会标 `transformers-rocm-fallback` 和 `NATIVE_PER` 不通过。
- 没有 fresh VAE tolerance、没有 AR replay hook 独立计数、没有全量 384 的稳定性结论。
- 没有同机 BF16 A 基线；没有 BF16→INT8 加速比或非劣声明。

## 6. 希望作者/AMD 回复的最小清单

1. 上述 H128 规格/keep_bf16 是否正确？
2. B4-Safe rows=1 更正是否接受；是否要求补 BF16 rows4 dispatch 计数？
3. 24 GB WDDM shared 回填的接受边界与优先建议？
4. 是否愿意审阅我们的 WSL2 ROCm 10.1 环境配方（SONAME links、preflight、24GB patch）以判断是否可作为贡献合入研究仓库？
5. 全量评分/选优/Q3O 完成后，是否适合联合发布或如何标注“draft for review”？

## 7. 贡献与归属（供讨论，不声称已获认可）

| 工作 | 归属 |
|---|---|
| YuE2-3B / H128 delta / VAE / 架构 | YuE2 作者与发布模型（模型卡许可） |
| SGLang fork、Flash Float | yiakwy-xpu-ml-framework-team（许可/提交记录） |
| WildSongBench 评测器与数据 | WildSongBench 作者（冻结 release 2026.09.09.2） |
| H 的 ROCm 10.1 恢复/0001/0002 | 研究仓库 H（只读历史） |
| 本 v1.4 WSL2 环境修复、0003 24GB 池控制、P0/形变探针、fresh numerics、Windows 采样、双语审稿 | 本次 v1.4 工作；待作者/AMD 审阅 |

*请直接在此文件/相应 evidence hash 上留审阅意见；任何修改会生成新的快照并重算 hash，不静默改数字。*
