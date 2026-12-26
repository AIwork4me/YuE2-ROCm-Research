# ACCELERATION_AUDIT — v1.4 / RX 7900 XTX / WSL2 / B-only

**状态:** 活文档（2026-12-25）。所有标为 v1.4 的证据均来自本机
`YUE2-INT8-1.4-RX7900XTX-WSL2-B`；H 的结论只作待复核对照，不作为本机 PASS。
本次记录对应 runtime fingerprint `308577162a9d281d79aed5fd9812a643ef24e61ec0d88d285ba3bfe5d0f9258a`。

## 0. 固定 B 环境与源码

- SGLang：`yiakwy-xpu-ml-framework-team/AMD-sglang-benchmark-fork@5a105f03787dd0e6cea184fcff3353afa9857534`
  + Q patch 0001（sha256 `7c7de790…`）+ v1.4 patch 0003（sha256 `479a184f…`）。
  最终 commit `169e03ccba5af964ba833bb466d4ecab1c3f17c6`；运行时 source digest
  `55f85be46de178187e7364818aaec7a15ca59c53068859818163e71ac41d9a80`。
- Flash Float：`ce4bdb51fa4361591cbd7c6a3552cfe352c2d5e0` + H patch 0002（`c22aa711…`）。
- 运行时：ROCm 10.1.0 / HIP 7.16.26385 / torch `2.14.0+rocm10.1.0` / Triton
  `3.8.0+git669b31ac.rocm10.1.0` / Transformers 5.17.0 / NumPy 2.5.3。
- 完整环境验证：`evidence/ENVIRONMENT_VERIFICATION.json`（8/8 PASS）；preflight：
  `evidence/preflight_full.json`（ok=true）。`/proc/self/maps` 无 `/opt/rocm` 或
  `/opt/venv` 库；102 个库来自 `runtime-rocm101`。
- 固定 env 由 `env_v14.sh` 与 `serve_yue2_qual.sh` 硬赋值，并记录在 server identity 的
  `execution_environment` 中；`YUE2_ARMS=B` 且其他 arm 在 D 入口被拒绝。

## 1. 发布模型：165 模块 quantized，不是全模型 INT8

实测（v1.4 的 delta / identity）：

| 核查 | 结果 | 证据 |
|---|---|---|
| delta 文件 sha256 | `20a95c25c4d0ebdeea164661adcfb8a6677b2a0a208e58634aabedd40fd5086d`（等于 pin） | 本机 sha256；preflight PASS |
| quant_config 条目 | 165 个 tensor 名，无重复 | 本机解析 `quant_config.json` |
| delta tensor 结构 | 330 keys = **165 个 `weight_int8` + 165 个 `weight_scale`** | 本机 `safetensors.safe_open`（非仅读文档） |
| 实际 patched modules | **165**（identity: `patch_info.patched_modules=165`，`patched_modules=165`，`delta_weight_tensors=165`） | `state-v14/probes/p0/server/server_identity.json` / formal identity |
| keep BF16 | `*.v,16.down,17.down,9.down`（28 个 v + 3 个 down 保留） | identity `keep_bf16_manifest`、config |
| lm_head | BF16（`SGLANG_YUE2_INT8_LM_HEAD=0`） | env、identity |
| prefill | BF16；只有 decode 的 token 向量走 INT8 fast path | `int8_h128.Int8H128Linear.forward` 条件 `x.numel()==x.shape[-1]`；源代码见下 |
| NAR / VAE | NAR BF16 原路径；VAE FP32 legacy | identity `vae.release_variant=legacy`；VAE sha `b6d28362…` |

因此稿件必须写：**仅 AR decode 的 165 个线性投影用 INT8 H128；prefill、lm_head、V 投影、9/16/17 层 down、NAR 与 VAE 保留 BF16/FP32**。不能写“全模型 INT8”。

源码证据（D/src 对应 SGLang commit 169e03cc；patch 0001 的行）：
`python/sglang/srt/models/yue2/int8_h128.py` 的 `Int8H128Linear.forward` 仅在
`self.bias is None and self._qw is not None and x.numel()==x.shape[-1] and x.shape[-1]==self.in_features`
时走 `_quantize_activation` + `_module().linear`，否则 `F.linear(x, self.weight, self.bias)`（BF16 prefill）。
quant_config `keep_bf16` 与 `scope=ar_linears_only` 一致。

## 2. HIP 融合 H128 激活量化与 INT8 GEMV

### 2.1 运行时 dispatch（不是只“设了 env”）

真实 server identity（P0/正式运行）报告：

- `worker_runtime.runtime.quant_dispatch = {mode: "fused", fused: true, requested: "1", symbol: "quantize_act_h128", extension_name: "yue2_int8_block_gemv_12c4e7fc6b19df56", extension_version: "12c4e7fc6b19df56"}`
- `extension_symbols = {linear: true, quantize_act_h128: true}`
- `int8_enabled = true`；`keep = ["*.v","16.down","17.down","9.down"]`
- `runtime_source.digest = 55f85be46de178187e7364818aaec7a15ca59c53068859818163e71ac41d9a80`
- 该 extension 的 source 来自 D 的 SGLang 源树；补丁 0001 的 block_int8_gemv.cu 与 int8_h128.py 经编译生成
  `runtime-rocm101/torch_extensions/yue2_int8_block_gemv_12c4e7fc6b19df56/`。
  `.so` sha256 `37dacb4bc4c345754d175af375fcc2f125370a7f6dbaed28563a42d75b90452a`；
  `block_int8_gemv.cuda.o` sha256 `7289797e…`；device code object sha256 `62b4d39c…`。
- 这些 identity 字段在 P0 与 formal pair 的响应 `yue2_runtime_identity` 中都存在；`finalize_wsb_candidate` 在 accept 前强制检查
  `dispatch.fused == True`、`patched_modules == 165`、`quant_config` 和 delta sha。

### 2.2 gfx1100 ISA 证据

`evidence/isa/INT8_ISA_VERIFICATION.json`（由 `scripts/verify_int8_isa_v14.py` 对本次编译产物重新解析，不引用 H）：

- gfx1100 device object 中 `gemv_int8_block_kernel`：**present**
- `quantize_act_h128_kernel`：**present**
- `v_dot4_i32_i8`：**16 条**（唯一 dot4 指令；无将 WMMA 当证据）
- 其他计数：`v_fma_f32=10`、`v_fmac_f32_e32=4`，共 943 行反汇编
- **静态**指令数/符号已证；**动态**每步调用次数还没有在 v1.4 上做独立设备计数器；不把 Python 捕获次数当作 kernel 次数。
- 作者的 H128 激活复用（`_act_cache`，同一 x 共享 q/k/v 与 gate/up 量化）与研究补丁
  `quantize_act_h128` 是两个可分别归因的层：`_qw/_sw` 来自发布 delta，`quantize_act_h128` 来自补丁 0001；正式路径两者同时使用。不能把两者混成一个“作者原版”。

### 2.3 数值一致性（fresh v1.4 实跑；详见 NUMERICS.md）

- 真实候选 B_p187_c0 轨迹，2,310 次 decode 线性调用，165 模块，K=2048/6144；legacy VAE 显式指定。
- scale max rel diff 1.0587e-7（阈值 1e-6，PASS）；量化码 exact agreement 0.99989164（阈值 ≥0.999，PASS），max code diff=1（PASS）。
- 反量化 relative L2 max **0.00151846 > 1e-4** → **dequant_rel_l2_ok=false；NUMERICS 门槛保持 FAIL；INT8 H128 不是无损。**
- 相同量化输入 GEMV：165/165 模块 exact agreement **1.0**、relative L2 **0.0**（K=2048 的 140 个 + K=6144 的 25 个）。这只证明同量化输入下 fused 与 reference 算术一致，不等于 INT8 对 BF16 无损。
- H 的 dequant 0.002320 和强制回放/top1 0.9489 只是旧机历史数值；v1.4 未重跑 R 臂（新 R 作业=0），不继承 H 的 PASS/FAIL，也不放宽 1e-4 门槛。
- VAE 固定 latent 的容差复验尚未完成，不继承 H VAE PASS。

## 3. B4-Safe（PR #54）的正确边界 — 不可继承

详细证据在 `B4_SAFE_REVIEW.md`。要点：

- H `ACCELERATION_AUDIT` 中 “rows=1 GEMV 是已启用的 INT8 `gemv_int8_block_kernel`” 的说法 **不成立**。
  B4-Safe 是 BF16-only 的 separate/GEMV/fused QKV/gate-up 工作（PR #54 snapshot），其 rows=1
  是 BF16 `gemv_bf16_kernel<ROWS_PER_WARP=1>`；锁定的 `block_int8_gemv.cu` 与 `gemv.cu`
  都是 `kRowsPerWarp=4`，没有 rows1 模板/符号/env。本机 v1.4 也没有设置
  `SGLANG_YUE2_JIT_GEMV_ROWS1` 或 `SGLANG_YUE2_FUSED_GEMV`（均应为 0/unset）。
- 保留 BF16 的 linear 仍走 locked BF16 GEMV（rows-per-warp=4）；**不是** rows=1。
- 把 fused QKV/gate-up 套到 INT8 模块会绕过 delta，故 v1.4 不启用。H 的“NAR/decoder only”措辞也不准确。
- B4-Safe 的 8/8 配对一致、RTF 等来自旧 BF16 W7900D 环境，**一律不作为 v1.4 证据**。
- v1.4 未运行 BF16 A 新基线；不计算同机 BF16→INT8 加速比，也不作非劣判断。

## 4. FlashAttention（非空 seqused_k）

`evidence/ENVIRONMENT_VERIFICATION.json::native_flash_attention_seqused_k`：

- schema 含 `seqused_k`；传入**非空 GPU int32** used_lengths [5,11]；
- 相对手工 reference：max abs diff **0.004307**、mean abs diff 0.000723（bf16）；阈值 0.05；
- 尾部投毒（unused KV=100/-1000）：max diff **0.0**（零泄漏）；
- 前向路径 `torch.ops.aten._flash_attention_forward`，AOTriton gfx11xx images（amd-torch-device-gfx110x wheel）。
- 运行时响应：P0 及 formal pair 的 ABC/semantic 都返回
  `attention="flash"`；`run_wsb_full.py` 对每一阶段强制该字段，否则判失败。
- 源码：`cuda_graph.py` 选择 `attention_backend=flash` 并传
  `seqused_k=used_lengths`；没有 H v1.2 的 sliced SDPA fallback（preflight 断言
  `flash_sliced` 不在源码中，`seqused_k=used_lengths` 存在）。
- 结论：本机 **PASS**（组件 + 实际服务字段）；不把 torch.cuda 名称当作 NVIDIA 证据。

## 5. 采样器与 HIP 图

### 5.1 运行时字段与组件验证

- `ENVIRONMENT_VERIFICATION.json::hip_graph_capture_replay`：真实 CUDAGraph 捕获，3 次 replay；输出随输入改变，
  `capture_ok=true`，`replay_counter=3`。
- P0 与 formal pair 的真实响应：ABC 与 semantic 均为
  `execution="cuda_graph", sampler="deepselect_step_graph", cfg_branches=1`；
  `yue2_nar_fast=true`。
- 导入探针：`sglang.kernels.ops.fast_topk_amdgpu` 可以从 v1.4 源树导入；源码 `song.py` 的 step graph 仅当
  `_load_topk_backend()` 非空且 `deepselect_runnable()` 为真时进入；进入后每个 token 在 graph 内采样。
  `song.py` 的 timing 中 `sampler="deepselect_step_graph"` 是 branch 内赋值，不能单独当计数器。
- **限制：** 目前还没有 v1.4 的逐 replay 钩子计数或独立 topk kernel trace（H 的 1154 次/64 次不是本机）。
  因此此表仅给 `cuda_graph` 路径与组件 PASS；不对“每步 kernel 数”作无计数断言。若需要正式“加速生效”
  更严格结论，需在证据中追加独立 hook 计数（不改变模型配置）。

### 5.2 已实测的重放/捕获计数（v1.4 capacity 遥测）

- P0 稳态 4 条（同形）：`nar_velocity_pool.captures=1`，`hits: 0→1→2→3`，
  `replays: 64→128→192→256`（每条 64 次，与 ODE32 × dual? 的 velocity 次数相符；不是总 token 数）。
- shape-switch 4 条：captures 1→4、evictions 0→3、`evicted_replays` 0→192，
  shape_count 恒 1，`busy_fallbacks=0`、`fallbacks=0`。
- 正式 B_p187 pair：`captures=3`（warmup+2 candidates），第二次捕获 capture_seconds 6.745 s；shape_count=1；fast path=true。
- AR 主图 replay 的独立钩子计数尚未跑；`run_wsb_full` 的 `yue2_timing.abc/semantic` 只接受 `cuda_graph`。
  本审计因此把“AR 主图计数”列为未复验项，而不是把 token 数直接冒充 replay 数。

## 6. Fast NAR / ODE / 后端的实际状态

- 真实响应 `yue2_nar_fast=true`；P0 server log 明写 `NAR path=session-fast frames=1024`；
  正式 c0 `NAR path=session-fast frames=6998`、c1 `frames=7739`；NAR 秒数 82.85 s / 100.63 s。
- `SGLANG_YUE2_NAR_QUERY_CHUNK=auto`：P0 短 shape 为 None；长 shape（>=2048）为 **1024**（server log
  `velocity_graph_captured.query_chunk_size=1024`），且 ODE32 midpoint 不变（阶段耗时与 stop 字段一致）。
- AOT 后端：本机没有 `sgl_kernel` 对 gfx1100 的构建；运行时 backend 记为
  **triton_fallback**（ATen rmsnorm + Triton QK-norm/RoPE + native SiLU）；不称 AOT。
- 没看到 fast path 回退到 reference NAR 的实例；如果有 ValueError 会走 reference（源码），本机探针未触发。
- 数值与速度：以 `NUMERICS.md` 的 fresh 对照为准；没有把 H 的 NAR 60–69 s 当成本机目标。

## 7. Legacy VAE V1

- 固定 `SGLANG_YUE2_VAE_DIR=models/YuE2-Vae-legacy`，`release_variant=legacy`、权重 sha256 `b6d28362…`；
  config sha256 `a5053282…`；FP32、core=1024、halo=16、`MIOPEN_FIND_MODE=FAST`、
  `SGLANG_USE_ROCM_CUDNN_BENCHMARK=0`。
- 实际 P0：first VAE decode 4.227 s、之后 0.44–0.54 s（同形）；长曲 v1.4 正式 c0 decode 9.857 s，c1 17.594 s。
- 需要重新做 v1.4 固定 latent 的 FP32/PCM24 对照（Q `vae_tolerance.json`）以填 `NUMERICS.md`；**尚未执行**。
  目前只确认 VAE 身份、执行、输出 FLOAT WAV→PCM24 FLAC 可解码与 FLAC hash；未宣称无损。

## 8. 证据位置

| 证据 | 位置 |
|---|---|
| 8/8 组件运行时验证 | `evidence/ENVIRONMENT_VERIFICATION.json` |
| 预检 | `evidence/preflight_full.json` |
| server identity（165/fused/symbols/digest/env） | `state-v14/probes/p0/server/server_identity.json` + `state-v14/wsb/ledger/identities.jsonl` |
| ISA | `evidence/isa/INT8_ISA_VERIFICATION.json` |
| P0 计时/内存 | `evidence/probes/{p0,p0-steady,p0-shapes}/` |
| 正式 pair | `generation_runs_B.jsonl`、`evidence/probes/formal_b187_pair_windows_memory.json` |
| 24GB 修复设计 | `design/VRAM_ADAPTATION_DESIGN.md`、`VRAM_24GB.md` |
| B4-Safe | `B4_SAFE_REVIEW.md`、`PR55_DIFF_AUDIT.md` |
| 复算/数值 | `NUMERICS.md`（待填 fresh 结果） |

*本文件是审计稿，不是营销稿。任何未复验项不标 PASS。*
