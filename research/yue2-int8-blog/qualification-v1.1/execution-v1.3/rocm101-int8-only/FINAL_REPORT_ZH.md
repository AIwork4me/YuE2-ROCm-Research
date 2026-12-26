# YuE2 INT8 1.3 最终报告（ROCm 10.1.0 恢复版）

> 本文件由 `scripts/generate_reports_v13.py` 从公开数据表生成；缺失值保持 `PENDING`。生成时间 `2026-12-26T16:19:14Z`。

## 八个最终问题（实时回答，证据不足处不提前宣称完成）

1. **ROCm 10.1.0 环境是否已恢复并与 7.2.4 隔离？** 是。PyTorch `2.14.0+rocm10.1.0` / HIP `7.16.26385` / gfx1100；独立 venv 与缓存；`/proc/self/maps` 审计 0 个旧 `/opt/rocm*` 或 `/opt/venv` 动态库；`verify_rocm101_runtime.py` 8/8 PASS；runtime fingerprint `efe96c396605831c5c555abedf1e58117f71838bb93904e2390095ebad77a21b`。
2. **加速路径是否真实生效？** 是。原生 FlashAttention（非空 `seqused_k`、尾部防泄漏）、真实 HIP Graph 捕获与回放（审计请求主图 1154 次 + NAR 64 次）、`fast_topk_amdgpu` DeepSelect step graph、165 模块 fused INT8（gfx1100 生产代码 16 × `v_dot4_i32_i8`）、Fast NAR `triton_fallback`（明确披露 Triton fallback）、legacy VAE V1 FAST（固定真实 latent PCM24 逐位一致）。
3. **4 槽历史 RTF 是否恢复？** 4/4 historical slots reproduced: RTF 1.022771 vs historical 1.016318 （+0.635%，≤1.05）；4/4 FLAC 与 PCM24 哈希与历史逐位一致。
4. **全量 384 槽 INT8 B 是否完成？** 已完成本地有效 `384/384`、公开唯一 `384/384`；新增 A/R/mechanism 作业 **0**；协议/种子/VAE/音频格式冻结不变。
5. **五指标与 ASR 重复是否完成？** 已完成 ASR 真实重复 `1536/1536`（后端 `{'transformers-rocm-fallback': 1536}`，native vLLM 未通过资格，明确标注 fallback）；候选指标值 `1920/1920`；Selected 五行完整 `192/192`、值 `960/960`。
6. **最终 B-only 分数是多少？** 完整 B-only 结果（Selected n=192，All n=384，见下表，全部 5 指标各 384/192 有效，PER 分母 155111 入选 / 310222 全候选）：Selected PER micro `17.043279%`、SongBench `6.709322`、MuQ-MuLan `0.511163`、AllMusicCaps `0.412424`、Q3O `4.683389`。
7. **数值与原生后端限制是什么？** 硬件 GEMV 在相同量化输入下 165 模块逐位一致；但 dequant rel L2 max 0.002320 > 1e-4 阈值、历史强制回放 top-1 0.9489 < 0.99，门控 `NUMERICS=FAIL`，不宣称无损 INT8；主 PER 使用冻结评测器的 `transformers-rocm-fallback`，`NATIVE_PER=FAIL`，不冒充 native vLLM。
8. **GitHub 证据与 Blog 就绪如何？** 最终干净 checkout 固定 SHA 验证：`data_commit=ab8b5fca607dee81ec44c141856606844950c734`，files=147，validation=True，recompute=True，all_files_match=True，receipt=46f367342350a3d8ec4aca2f72bbf891ffad3fdec6813318947eaf805f1a4cc8。`REMOTE_VERIFIED=PASS`；当前 `BLOG_READY=BLOCKED`，未通过门控为 `NUMERICS；NATIVE_PER`，不会把未通过项伪装成 PASS。

## 范围与冻结协议
- 单一实验臂 **B**：YuE2-3B + INT8 H128 delta + AMD HIP fused activation quantization；新增 A/R/mechanism 作业为 **0**。
- 384 条 B 候选（192 prompt × 2）；冻结种子 `831001+i` / `831019+i`；ODE 32 midpoint、cot=full、CFG=1.0、context=24576、ABC≤4096、semantic≤9000、legacy VAE V1 FP32 core=1024 halo=16、48 kHz stereo、FLOAT→PCM24 FLAC。
- 独立 campaign `execution-v1.3/rocm101-int8-only`；ROCm 7.2.4 `execution-v1.2` 数据完全隔离、不计入本轮分母。

## 环境恢复（ROCm 10.1.0）
- 用户态 ROCm 10.1.0 / HIP 7.16.26385 / PyTorch `2.14.0+rocm10.1.0` / Triton `3.8.0+git669b31ac.rocm10.1.0` / Transformers 5.17.0 / NumPy 2.5.3 / Apache TVM FFI 0.1.16；GPU AMD Radeon PRO W7900D (gfx1100, 48 GB)。
- 独立 venv + 全新编译器/JIT/MIOpen 缓存；`/proc/self/maps` 审计 0 个 `/opt/rocm*` 或 `/opt/venv` 动态库；`verify_rocm101_runtime.py` 8/8 PASS。
- runtime fingerprint：`efe96c396605831c5c555abedf1e58117f71838bb93904e2390095ebad77a21b`。

## 加速与硬件验证
- 原生 ATen FlashAttention `attention=flash`，非空 GPU `seqused_k` 正确性与尾部防泄漏验证 PASS。
- HIP Graph：GraphAR `capture=True`、`eager_decode=False`、`step_mode=True`；审计请求实测主图 replay **1154** 次（ABC 128 + semantic 1024 + 2 transition = 1154，严格 1:1），NAR 图 replay **64** 次。
- Fast Sampler：`fast_topk_amdgpu`（Flash Float AMD radix TopK）真实加载；ABC 与 Semantic 均走 `deepselect_step_graph`。
- INT8：165 个量化模块 / 165 权重 + 165 scale；`mode=fused`、`quantize_act_h128`；gfx1100 生产代码对象含 **16 × `v_dot4_i32_i8`** 硬件 DOT4 指令。
- Fast NAR：`triton_fallback`（作者 AOT `setup_rocm.py` 明确不支持 gfx1100；与历史 10.1 冻结环境一致，未伪装为 AOT）。
- VAE V1 FAST：固定真实 latent 重放，worker FLAC 与正式候选 `B_p059_c0/audio.flac` SHA-256 及 PCM24 样本逐位一致；steady decode 约 2.78966 s。

## 性能恢复
- 4/4 historical slots reproduced: RTF 1.022771 vs historical 1.016318 （历史 commit `71164b1e610f31f38733f2b64540e858b38708c6`）。
- 4/4 候选 FLAC 与 PCM24 哈希与历史逐位一致；分段 RTF：AR 0.7254→0.7309，NAR 0.2755→0.2770，VAE 0.0153→0.0148。
- 全量生成实测吞吐/ETA 与 384 槽汇总见 `LIVE_PROGRESS.md`、`SCOREBOARD.md`、`PERFORMANCE_SUMMARY.json`。

## 全量覆盖与评分
- B 生成：本地有效 384/384，公开唯一 384/384；新增 A 作业 0。
- ASR 真实重复：1536/1536；后端 `{'transformers-rocm-fallback': 1536}`（native vLLM 未通过资格时明确标注为 `transformers-rocm-fallback`）。
- 候选指标值：1920/1920；Selected：192/192 行，五项完整 192/192，值 960/960。

| 切片 | n | PER micro % ↓ | SongBench ↑ | MuQ-MuLan ↑ | AllMusicCaps ↑ | Q3O ↑ |
|---|---:|---:|---:|---:|---:|---:|
| Selected 192 | 192 | 17.043279 | 6.709322 | 0.511163 | 0.412424 | 4.683389 |
| All 384 | 384 | 35.881401 | 6.708498 | 0.504284 | 0.409287 | 4.690017 |

**Gates:** `{"ACCELERATION_AUDIT": "PASS", "ASR_FULL": "PASS", "BLOG_READY": "BLOCKED", "EXTENDED_EVAL": "PASS", "GEN_FULL": "PASS", "NATIVE_PER": "FAIL", "NUMERICS": "FAIL", "REMOTE_VERIFIED": "PASS", "STANDARD_EVAL": "PASS"}`

**门控解释:** GEN_FULL/ASR_FULL/EXTENDED_EVAL/STANDARD_EVAL/ACCELERATION_AUDIT/REMOTE_VERIFIED PASS；NUMERICS FAIL（不宣称无损 INT8），NATIVE_PER FAIL（主 ASR 表标明 `transformers-rocm-fallback`，不冒充 native vLLM），因此 BLOG_READY 诚实保持 BLOCKED。

## 限制与未完成项（诚实门控）
- Native ROCm vLLM PER not qualified; primary ASR table is explicitly labeled transformers-rocm-fallback and is never claimed as native vLLM.
- Numerical lossless thresholds not met; do not claim lossless INT8/fused quant. dequant_rel_l2_max=0.002319579478353262; tolerance_check={"code_agreement_ok": true, "code_max_diff_ok": true, "dequant_rel_l2_ok": false, "edge_scale_rel_diff_ok": true, "gemv_exact_ok": true, "gemv_rel_l2_ok": true, "scale_rel_diff_ok": true}
