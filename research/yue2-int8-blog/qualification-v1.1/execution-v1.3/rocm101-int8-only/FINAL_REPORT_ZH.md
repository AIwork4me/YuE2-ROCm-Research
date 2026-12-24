# YuE2 INT8 1.3 最终报告（ROCm 10.1.0 恢复版，持续更新）

> 本文件由 `scripts/generate_reports_v13.py` 从公开数据表生成；缺失值保持 `PENDING`。生成时间 `2026-12-24T14:55:37Z`。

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
- 全量生成实测吞吐/ETA 见 `LIVE_PROGRESS.md` 与 `PERFORMANCE_SUMMARY.json`。

## 全量覆盖与评分（实时）
- B 生成：本地有效 6/384，公开唯一 4/384；新增 A 作业 0。
- ASR 真实重复：16/1536；后端 `{'transformers-rocm-fallback': 16}`（native vLLM 未通过资格时明确标注为 `transformers-rocm-fallback`）。
- 候选指标值：20/1920；Selected：2/192 行，五项完整 2/192，值 10/960。

| 切片 | n | PER micro % ↓ | SongBench ↑ | MuQ-MuLan ↑ | AllMusicCaps ↑ | Q3O ↑ |
|---|---:|---:|---:|---:|---:|---:|
| Selected 192 | 2 | 7.978364 | 6.994877 | 0.456915 | 0.332371 | 4.695652 |
| All 384 | 4 | 9.803922 | 6.886432 | 0.465250 | 0.347713 | 4.804348 |

**Gates:** `{"ACCELERATION_AUDIT": "PASS", "ASR_FULL": "PARTIAL", "BLOG_READY": "BLOCKED", "EXTENDED_EVAL": "PARTIAL", "GEN_FULL": "PARTIAL", "NATIVE_PER": "FAIL", "NUMERICS": "FAIL", "REMOTE_VERIFIED": "PENDING", "STANDARD_EVAL": "PARTIAL"}`

## 限制与未完成项
- B generation 4/384 public, local 6; remaining slots PENDING.
- B ASR repeats 16/1536 ({'transformers-rocm-fallback': 16}); native vLLM qualified=False.
- B candidate metric values 20/1920: PER=4/384, SongBench=4/384, MuQ-MuLan=4/384, AllMusicCaps=4/384, Q3O=4/384
- B selected rows 2/192, five-metric complete 2/192, selected values 10/960.
- Numerical lossless thresholds not met; do not claim lossless INT8/fused quant. dequant_rel_l2_max=0.002319579478353262; tolerance_check={"code_agreement_ok": true, "code_max_diff_ok": true, "dequant_rel_l2_ok": false, "edge_scale_rel_diff_ok": true, "gemv_exact_ok": true, "gemv_rel_l2_ok": true, "scale_rel_diff_ok": true}
- B-only public readback verification receipt pending.
