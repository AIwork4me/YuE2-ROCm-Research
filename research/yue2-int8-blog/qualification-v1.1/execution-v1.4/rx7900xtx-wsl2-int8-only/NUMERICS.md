# NUMERICS — v1.4 fresh INT8 / H128 numeric re-verification

**日期:** 2026-12-25（UTC）  
**运行:** 本机 AMD Radeon RX 7900 XTX（gfx1100），ROCm 10.1.0 / HIP 7.16.26385 / torch 2.14.0+rocm10.1.0。  
**输入轨迹:** 正式候选 `B_p187_c0`（`state-v14/wsb/candidates/B/B_p187_c0`），采样真实 ABC 与 semantic 激活；`--steps 8`，共捕获 **2,310** 次真实 decode 线性调用、**165** 个模块、K=2048/6144。  
**阈值:** 原样使用 `environment/kernel_tolerance.json`（未放宽；sha256 `c5624b49…`）。  
**原始结果:** `evidence/performance/activation_numerics.json`。

## 1. 判定（不改门槛）

| 阈值项 | 门槛 | 本机 v1.4 | 判定 |
|---|---:|---:|---|
| scale 最大相对差（真实激活） | ≤ 1.0e-6 | 1.0587e-7 | PASS |
| edge scale 最大相对差 | ≤ 1.0e-6 | 1.0514e-7 | PASS |
| 量化码精确一致率 | ≥ 0.999 | 0.99989164（6,164,480 中 668 个不同，差 1 个 code） | PASS |
| 量化码最大绝对差 | ≤ 1 | 1 | PASS |
| 反量化相对 L2 最大值 | ≤ 1.0e-4 | **0.00151846** | **FAIL（> 阈值）** |
| 相同量化输入 GEMV 输出逐位一致 | ≥ 0.99 | **1.0**（165/165 模块） | PASS |
| 相同量化输入 GEMV 相对 L2 | ≤ 1.0e-3 | **0.0** | PASS |

**总判定：** INT8 H128 融合量化**不是无损**；`dequant_rel_l2_ok=false`，`NUMERICS` 门槛保持 FAIL。
该结果与 H 的旧数值（dequant L2 max 0.002320，亦 > 1e-4）方向一致但**本机数值是独立重新采集**，不是复制 H。
不得写“全链路无损”“音质非劣”“无损加速”。硬件 GEMV 对同一量化输入逐位一致，只能说明 kernel 算术一致，不能抵消量化误差。

## 2. 详细数字

- 总 code 数 6,164,480；mismatch 668；agreement **0.9998916372508305**；max code diff 1。
- 真实激活 K=2048：4,014,080 codes，394 mismatches；dequant rel L2 max 0.0015184578。
- 真实激活 K=6144：2,150,400 codes，274 mismatches；dequant rel L2 max 0.0008316887。
- worst modules（最大 dequant L2 0.001518）出现在 K=2048 gate/up 组；详细列表见 JSON 的 `real_activation_summary.worst_modules`。
- 边缘测试（9 个：zeros、nearzero、tiny_below_eps、threshold_below/above、±extreme、common、near_scale_threshold）全部 finite、scale positive；common 有 3/6144 code mismatch，其余为 0。
- **相同量化输入 GEMV：** 165 个模块、每个检查 16 行；exact agreement min/mean = 1.0，max_abs_diff=0，relative_l2=0。K=2048 的 140 个模块及 K=6144 的 25 个模块分别均为 1.0。**注意：这是同量化输入下 fused 与 reference 算术一致的证据，不是 INT8 对 BF16 的精度一致。**
- dispatch：`mode=fused, fused=true, symbol=quantize_act_h128, extension=…12c4e7fc6b19df56`；该次运行 2310 次真实调用都走融合 dispatch（脚本 hook 记录）。

## 3. 未复验 / 不继承

- **强制回放 R/B（旧 R 臂）** 未重跑：v1.4 协议明确新 R 作业为 0。因此 H 的 `top1 0.9489 < 0.99`、`relL2 0.0735 > 0.01` 只是历史证据，**不继承为本机 FAIL**，也不用来替代上面的新数值门槛。
- **VAE 固定 latent 的 FP32 数值容差**（`vae_tolerance.json`）尚无 v1.4 fresh 运行；
  H 的 VAE PASS 不在本机继承。已有 P0/正式输出为 FLOAT WAV → clamp → PCM24 FLAC，且官方 artifact hash 可检，但这不等价于 VAE 容差复验。
- **BF16 vs INT8 整曲质量/速度比较** 未进行（无新 BF16 A 臂），不主张非劣。
- 量化误差与实现错误区分：量化码差 1、dequant L2 超 0.0001 是量化误差门槛未过；GEMV 同量化输入 bit-exact 表明没有发现 kernel 算术错误；不宣称“实现错误已消失”以外的东西。

## 4. 复现

```bash
source /home/rocm/yue2-int8-blog-1.4/runtime-rocm101/activate_rocm101.sh
D=/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.4/rx7900xtx-wsl2-int8-only
source "$D/env_v14.sh"
python3 "$D/scripts/verify_int8_activation_numerics.py" \
  --trajectory-dir /home/rocm/yue2-int8-blog-1.4/state-v14/wsb/candidates/B/B_p187_c0 \
  --out "$D/evidence/performance/activation_numerics.json" \
  --base-model /home/rocm/yue2-int8-blog-1.4/models/YuE2-3B \
  --int8-model /home/rocm/yue2-int8-blog-1.4/models_int8/yue2-3b \
  --vae-dir /home/rocm/yue2-int8-blog-1.4/models/YuE2-Vae-legacy --steps 8
```

（脚本由 Q 原样复制到 D/scripts；只把 `--vae-dir` 显式指向 legacy，并依赖 D/environment/kernel_tolerance.json。）
