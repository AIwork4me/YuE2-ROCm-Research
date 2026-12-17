# WSL2 ROCm 复现

先建立与 YR-PERF-1.3 WSL 复现指南一致的环境。Windows 宿主用同一共享文件租约串行启动 Native 与 WSL2。本轮使用 Ubuntu 22.04、ROCDXG 1.2.1 与隔离 ROCm 7.14.1。将冻结代码、模型及输出放在授权的私有目录。

```bash
bash scripts/yr_perf_1_3/run_wsl_ggml.sh "$RESEARCH" "$ENV_ROOT" "$FROZEN_ENGINE" "$Q8" "$VAE" "$A1_EN" "$PRIVATE_WSL" A1-en
bash scripts/yr_perf_1_4/build_ar_wsl.sh "$RESEARCH" "$DISPOSABLE_ENGINE_SOURCE" "$FROZEN_BUILD" "$ENV_ROOT" "$AR_ENGINE"
bash scripts/yr_perf_1_4/run_ar_wsl.sh "$RESEARCH" "$AR_ENGINE" "$MODELS" "$A1_EN" "$TEACHER_IDS" "$AR_OUTPUT" "$FROZEN_BUILD"
bash scripts/yr_perf_1_4/run_wsl_topk.sh "$RESEARCH" "$ENV_ROOT" "$FFJIT_PROFILE" "$PINNED_WRAPPER" "$PRIVATE_TOPK_BUILD"
```

中英文长曲通过已配置 runtime 的 `scripts.yr_perf_1_3.cold_baseline_compat` 用 `--ad-hoc` 提供固定请求，不变更生成配置。AR 启动前导出与冻结 GGML 本体相同的 `LD_LIBRARY_PATH`、`ROCBLAS_TENSILE_LIBPATH` 和 `HSA_ENABLE_DXG=1`，并在本实验独立的可执行文件目录让两个冻结 HIP/CPU 模块可发现。CPU 模块为引擎初始化依赖，设备路径正向证据由 GPU 实际工作报告验证。完整 Profiler 在该 `/dev/dxg` 环境缺少 `/dev/kfd` 时记录阻塞。

TopK 兼容辅助脚本的 SDK 路径处理来自上代的隔离适配。作者固定 wrapper 的 SHA-256 由测试入口校验。该实验需要 HIP 架构设备包和已构建的 torch 兼容版本。
