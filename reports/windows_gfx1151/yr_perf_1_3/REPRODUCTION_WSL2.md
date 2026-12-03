# WSL2 ROCm 复现

实际环境为 Ubuntu 22.04.5、WSL 2.7.10、kernel 6.18.33.2、ROCDXG 1.2.1。用独立 profile 部署 ROCm 7.14.1 和 PyTorch 2.12.0+rocm7.14.1。当前宿主驱动的精确版本组合按现场实验报告。 AMD 的 WSL 指南说明 Ryzen Strix Halo 的 ROCDXG 路径。 [AMD WSL 指南](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/install/installryz/wsl/howto_wsl.html) [ROCm 7.14.1 安装](https://rocm.docs.amd.com/en/docs-7.14.1/install/rocm.html)

```bash
bash scripts/yr_perf_1_3/wsl_doctor.sh
bash scripts/yr_perf_1_3/setup_wsl_core.sh
bash scripts/yr_perf_1_3/setup_wsl_torch.sh "$TorchProfile"
bash scripts/yr_perf_1_3/setup_wsl_sysdeps.sh
bash scripts/yr_perf_1_3/setup_wsl_sysroot.sh
```

从 AMD Release 下载 `rocdxg-roct_1.2.1_amd64.deb`，验证 SHA256 `7889eef45a1132ed2dde88d8ea1356bf791ec9c05802a18940bc81b970e850e0`，使用 `dpkg-deb -x` 提取至私有 profile。SDK core 和 devel wheel SHA 分别为 `da1f9c960a55a64c3134004ba1346d2424090cc3e2336ccfec94e9f62169cf85` 与 `858088ac949d45be6621557e5d7b7f020235e12068c62b6be2bfd0b4234be3dd`。开发 wheel 内的 `_devel.tar` 含相对链接，解包时保持与 `_rocm_sdk_core` 和 `_rocm_sdk_libraries` 相邻或以等价私有路径连接。首次 SDK 单体 tar 下载超时，随后使用 wheel 路径。

通过 Windows 的共享租约依次调用两环境。向量 AOT 使用历史 `native_hip_probe.hip` 构建得到的 gfx1151 对象，`llvm-readelf -h -s` 确认 gfx1151 和入口符号。Windows 与 WSL 各完成三轮，每轮同步 110 次含 10 次预热。

```bash
export LD_LIBRARY_PATH="$Rocdxg/opt/rocm/lib:$Core/lib:/usr/lib/wsl/lib"
export HSA_ENABLE_DXG=1
"$Core/bin/rocminfo"
python3 scripts/yr_perf_1_3/probe_aot_module.py "$Core/lib/libamdhip64.so.7" "$AotCode" --round "$Round" --output-json "$NewAttempt.json"
bash scripts/yr_perf_1_3/run_wsl_torch_admission.sh "$TorchProfile" "$Rocdxg" "$PrivateWeights" "$Research"
```

两侧原始 AOT JSON 各包含 round 1–3。合并为六条记录的 JSON 数组后，用 `python -m scripts.yr_perf_1_3.verify_aot_pair ARRAY --mutations` 验核。

学习权重 fixture 由 `wsl_torch_admission.py --extract-from` 从冻结 BF16 GGUF 定位并提取，私有文件指纹在两侧一致。PyTorch 初始 core-only 包在 FP32 kernel 报 invalid image。完整 `torch[device-gfx1151]` profile 重试后，用合成激活与真实 `llm2vae.weight` 执行无 bias 的 BF16 linear。需要 Jammy 的 `libatomic1` 与 `libgomp1` 时通过用户态解包加入 `YUE2_WSL_USER_LIBS`。

在同一 Linux 文件系统保存固定源码、GGUF、构建和实验输出。CMake 3.31.6、Ninja 1.11.1.4 和 AMD clang 23 来自隔离目录。

```bash
bash scripts/yr_perf_1_3/stage_wsl_sources.sh
bash scripts/yr_perf_1_3/build_ggml_wsl.sh "$Engine" "$Ggml" "$Sdk" "$Build" "$JammySysroot"
bash scripts/yr_perf_1_3/build_ar_wsl.sh "$Build/build" "$Sdk" "$JammySysroot" "$ArProbeBuild"
bash scripts/yr_perf_1_3/run_wsl_ggml.sh "$Research" "$Environments" "$Build/build/yue-synth" "$Q8" "$Vae" "$OriginalEnglish" "$Attempts" A1-en
bash scripts/yr_perf_1_3/run_wsl_ggml.sh "$Research" "$Environments" "$Build/build/yue-synth" "$BF16" "$Vae" "$OriginalEnglish" "$Attempts" A0-en
python3 -m pip download --no-deps --index-url https://repo.amd.com/rocm/whl-multi-arch/ torch==2.14.1
```

源码 build 可单独复查。源 SHA 校验用 GitHub commit 元数据、固定 codeload URL 或本地 Git 归档。作者 SGLang 实验臂按两个 SHA 归档分开，实际 Torch 原环境仍需作者确认。独立 AR probe 构建后放在同一 GGML 动态 backend 目录，复用同一运行时变量和既定 1/2 分支、sweep/stream4500 参数。原始 TopK 与应用隔离 SDK 发现补丁的实验臂分别执行 `run_wsl_topk.sh`。
