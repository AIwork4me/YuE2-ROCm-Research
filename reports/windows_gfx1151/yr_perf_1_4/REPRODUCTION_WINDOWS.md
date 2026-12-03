# Windows Native HIP 复现

从研究仓根目录运行。采用已校验 YR-PERF-1.3 Native 引擎、引擎同目录 GGML 模块和固定模型。参数所引用的请求和音频保持在私有目录。

```powershell
$lease = [IO.File]::Open($SharedLease, 'Open', 'ReadWrite', 'None')
try {
    & $NativeProbe
    python -m scripts.yr_perf_1_0.cold_baseline --engine $Engine --model $Q8 --vae $Vae --request $FrozenRequest --output-root $NativeRoot --slot $Slot --ad-hoc --timeout 900
} finally {
    $lease.Dispose()
}
python -m scripts.yr_perf_1_4.audit_roster $BaselineRoster --work $PrivateEvidence --output $ReportDir
```

固定请求的 slot 为 A1-en、C-Q8-zh、C-Q8-en。基线审计要求 $PrivateEvidence 下按环境存放 `native` 和 `wsl`，包含 started 与最终 receipt。冻结引擎 build 和运行时 profile 详见上代 Windows 复现指南。

诊断构建先将固定引擎解档至新的私有目录，运行 `python scripts/yr_perf_1_4/instrument_ar.py ENGINE_SOURCE`，再在 MSVC x64 和 TheRock 7.14.0rc3 clang 环境编译 `tools/yue-synth.cpp`、`src/request.cpp`、`src/model-store.cpp`，链接冻结构建的 `ggml.lib`、`ggml-base.lib`、`yyjson.lib`，将 GGML DLL 放在诊断可执行文件目录。运行 `run_ar_arm.py ENGINE MODELS REQUEST OUTPUT` 时设置 `YR14_AR_TRACE`。Teacher 另外设置 `YR14_AR_TEACHER` 为每行一个完整词表 token ID 的轨迹。冻结果中的 codec ID 需要加 151853，EOS 由诊断引擎添加。Graph off 臂设 `GGML_CUDA_DISABLE_GRAPHS=1`。每个进程使用单独输出目录。

固定 NAR 使用 `instrument_nar.py ENGINE_SRC/src/nar.h scripts/yr_perf_1_2/fixed_graphs.cpp PRIVATE/fixed_graphs.cpp` 生成研究夹具，使用同样的 include、导入库与 DLL 编译夹具。执行形状和模式由 `fixed_nar Q8 nar OUTPUT FRAMES rebuild|reuse` 指定，复核所有 64 个 velocity、32 个状态、噪声与 prefill 文件。全部 GPU 运行持有同一租约。

### 自适应 KV 的实机复现

从相同固定引擎归档另取一份干净源，运行 `instrument_kv_growth.py ENGINE_SRC --fixture scripts/yr_perf_1_2/fixed_graphs.cpp FIXTURE_OUT`。使用本页同样的 Native 头文件、导入库、SDK 和编译参数构建 `yue-synth` 以及固定位置夹具。

对照原始臂清除 `YR14_KV_INITIAL_ROWS`，试验臂设为 1024 或 5632。保持完整冻结 A1-en 和 C-Q8-zh 请求内容、序列预算和噪声 seed。读取日志的物理容量、逻辑容量、预算、扩容时保留的 live row 和 EOS。复核结果 PCM、token 数和 WAV 哈希。 `YR14_FIXED_KV_GROW=1` 仅用于固定位置回归夹具，从 256 行扩到 512 行并核对原始臂的各 logits/KV 文件。持有原共享租约。
