# Windows Native HIP 复现

以下命令从研究仓根目录执行。审计工具使用 Windows Python 3.11 或以上。将变量设为私有证据空间中与冻结 SHA 匹配的绝对路径。独占的 `$Lease` 与 WSL 的 PowerShell 启动入口共用。命令均面向进程局部环境。

```powershell
powershell -ExecutionPolicy RemoteSigned -File scripts/yr_perf_1_3/host_doctor.ps1
$env:PATH = "$Sdk/bin;$env:PATH"
$lock = [IO.File]::Open($Lease, 'Open', 'ReadWrite', 'None')
try {
    & $FrozenAotProbe
    python scripts/yr_perf_1_0/cold_baseline.py --engine $FrozenSynth --model $Q8 --vae $Vae --request $OriginalEnglish --output-root $Attempts --slot A1-en --timeout 600
    python scripts/yr_perf_1_0/cold_baseline.py --engine $FrozenSynth --model $Q8 --vae $Vae --request $LongEnglish --output-root $LongAttempts --slot C-Q8-en --ad-hoc --timeout 900
    python scripts/yr_perf_1_0/cold_baseline.py --engine $FrozenSynth --model $Q8 --vae $Vae --request $LongChinese --output-root $LongAttempts --slot C-Q8-zh --ad-hoc --timeout 900
} finally { $lock.Dispose() }
python -m scripts.yr_perf_1_3.audit_effective_contract $OriginalEnglish "$Attempt/engine.log" "$Attempt/song.wav"
python -m scripts.yr_perf_1_3.mutate_contract $OriginalEnglish "$Attempt/engine.log" "$Attempt/song.wav" $Claims
```

固定模型路径为对应 SHA 的 GGUF。使用干净 YuE2 源码、固定 GGML include、已校验原导入库、MSVC x64 开发 shell 构建扫描程序。

```powershell
& scripts/yr_perf_1_3/build_ar_windows.ps1 -Engine $EngineSource -Ggml $GgmlSource -Imports $ImportLibraries -RuntimeBin $BaselineDllDirectory -Output $ProbeBuild
$lock = [IO.File]::Open($Lease, 'Open', 'ReadWrite', 'None')
try {
    & "$ProbeBuild/ar_context_scaling.exe" $Q8 1
    & "$ProbeBuild/ar_context_scaling.exe" $Q8 2
    & "$ProbeBuild/ar_context_scaling.exe" $BF16 1
    & "$ProbeBuild/ar_context_scaling.exe" $BF16 2
    & "$ProbeBuild/ar_context_scaling.exe" $Q8 1 stream4500
    & $FixedGraphsProbe $Q8 nar $NewNarAttempt
    & $VaeFullContextProbe $Vae $Latents4500 $NewVaeAttempt1
    & $VaeFullContextProbe $Vae $Latents4500 $NewVaeAttempt2
    & $VaeFullContextProbe $Vae $Latents7501 $NewOverCapAttempt
} finally { $lock.Dispose() }
python -m scripts.yr_perf_1_3.summarize_ar $SweepCsv $StreamCsv
```

两条原创长曲请求的指纹和固定 seed 见 [名册](W13_08_COMPLETE_SONG_ROSTER.json)。请求与最终音频保留在授权私有证据目录。完整 T-COLD 从新进程开始，直到保存 WAV。模型文件指纹在计时开始前计算。
