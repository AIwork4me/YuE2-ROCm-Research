# Reproduction on Windows gfx1151

Start from engine 81f3200e8b138b9a20077422d40bcfaaf204b353 and nested GGML 39927eae359a6a57118c179e63287d699627fb20. Use separate build and experiment directories. Apply the patches in ascending order to the repository indicated below. The full series was checked with Git against clean copies of both pinned sources.

| Patch | Checkout | Purpose |
|---|---|---|
| 0001 | engine | Host intervals and first VAE tensor taps |
| 0002 | GGML | HIP Graph event boundaries |
| 0003 | GGML | Serial eager operator sampling |
| 0004 | engine | Extend VAE taps through first transpose GEMM |
| 0005 | GGML | Opt-in BF16 operator experiment |
| 0006 | engine | VAE-only FP32 transpose control |

The two earlier manifests identify the two actual song instrumentation builds. Use the associated prefix of the series for exact experiment identity. Each recorded build used the existing pinned development SDK and Visual Studio x64 tools.

~~~powershell
# Set these to your verified SDK, Ninja directory and checkout locations.
$env:ROCM_PATH = $SdkRoot
$env:HIP_ARCHS = 'gfx1151'
$env:VCVARS64 = $VcVars64
$env:PATH = "$NinjaDir;$SdkRoot/bin;$env:PATH"
$env:CMAKE_EXPORT_COMPILE_COMMANDS = 'ON'
Set-Location $EngineSource
cmd /d /c buildhip.cmd
~~~

The first instrumentation build reported a missing Timer include at one engine entry point. The current patch includes the header. The incremental Release build was then completed successfully. Subsequent experiment variants rebuilt the GGML or VAE targets separately with the same tools and SDK.

~~~powershell
& "$SdkRoot/lib/llvm/bin/llvm-objcopy.exe" --dump-section ".hip_fat=$CodeObject" "$Bin/ggml-hip.dll" $InspectCopy
& "$SdkRoot/lib/llvm/bin/clang-offload-bundler.exe" --type=o --list "--input=$CodeObject"
~~~

The song runner verifies the baseline request digest and precision. The first timing stage used profiles host-device/off for A1-en and host-device for A0-en. The operator stage used host-operators for both A1-en and A0-en. Run each with the matching patch manifest. The exact options below describe the A1-en first stage.

~~~powershell
python "$Research/scripts/yr_perf_1_1/profile_song.py" --engine "$Bin/yue-synth.exe" --model $Q8 --vae $Vae --request $EnRequest --sdk $SdkRoot --slot A1-en --profile host-device --patch-manifest $FirstPatchManifest --output-root $Attempts
python "$Research/scripts/yr_perf_1_1/summarize_profile.py" $Attempts $Report
python "$Research/scripts/yr_perf_1_1/summarize_operators.py" $OperatorAttempts $Report
~~~

The fixed VAE input SHA-256 is 7b51d527d01df4265de23306a588b61a0751cddc8be4c3589b43e3f3934324c4. For no-tap controls, reuse the immutable baseline binary and run the cases ROCm0/core 512/halo 16, ROCm0/1024/16, ROCm0/512/512, and CPU/512/16 and CPU/1024/16. Repeat ROCm0 core 512 and 1024 with the per-process GGML_CUDA_CUBLAS_COMPUTE_TYPE=f32. Save each case in its own output path.

~~~powershell
& "$BaselineBin/neural-codec.exe" --vae $Vae --decode -i $Latent -o $Wave --format wav32 --device ROCm0 --vae-core 512 --vae-halo 16
$env:YUE2_VAE_FIRST_CONV_TRACE = $TapDirectory
$env:GGML_CUDA_DISABLE_GRAPHS = '1'
& "$Bin/neural-codec.exe" --vae $Vae --decode -i $Latent -o $TappedWave --format wav32 --device ROCm0 --vae-core 512 --vae-halo 16
python "$Research/scripts/yr_perf_1_1/compare_vae.py" $SevenControls $TapParentDirectory
~~~

Run the four taps for core 512/1024 and default/f32 using separate directories named vae-tap-CORE-16-default or vae-tap-CORE-16-f32. The untapped cases use names listed in compare_vae.py. For the scoped control use patch 0006, set YUE2_VAE_TRANSPOSE_F32=1, and leave the global BLAS setting and tap flag unset. Compare core 512 and 1024. Do not publish the raw tensor or PCM bytes.

From an x64 Visual Studio environment, the independent probes were built with MSVC and linked against the exact candidate ggml and ggml-base imports. Place the outputs beside the matching DLLs.

~~~powershell
cl /nologo /std:c++17 /EHsc /MD /O2 /DGGML_SHARED /I"$EngineSource/ggml/include" /Fo:"$Bin/head-bench.obj" /Fe:"$Bin/head-bench.exe" "$Research/tests/yr_perf_1_1/head_bench.cpp" "$Bin/ggml/src/ggml.lib" "$Bin/ggml/src/ggml-base.lib"
cl /nologo /std:c++17 /EHsc /MD /O2 /DGGML_SHARED /I"$EngineSource/ggml/include" /I"$EngineSource/src" /Fo:"$Bin/vae-matmul.obj" /Fe:"$Bin/vae-matmul.exe" "$Research/tests/yr_perf_1_1/vae_matmul.cpp" "$Bin/ggml/src/ggml.lib" "$Bin/ggml/src/ggml-base.lib"
~~~

Disable Graph for the eager independent harness measurements. The baseline selector is unset, and the BF16 adapter selector is YUE2_HIP_EXPERIMENT_BF16_HEAD=1. Verify the candidate dispatch marker. The VAE reproducer loads real runtime weight bytes and consumes the captured node-5 activations. Substitute the actual node-5 filename for each 525/29 case and select default or f32 per attempt.

~~~powershell
$env:GGML_CUDA_DISABLE_GRAPHS = '1'
& "$Bin/head-bench.exe" $Bf16 semantic $SampleCsv
& "$Bin/vae-matmul.exe" $Vae "$TapDirectory/vae-29-496-5.bin" 29 default $MatmulOutput
~~~

The historical local MP3 controls were decoded using mp3-codec and checked as PCM16 using the Python wave module. All generated music and benchmark input/output material remained local.

~~~powershell
& "$Bin/mp3-codec.exe" -i $HistoricalMp3 -o $PrivateWave --format wav16
python -m pytest -q tests/yr_perf_1_0 tests/yr_perf_1_1
python scripts/public_evidence_guard.py
~~~
