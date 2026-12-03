# Reproduction on this Windows host

Commands below describe the steps executed with the exact upstream source, local tooling and pinned files in the build and model manifests. The locally stored request files are identified by SHA-256 in `EXPERIMENT_PROTOCOL.json`. Other original requests can exercise the engine but can change the generation trajectory and duration.

## Build and code object inspection

After fetching the `fix/native-hip-build-portability` ref and its stated GGML submodule, the exact observed source checkout was `81f3200e8b138b9a20077422d40bcfaaf204b353`. The working directory for the build is that source tree. We fetched the proven Windows GGML fixes directly and detached the submodule at `39927eae359a6a57118c179e63287d699627fb20`. The equivalent two `git format-patch` outputs are in `patches/yr_perf_1_0`.

```powershell
git -C ggml fetch --depth 3 https://github.com/AIwork4me/ggml.git refs/heads/fix/hip-windows-fa-quants-stringify
git -C ggml switch --detach 39927eae359a6a57118c179e63287d699627fb20
$env:ROCM_PATH = $SdkRoot
$env:HIP_ARCHS = 'gfx1151'
$env:VCVARS64 = 'C:/BuildTools/VC/Auxiliary/Build/vcvars64.bat'
$env:PATH = 'C:\BuildTools\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja;' + $env:PATH
$env:CMAKE_EXPORT_COMPILE_COMMANDS = 'ON'
cmd /d /c buildhip.cmd
```

The official SDK tarball was unpacked to a private workspace path, not installed globally. Verify the recorded archive hash before extracting. The intended SDK directory contains both `bin/hipcc.exe` and `lib/cmake/hip/hip-config.cmake`.

```powershell
& "$env:ROCM_PATH/lib/llvm/bin/llvm-objcopy.exe" --dump-section '.hip_fat=ggml-hip.hipfb' build-hip/ggml-hip.dll ggml-hip.inspect.dll
& "$env:ROCM_PATH/lib/llvm/bin/clang-offload-bundler.exe" --type=o --list --input=ggml-hip.hipfb
```

## CLI first-song and independent verification

Only these explicitly local paths should contain original audio and prompts. Set `$Research` to the research checkout root, `$Vae`, `$Backbone`, and `$Request` to the verified local files, and `$Attempts` to an authorized local output directory. The run opens `ROCm0` explicitly. Successful WAV output, returned exit code and the independent evidence audit are distinct observations.

```powershell
$env:PATH = "$SdkRoot/bin;$env:PATH"
python "$Research/scripts/yr_perf_1_0/cold_baseline.py" --engine build-hip/yue-synth.exe --model $Backbone --vae $Vae --request $Request --output-root $Attempts --slot A1-en
python "$Research/scripts/yr_perf_1_0/audit_observations.py" "$Attempt/engine.log" "$Attempt/song.wav"
python "$Research/scripts/yr_perf_1_0/export_baseline.py" $Attempts
```

`server_baseline.py` was exercised with `yue-server.exe`, the same flags, and `--repeats 3`. The first-request measurement excludes process launch until `/health`, stored separately. The warm processes still used the default stage eviction policy. For the independently timed scheduler exercise, the diagnostic patch was applied to `src/backend.h`, following which `cmake --build build-hip --target neural-codec yue-synth --parallel 6` rebuilt the two diagnostic executables. The CLI runner's `--trace` turns on `YUE2_GGML_DEBUG=1` and `GGML_SCHED_DEBUG=1`.

## Author GEMV

Fetch the exact author source blob named in WP00, verify it with `git hash-object`, apply patch `0001`, and set the include path to its directory. Here `$AuthorCore` refers to the verified, patched source directory. Run in the x64 Visual Studio environment used by the build above. Select a writable local build directory for the executable.

```powershell
hipcc --offload-arch=gfx1151 -O3 -I $AuthorCore "$Research/scripts/yr_perf_1_0/author_gemv_probe.hip" -o author_gemv_probe.exe
./author_gemv_probe.exe
```

This is the isolated author AOT comparison against an FP64 reference. The script emits synthetic-input output correctness and timed samples, with the recorded diagnostics for non-positive HIP event intervals.
