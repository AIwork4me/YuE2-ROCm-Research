# Reproduction on Windows Native HIP

Use the pinned YuE2 and GGML revisions in [source provenance](../../research/windows_gfx1151/yr_perf_1_2/SOURCE_PROVENANCE.json), a clean source copy, TheRock 7.14.0rc3 for gfx1151, and a fresh output directory. Use the matching GGML import libraries and Windows runtime binaries. The GPU hardware is shared, so run the scripted probes with the existing exclusive lease held. The source layout below assumes a Visual Studio x64 developer shell in the research repo.

~~~powershell
# Research is the current checkout. Engine and Ggml are the pinned source directories.
# Sdk, Imports, RuntimeBin, and Output are physical directories from your local build.
pwsh -NoProfile -File .\scripts\yr_perf_1_2\build_probes.ps1 -Sdk $Sdk -Engine $Engine -Ggml $Ggml -Imports $Imports -RuntimeBin $RuntimeBin -Output $Output
& "$Sdk/lib/llvm/bin/llvm-objcopy.exe" --dump-section ".hip_fat=$Output/measurement.hipfb" "$Output/measurement.exe" "$Output/measurement.inspect.exe"
& "$Sdk/lib/llvm/bin/clang-offload-bundler.exe" --type=o --list "--input=$Output/measurement.hipfb"
~~~

This build script was executed against a clean engine archive. The native AOT code object was inspected for `hipv4-amdgcn-amd-amdhsa--gfx1151`. Apply both research patches to a separate clean copy of the engine with `git apply`, then rebuild the probe binaries. Both patches were checked against the pinned source. The copied GGML DLLs must match the frozen runtime fingerprint in source provenance.

The following invocations were exercised in lease-guarded PowerShell runs with the pinned SDK on PATH. Set `$LeasePath` to the shared lease file. Select new attempt paths on every invocation so raw evidence can be audited separately.

~~~powershell
$env:PATH = "$Sdk/bin;$env:PATH"
$lease = [IO.File]::Open($LeasePath, 'Open', 'ReadWrite', 'None')
try {
    & "$Output/measurement.exe" timing > "$Results/timing.csv" 2> "$Results/timing.log"
    & "$Output/measurement.exe" bandwidth > "$Results/bandwidth.csv" 2> "$Results/bandwidth.log"
    & "$Output/matrix_probe.exe" > "$Results/matrix.csv" 2> "$Results/matrix.log"
    Remove-Item Env:GGML_CUDA_DISABLE_GRAPHS -ErrorAction SilentlyContinue
    & "$Output/block_probe.exe" $Q8 > "$Results/block-q8.csv" 2> "$Results/block-q8.log"
    & "$Output/fixed_graphs.exe" $Q8 ar "$Results/ar-baseline" > "$Results/ar-baseline.csv" 2> "$Results/ar-baseline.log"
    $env:YUE2_EXPERIMENT_Q8_QKV_VIEWS = '1'
    & "$Output/fixed_graphs.exe" $Q8 ar "$Results/ar-qkv" > "$Results/ar-qkv.csv" 2> "$Results/ar-qkv.log"
    Remove-Item Env:YUE2_EXPERIMENT_Q8_QKV_VIEWS
    & "$Output/fixed_graphs.exe" $Q8 nar "$Results/nar-baseline" > "$Results/nar-baseline.csv" 2> "$Results/nar-baseline.log"
    $env:YUE2_EXPERIMENT_NAR_KV_LAYOUT_CAST = '1'
    & "$Output/fixed_graphs.exe" $Q8 nar "$Results/nar-cast" > "$Results/nar-cast.csv" 2> "$Results/nar-cast.log"
    Remove-Item Env:YUE2_EXPERIMENT_NAR_KV_LAYOUT_CAST
    & "$Output/vae_full_context.exe" $Vae $Latent "$Results/vae-direct" > "$Results/vae-direct.csv" 2> "$Results/vae-direct.log"
    python scripts/yr_perf_1_0/cold_baseline.py --engine "$RuntimeBin/yue-synth.exe" --model $Q8 --vae $Vae --request $EnRequest --output-root "$Results/songs" --slot A1-en
} finally {
    $lease.Dispose()
}
python -m scripts.yr_perf_1_2.audit_fixed ar "$Results/ar-baseline" "$Results/ar-qkv"
python -m scripts.yr_perf_1_2.audit_fixed nar "$Results/nar-baseline" "$Results/nar-cast"
python -m scripts.yr_perf_1_2.mutate_fixed "$Results/ar-baseline" "$Results/nar-baseline" "$Results/mutation.json"
python -m pytest -q tests/yr_perf_1_0 tests/yr_perf_1_1 tests/yr_perf_1_2 tests/test_wsb_resume.py
python scripts/public_evidence_guard.py
~~~

For the 525-frame RED, use the frozen `neural-codec` and `--vae-core 512 --vae-halo 16` on ROCm0. The existing untiled reference calls core 1024. This file length enters the direct decode branch. In the canonical GEMM test, copy the frozen short activation into columns 496–524 of the 525-column array and compare common columns 499–524. The MAT probe and input tap collection are described in the [1.1 reproduction](../windows_gfx1151_yr_perf_1_1/REPRODUCTION_WINDOWS.md). Logging from the ROCm SDK is captured locally with `ROCBLAS_LAYER=9`.

Both complete-song baseline receipts were audited by running `scripts/yr_perf_1_0/audit_observations.py` on each engine log and WAV. Frozen input and raw tensors/audio are required to reproduce the exact hashes. Public CSVs carry timings, workload and hashes. The progress and qualification limits are in the [Chinese report](FINAL_REPORT_CN.md).
