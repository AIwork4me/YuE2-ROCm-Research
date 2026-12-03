[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Sdk,
    [Parameter(Mandatory)][string]$Engine,
    [Parameter(Mandatory)][string]$Ggml,
    [Parameter(Mandatory)][string]$Imports,
    [Parameter(Mandatory)][string]$RuntimeBin,
    [Parameter(Mandatory)][string]$Output
)
$ErrorActionPreference = 'Stop'
$Sdk = (Resolve-Path -LiteralPath $Sdk).Path
$Engine = (Resolve-Path -LiteralPath $Engine).Path
$Ggml = (Resolve-Path -LiteralPath $Ggml).Path
$Imports = (Resolve-Path -LiteralPath $Imports).Path
$RuntimeBin = (Resolve-Path -LiteralPath $RuntimeBin).Path
Get-Command cl.exe -ErrorAction Stop | Out-Null
$Output = (New-Item -ItemType Directory -Path $Output).FullName

function Invoke-Compiler([string]$Executable, [string[]]$Arguments) {
    & $Executable @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Compiler exited $LASTEXITCODE" }
}

$env:ROCM_PATH = $Sdk
$env:PATH = "$Sdk/bin;$env:PATH"
Invoke-Compiler "$Sdk/bin/hipcc.exe" @(
    '--offload-arch=gfx1151', "--rocm-device-lib-path=$Sdk/lib/llvm/amdgcn/bitcode",
    '-std=c++17', '-O3', "$PSScriptRoot/measurement.hip", '-o', "$Output/measurement.exe"
)
Invoke-Compiler 'cl.exe' @(
    '/nologo', '/std:c++17', '/EHsc', '/MD', '/O2', '/D__HIP_PLATFORM_AMD__',
    "/I$Sdk/include", "/Fo:$Output/matrix_probe.obj", "/Fe:$Output/matrix_probe.exe",
    "$PSScriptRoot/matrix_probe.cpp", "$Sdk/lib/amdhip64.lib", "$Sdk/lib/hipblas.lib"
)

foreach ($Name in @('vae_full_context', 'fixed_graphs', 'block_probe')) {
    $Args = @(
        '/nologo', '/std:c++17', '/EHsc', '/MD', '/O2', '/DGGML_SHARED',
        "/I$Engine/src", "/I$Engine", "/I$Ggml/include", "/I$Engine/vendor/yyjson",
        "/Fo:$Output/$Name.obj", "/Fe:$Output/$Name.exe", "$PSScriptRoot/$Name.cpp",
        "$Imports/ggml/src/ggml.lib", "$Imports/ggml/src/ggml-base.lib"
    )
    if ($Name -eq 'vae_full_context') {
        $Args += 'psapi.lib'
    } else {
        $Args += "$Imports/yyjson.lib"
    }
    Invoke-Compiler 'cl.exe' $Args
}
foreach ($Dll in @('ggml-base.dll', 'ggml-cpu.dll', 'ggml-hip.dll', 'ggml.dll')) {
    Copy-Item -LiteralPath "$RuntimeBin/$Dll" -Destination $Output
}
