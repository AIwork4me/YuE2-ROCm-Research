[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Engine,
    [Parameter(Mandatory)][string]$Ggml,
    [Parameter(Mandatory)][string]$Imports,
    [Parameter(Mandatory)][string]$RuntimeBin,
    [Parameter(Mandatory)][string]$Output
)
$ErrorActionPreference = 'Stop'
Get-Command cl.exe -ErrorAction Stop | Out-Null
$Engine = (Resolve-Path -LiteralPath $Engine).Path
$Ggml = (Resolve-Path -LiteralPath $Ggml).Path
$Imports = (Resolve-Path -LiteralPath $Imports).Path
$RuntimeBin = (Resolve-Path -LiteralPath $RuntimeBin).Path
$Output = (New-Item -ItemType Directory -Path $Output).FullName
$arguments = @(
    '/nologo', '/std:c++17', '/EHsc', '/MD', '/O2', '/DGGML_SHARED',
    "/I$Engine/src", "/I$Engine", "/I$Ggml/include", "/I$Engine/vendor/yyjson",
    "/Fo:$Output/ar_context_scaling.obj", "/Fe:$Output/ar_context_scaling.exe",
    "$PSScriptRoot/ar_context_scaling.cpp",
    "$Imports/ggml/src/ggml.lib", "$Imports/ggml/src/ggml-base.lib", "$Imports/yyjson.lib"
)
& cl.exe @arguments
if ($LASTEXITCODE -ne 0) { throw "Compiler exited $LASTEXITCODE" }
foreach ($dll in 'ggml.dll', 'ggml-base.dll', 'ggml-cpu.dll', 'ggml-hip.dll') {
    Copy-Item -LiteralPath "$RuntimeBin/$dll" -Destination $Output
}
Get-FileHash -Algorithm SHA256 "$Output/ar_context_scaling.exe"
