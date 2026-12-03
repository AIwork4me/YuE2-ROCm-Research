[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$LeasePath,
    [Parameter(Mandatory)][string]$Executable,
    [string[]]$WorkerArguments = @()
)

$ErrorActionPreference = 'Stop'
if (Test-Path Env:HSA_OVERRIDE_GFX_VERSION) {
    throw 'Remove the architecture override before running a physical experiment.'
}
$resolvedLease = (Resolve-Path -LiteralPath $LeasePath).Path
$lease = [IO.File]::Open($resolvedLease, 'Open', 'ReadWrite', 'None')
try {
    & $Executable @WorkerArguments
    exit $LASTEXITCODE
} finally {
    $lease.Dispose()
}
