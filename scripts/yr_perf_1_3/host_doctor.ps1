[CmdletBinding()]
param()

$env:WSL_UTF8 = '1'
$wsl = [ordered]@{}
foreach ($query in '--version', '--status', '-l -v') {
    $arguments = $query.Split(' ')
    $lines = & wsl.exe @arguments 2>&1
    $wsl[$query] = @{exit_code = $LASTEXITCODE; output = @($lines | ForEach-Object { "$_" })}
}
$video = Get-CimInstance Win32_VideoController -ErrorAction Stop |
    Where-Object Name -Match 'AMD' | Select-Object Name, DriverVersion
$os = Get-CimInstance Win32_OperatingSystem -ErrorAction Stop |
    Select-Object Caption, Version, BuildNumber, FreePhysicalMemory
$system = Get-CimInstance Win32_ComputerSystem -ErrorAction Stop |
    Select-Object TotalPhysicalMemory
$cpu = Get-CimInstance Win32_Processor -ErrorAction Stop |
    Select-Object Name, NumberOfCores, NumberOfLogicalProcessors
[ordered]@{
    wsl = $wsl
    video = @($video)
    os = $os
    system = $system
    cpu = @($cpu)
    wslconfig_present = Test-Path -LiteralPath (Join-Path ([Environment]::GetFolderPath('UserProfile')) '.wslconfig')
} | ConvertTo-Json -Depth 6
