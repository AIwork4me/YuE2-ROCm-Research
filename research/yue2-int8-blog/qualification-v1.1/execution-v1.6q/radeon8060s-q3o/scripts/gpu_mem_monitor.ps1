# Windows-side GPU/system memory sampler for the Q3O run (observation only).
# Usage: powershell -NoProfile -File gpu_mem_monitor.ps1 -Out <csv> -IntervalSec 5 -Minutes 600
param(
  [string]$Out = "gpu_mem_windows.csv",
  [int]$IntervalSec = 5,
  [double]$Minutes = 600
)
$ErrorActionPreference = "Continue"
$end = (Get-Date).AddMinutes($Minutes)
"# windows host GPU/system memory samples (bytes)" | Set-Content -Encoding UTF8 $Out
"ts,dedicated_usage_bytes,shared_usage_bytes,total_committed_bytes,host_free_physical_gb,host_commit_used_gb,adapter" | Add-Content -Encoding UTF8 $Out
while ((Get-Date) -lt $end) {
  try {
    $c = Get-Counter "\GPU Adapter Memory(*)\Dedicated Usage","\GPU Adapter Memory(*)\Shared Usage","\GPU Adapter Memory(*)\Total Committed" -ErrorAction Stop
    $samples = $c.CounterSamples | Where-Object { $_.InstanceName -match "1141f" -or ($_.CookedValue -gt 100MB -and $_.Path -match "Dedicated") }
    $ded = ($samples | Where-Object { $_.Path -match "Dedicated" } | Measure-Object CookedValue -Sum).Sum
    $sha = ($samples | Where-Object { $_.Path -match "Shared" } | Measure-Object CookedValue -Sum).Sum
    $com = ($samples | Where-Object { $_.Path -match "Total Committed" } | Measure-Object CookedValue -Sum).Sum
    $os = Get-CimInstance Win32_OperatingSystem
    $ts = (Get-Date).ToUniversalTime().ToString("yyyy-MM-ddTHH:mm:ssZ")
    "$ts,$([math]::Round($ded,0)),$([math]::Round($sha,0)),$([math]::Round($com,0)),$([math]::Round($os.FreePhysicalMemory*1KB/1GB,2)),$([math]::Round(($os.TotalVirtualMemorySize-$os.FreeVirtualMemory)*1KB/1GB,2)),AMD Radeon 8060S" | Add-Content -Encoding UTF8 $Out
  } catch {
    $ts = (Get-Date).ToUniversalTime().ToString("yyyy-MM-ddTHH:mm:ssZ")
    "$ts,error=$($_.Exception.Message),,,,," | Add-Content -Encoding UTF8 $Out
  }
  Start-Sleep -Seconds $IntervalSec
}
