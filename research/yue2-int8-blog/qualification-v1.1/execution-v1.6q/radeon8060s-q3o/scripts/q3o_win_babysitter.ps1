# Windows-side babysitter for the formal Q3O run on the Radeon 8060S (mission R3).
#
# WHY THIS EXISTS: a Windows process that is started from inside WSL keeps the WSL interop console alive for
# its whole lifetime, so `powershell.exe Start-Process ... -PassThru` invoked from WSL blocks until the child
# exits (observed: 120-180 s timeouts, PID None, no watchdog). Long-lived Windows processes must therefore be
# started from the Windows side. The WSL supervisor (q3o_supervisor_win.py) writes LAUNCH_request.json into the
# bridge dir; this script starts q3o_win_worker.py + q3o_mem_watchdog_win.py, writes LAUNCH_result.json with both
# PIDs and keeps a WINDOWS_WORKER_STATE.json heartbeat. Stop it by creating STOP_babysitter in the bridge dir.
#
# usage (Windows PowerShell, from the repo's radeon8060s-q3o/scripts directory):
#   powershell -NoProfile -ExecutionPolicy Bypass -File q3o_win_babysitter.ps1 `
#       -Python <python.exe of the gfx1151 env> -BridgeDir <shared NTFS dir> -LogDir <log dir>
param(
  [Parameter(Mandatory = $true)][string]$Python,
  [Parameter(Mandatory = $true)][string]$BridgeDir,
  [Parameter(Mandatory = $true)][string]$LogDir,
  [int]$PollSeconds = 5,
  [double]$MaxHours = 48
)
$ErrorActionPreference = 'Continue'
New-Item -ItemType Directory -Force -Path $BridgeDir, $LogDir | Out-Null
Remove-Item -Force "$BridgeDir\STOP_babysitter" -ErrorAction SilentlyContinue
$lastReq = $null
$worker = $null; $watchdog = $null
$t0 = Get-Date
Write-Output "BABYSITTER_START $(Get-Date -Format o) pid $PID"
while ($true) {
  if (Test-Path "$BridgeDir\STOP_babysitter") { Write-Output "STOP requested"; break }
  if (((Get-Date) - $t0).TotalHours -gt $MaxHours) { Write-Output "MaxHours reached"; break }
  if (Test-Path "$BridgeDir\LAUNCH_request.json") {
    try {
      $req = Get-Content -Raw "$BridgeDir\LAUNCH_request.json" | ConvertFrom-Json
      if ($req.req_id -ne $lastReq) {
        $lastReq = $req.req_id
        $outDir = $req.out_dir
        New-Item -ItemType Directory -Force -Path $outDir | Out-Null
        Remove-Item -Force "$outDir\WATCHDOG_TRIP.json" -ErrorAction SilentlyContinue
        $name = Split-Path $outDir -Leaf
        $wa = @('-I', "$($req.script)", '--model-dir', "$($req.model_dir)", '--out-dir', "$outDir", '--mode', 'serve', '--placement', "$($req.placement)",
                '--n-resident', "$($req.n_resident)", '--port', "$($req.port)", '--token-file', "$($req.token_file)", '--verify-sha256', "$($req.identity)")
        $worker = Start-Process -FilePath $Python -ArgumentList $wa -WorkingDirectory "$($req.workdir)" `
            -RedirectStandardOutput "$LogDir\$name`_worker_stdout.log" -RedirectStandardError "$LogDir\$name`_worker_stderr.log" -WindowStyle Hidden -PassThru
        Start-Sleep -Seconds 2
        $wda = @('-I', "$($req.watchdog_script)", '--pid', "$($worker.Id)", '--out-dir', "$outDir", '--min-available-gib', "$($req.min_available_gib)",
                 '--max-committed-gib', "$($req.max_committed_gib)", '--wall-min', "$($req.wall_min)")
        $watchdog = Start-Process -FilePath $Python -ArgumentList $wda -WorkingDirectory "$($req.workdir)" `
            -RedirectStandardOutput "$LogDir\$name`_watchdog_stdout.log" -RedirectStandardError "$LogDir\$name`_watchdog_stderr.log" -WindowStyle Hidden -PassThru
        @{ req_id = $req.req_id; worker_pid = $worker.Id; watchdog_pid = $watchdog.Id; launched_utc = (Get-Date).ToUniversalTime().ToString('o') } |
            ConvertTo-Json -Compress | Set-Content -Encoding ascii "$BridgeDir\LAUNCH_result.json"
        Write-Output "LAUNCHED req=$($req.req_id) worker=$($worker.Id) watchdog=$($watchdog.Id)"
      }
    } catch { Write-Output "LAUNCH_ERROR $_"; @{ req_id = $lastReq; error = "$_" } | ConvertTo-Json -Compress | Set-Content -Encoding ascii "$BridgeDir\LAUNCH_result.json" }
  }
  $alive = $false; $wpid = $null
  if ($worker -ne $null) { $p = Get-Process -Id $worker.Id -ErrorAction SilentlyContinue; if ($p) { $alive = $true; $wpid = $worker.Id } }
  @{ ts = (Get-Date).ToUniversalTime().ToString('o'); babysitter_pid = $PID; worker_pid = $wpid; worker_alive = $alive; last_req = $lastReq } |
      ConvertTo-Json -Compress | Set-Content -Encoding ascii "$BridgeDir\WINDOWS_WORKER_STATE.json"
  Start-Sleep -Seconds $PollSeconds
}
Write-Output "BABYSITTER_END $(Get-Date -Format o)"
