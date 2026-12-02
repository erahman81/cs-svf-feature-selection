# D-013 ablations A3-A8, run one part after another as a single heavy job (max 2 heavy jobs).
# Waits for another job to exit first. Order: pilot (feeds analysis_final_v2), then the CPU
# synthetic part, then the GPU synthetic part (D-015). Logs in results\synthetic\d013_ablations_*.log.
# -Parts runs a subset (used to resume synthetic-gpu after D-017).
param([int]$WaitPid = 0, [string[]]$Parts = @("pilot", "synthetic-cpu", "synthetic-gpu"))
$ErrorActionPreference = "Continue"
$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $root
$b = "<conda>"
$env:Path = "$b;$b\Library\mingw-w64\bin;$b\Library\usr\bin;$b\Library\bin;$b\Scripts;$env:Path"
(Get-Process -Id $PID).PriorityClass = "BelowNormal"
if ($WaitPid) { Wait-Process -Id $WaitPid -ErrorAction SilentlyContinue }
foreach ($part in $Parts) {
    $log = Join-Path $root ("results\synthetic\d013_ablations_" + $part.Replace("-", "_") + ".log")
    Add-Content $log "[$(Get-Date -Format s)] begin $part" -Encoding utf8
    $p = Start-Process -FilePath "$b\envs\cs-svf\python.exe" -WindowStyle Hidden -PassThru -Wait `
        -ArgumentList "-u", "-W", "ignore", "scripts\run_d013_ablations.py", "--part", $part, "--n-jobs", "4" `
        -RedirectStandardOutput "$log.out" -RedirectStandardError "$log.err"
    Add-Content $log "[$(Get-Date -Format s)] end $part exit $($p.ExitCode)" -Encoding utf8
}
