# Queue B2: after queue B exits, rerun boruta wherever its rows have status=error
# (pre-5d93c95 fallback_ bookkeeping bug). Same 3-hour limit. Log: results\pilot_baselines.log
param([int]$WaitPid = 0)
$ErrorActionPreference = "Continue"
$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $root
$b = "<conda>"
$env:Path = "$b;$b\Library\mingw-w64\bin;$b\Library\usr\bin;$b\Library\bin;$b\Scripts;$env:Path"
(Get-Process -Id $PID).PriorityClass = "BelowNormal"
$log = Join-Path $root "results\pilot_baselines.log"
$limitMs = 3 * 3600 * 1000
function Log($m) {
    for ($i = 0; $i -lt 20; $i++) {
        try { Add-Content -Path $log -Value "[$(Get-Date -Format s)] $m" -Encoding utf8 -ErrorAction Stop; return }
        catch { Start-Sleep -Milliseconds 500 }
    }
}

if ($WaitPid) { Wait-Process -Id $WaitPid -ErrorAction SilentlyContinue }
Log "queue B2 start (pid $PID)"
foreach ($d in 35, 181, 30, 40707, 1106) {
    $csvs = Get-ChildItem "results\$d\boruta__*.csv" -ErrorAction SilentlyContinue
    if (-not $csvs) { Log "skip $d boruta (no rows)"; continue }
    $err = @($csvs | ForEach-Object { Import-Csv $_.FullName } | Where-Object status -eq "error").Count
    if ($err -eq 0) { Log "skip $d boruta (no error rows)"; continue }
    Log "begin $d boruta (rerun, $err error rows)"
    $cmd = "`"$b\Scripts\conda.exe`" run -n cs-svf --no-capture-output python -u run.py --dataset $d --selector boruta --n-jobs 4 >> `"$log`" 2>&1"
    $p = Start-Process -FilePath cmd.exe -ArgumentList "/c", "`"$cmd`"" -WindowStyle Hidden -PassThru
    $null = $p.Handle
    if (-not $p.WaitForExit($limitMs)) {
        taskkill /PID $p.Id /T /F | Out-Null
        Log "timeout $d boruta"
    } else {
        Log "end $d boruta exit $($p.ExitCode)"
    }
}
Log "queue B2 done"
