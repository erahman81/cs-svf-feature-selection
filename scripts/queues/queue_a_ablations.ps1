# Queue A: pre-registered synthetic ablations (C-018). Log: results\ablations.log
# run_ablations.py skips cells already in its CSV, so a relaunch resumes.
param([string[]]$Designs = @("main", "signflip", "signflip_mc100"))
$ErrorActionPreference = "Continue"
$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $root
$b = "<conda>"
$env:Path = "$b;$b\Library\mingw-w64\bin;$b\Library\usr\bin;$b\Library\bin;$b\Scripts;$env:Path"
(Get-Process -Id $PID).PriorityClass = "BelowNormal"
$log = Join-Path $root "results\ablations.log"
function Log($m) {
    for ($i = 0; $i -lt 20; $i++) {
        try { Add-Content -Path $log -Value "[$(Get-Date -Format s)] $m" -Encoding utf8 -ErrorAction Stop; return }
        catch { Start-Sleep -Milliseconds 500 }
    }
}

Log "queue A start (pid $PID): $($Designs -join ', ')"
foreach ($design in $Designs) {
    Log "begin design $design"
    cmd /c "`"$b\Scripts\conda.exe`" run -n cs-svf --no-capture-output python -u scripts\run_ablations.py --design $design --n-jobs 4 >> `"$log`" 2>&1"
    Log "end design $design exit $LASTEXITCODE"
}
Log "queue A done"

