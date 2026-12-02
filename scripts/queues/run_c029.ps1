# C-029 non-linear synthetic design (D-013a, D-015 GPU, D-016 shap-select budget).
# Waits for another job to exit (max 2 heavy jobs), then runs the full grid at BelowNormal and
# samples GPU memory every 10 s into results\synthetic\nonlinear_gpu_mem.log (peak at the end).
param([int]$WaitPid = 0)
$ErrorActionPreference = "Continue"
$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $root
$b = "<conda>"
$env:Path = "$b;$b\Library\mingw-w64\bin;$b\Library\usr\bin;$b\Library\bin;$b\Scripts;$env:Path"
(Get-Process -Id $PID).PriorityClass = "BelowNormal"
if ($WaitPid) { Wait-Process -Id $WaitPid -ErrorAction SilentlyContinue }
$log = Join-Path $root "results\synthetic\nonlinear_run.log"
$mem = Join-Path $root "results\synthetic\nonlinear_gpu_mem.log"
Add-Content $mem "[$(Get-Date -Format s)] start (GPU memory used, MiB, whole GPU)" -Encoding utf8
$p = Start-Process -FilePath "$b\envs\cs-svf\python.exe" -WindowStyle Hidden -PassThru `
    -ArgumentList "-u", "-W", "ignore", "scripts\run_nonlinear_synthetic.py", "--n-jobs", "4", "--device", "cuda" `
    -RedirectStandardOutput $log -RedirectStandardError "$log.err"
$p.PriorityClass = "BelowNormal"
$peak = 0
while (-not $p.HasExited) {
    $m = [int](((nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits) -split "`n")[0])
    if ($m -gt $peak) { $peak = $m; Add-Content $mem "[$(Get-Date -Format s)] new peak $peak" -Encoding utf8 }
    Start-Sleep 10
}
Add-Content $mem "[$(Get-Date -Format s)] done, exit $($p.ExitCode), peak $peak MiB" -Encoding utf8
