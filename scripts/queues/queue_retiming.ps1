# Isolated re-timing (D-013a item 3, E15). Evaluation only: run.py and run_real_extra_baselines.py
# unchanged, fresh results dir so no cached subset or time is reused. One process at a time,
# fixed threads, Normal priority, laptop otherwise idle (the script refuses to start if another
# python process is running). Folds: repeat 0, folds 0-4. Logs in results_retiming\retiming.log.
# Shap-select is skipped on micro-mass (1515) and GCM (1106): it never completed there in the
# benchmark (budget or package error, results_summary section 9).
param([int]$Threads = 8, [string[]]$Folds = @("0:0", "0:1", "0:2", "0:3", "0:4"))
$ErrorActionPreference = "Continue"
$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $root
$b = "<conda>"
$py = "$b\envs\cs-svf\python.exe"
$env:Path = "$b;$b\Library\mingw-w64\bin;$b\Library\usr\bin;$b\Library\bin;$b\Scripts;$env:Path"
foreach ($v in "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS") {
    Set-Item "env:$v" "$Threads"
}
$out = Join-Path $root "results_retiming"
New-Item -ItemType Directory -Force $out | Out-Null
$log = Join-Path $out "retiming.log"
if (Get-CimInstance Win32_Process -Filter "Name like 'python%'") {
    Add-Content $log "[$(Get-Date -Format s)] refused: another python process is running" -Encoding utf8
    exit 1
}
$datasets = @(39, 1466, 6, 1515, 1106)   # ecoli, cardiotocography, letter, micro-mass, GCM
$core = @("all", "cs_svf_global", "shap_topk", "boruta", "mrmr")
Add-Content $log "[$(Get-Date -Format s)] begin threads $Threads folds $($Folds -join ' ') host $env:COMPUTERNAME" -Encoding utf8
foreach ($d in $datasets) {
    foreach ($s in $core) {
        # Relative path: Start-Process does not quote arguments, and the repo path contains spaces.
        $a = @("-u", "-W", "ignore", "run.py", "--dataset", "$d", "--selector", $s, "--n-jobs", "$Threads",
               "--results-dir", "results_retiming", "--folds") + $Folds
        $p = Start-Process -FilePath $py -WindowStyle Hidden -PassThru -Wait -ArgumentList $a `
            -RedirectStandardOutput "$log.$d.$s.out" -RedirectStandardError "$log.$d.$s.err"
        Add-Content $log "[$(Get-Date -Format s)] $d $s exit $($p.ExitCode)" -Encoding utf8
    }
    $extra = if ($d -in 1515, 1106) { @("powershap") } else { @("powershap", "shap_select") }
    foreach ($s in $extra) {
        $a = @("-u", "-W", "ignore", "scripts\run_real_extra_baselines.py", "--datasets", "$d", "--selectors", $s,
               "--n-jobs", "$Threads", "--results-dir", "results_retiming", "--folds") + $Folds
        $p = Start-Process -FilePath $py -WindowStyle Hidden -PassThru -Wait -ArgumentList $a `
            -RedirectStandardOutput "$log.$d.$s.out" -RedirectStandardError "$log.$d.$s.err"
        Add-Content $log "[$(Get-Date -Format s)] $d $s exit $($p.ExitCode)" -Encoding utf8
    }
}
Add-Content $log "[$(Get-Date -Format s)] end" -Encoding utf8
