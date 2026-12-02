# Queue B: pilot baselines, own size and equal size (C-016/C-017). Log: results\pilot_baselines.log
# Each run.py call gets a 3-hour wall-clock limit; on timeout the process tree is killed.
$ErrorActionPreference = "Continue"
$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $root
$b = "<conda>"
$env:Path = "$b;$b\Library\mingw-w64\bin;$b\Library\usr\bin;$b\Library\bin;$b\Scripts;$env:Path"
(Get-Process -Id $PID).PriorityClass = "BelowNormal"
$log = Join-Path $root "results\pilot_baselines.log"
$limitMs = 3 * 3600 * 1000
# retry: the child's redirect handle can still hold the log briefly after exit
function Log($m) {
    for ($i = 0; $i -lt 20; $i++) {
        try { Add-Content -Path $log -Value "[$(Get-Date -Format s)] $m" -Encoding utf8 -ErrorAction Stop; return }
        catch { Start-Sleep -Milliseconds 500 }
    }
}

$both = "random", "anova", "mi", "mrmr", "relieff", "l1_lr", "gain", "perm",
        "shap_topk", "rus_shap_topk", "perclass_shap_topk", "pineda_mi"
$runs = @(@("cs_svf_rank", ""), @("cs_svf_rank", "cs_svf"))
foreach ($s in $both) { $runs += , @($s, ""); $runs += , @($s, "cs_svf") }
$runs += , @("boruta", ""); $runs += , @("rfecv", "")

Log "queue B start (pid $PID)"
foreach ($d in 35, 181, 30, 40707, 1106) {
    foreach ($r in $runs) {
        $sel = $r[0]; $kf = $r[1]
        $extra = if ($kf) { "--k-from $kf" } else { "" }
        $name = if ($kf) { "$sel@eq" } else { $sel }
        Log "begin $d $name"
        $cmd = "`"$b\Scripts\conda.exe`" run -n cs-svf --no-capture-output python -u run.py --dataset $d --selector $sel $extra --n-jobs 4 >> `"$log`" 2>&1"
        $p = Start-Process -FilePath cmd.exe -ArgumentList "/c", "`"$cmd`"" -WindowStyle Hidden -PassThru
        $null = $p.Handle  # keeps ExitCode readable after exit
        if (-not $p.WaitForExit($limitMs)) {
            taskkill /PID $p.Id /T /F | Out-Null
            Log "timeout $d $name"
        } else {
            Log "end $d $name exit $($p.ExitCode)"
        }
    }
}
Log "queue B done"
