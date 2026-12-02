# Full benchmark queue (C-020, frozen-2026-10-21). One of two parallel queues; each
# gets every other dataset in n x p order. Log: results_full\full_<Name>.log
# Each run.py call gets a wall-clock limit (-CapHours, 24 by default; it was 3 h before D-009);
# on timeout the process tree is killed and the call is rerun (D-009, below). Calls already complete are skipped, so a queue
# can be restarted on the same dataset list without redoing work.
param([Parameter(Mandatory)][int[]]$Datasets, [Parameter(Mandatory)][string]$Name, [int]$WaitPid = 0, [double]$CapHours = 24)
if ($WaitPid) { Wait-Process -Id $WaitPid -ErrorAction SilentlyContinue }  # start after another queue exits
$ErrorActionPreference = "Continue"
$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $root
$b = "<conda>"
$env:Path = "$b;$b\Library\mingw-w64\bin;$b\Library\usr\bin;$b\Library\bin;$b\Scripts;$env:Path"
(Get-Process -Id $PID).PriorityClass = "BelowNormal"
$resDir = Join-Path $root "results_full"
New-Item -ItemType Directory -Force $resDir | Out-Null
$log = Join-Path $resDir "full_$Name.log"
$limitMs = [int]($CapHours * 3600 * 1000)   # D-009: 24 h by default, a safety net against a hung process
function Log($m) {
    for ($i = 0; $i -lt 20; $i++) {
        try { Add-Content -Path $log -Value "[$(Get-Date -Format s)] $m" -Encoding utf8 -ErrorAction Stop; return }
        catch { Start-Sleep -Milliseconds 500 }
    }
}

$ranking = "random", "anova", "mi", "mrmr", "relieff", "l1_lr", "gain", "perm",
           "shap_topk", "rus_shap_topk", "perclass_shap_topk", "pineda_mi"
$runs = @(@("all", ""), @("cs_svf", ""), @("cs_svf_global", ""))
foreach ($s in $ranking + "boruta", "rfecv") { $runs += , @($s, "") }
foreach ($s in $ranking) { $runs += , @($s, "cs_svf_global") }
$runs += , @("cs_svf_rank", ""); $runs += , @("cs_svf_rank", "cs_svf_global")

# D-009: a timed-out call is rerun up to $maxReruns times. run.py reuses the subsets
# cached for finished folds, so each rerun resumes. The cap was raised from 3 h to 24 h at [author]'s
# request, so reruns now only matter if a call hangs.
$maxReruns = 2
$nFolds = 10

# A call is done when every classifier file has an ok row for each of the 10 folds.
function Done($d, $label) {
    foreach ($c in "xgb", "rf", "lr") {
        $f = Join-Path $resDir "$d\${label}__$c.csv"
        if (-not (Test-Path $f)) { return $false }
        $ok = @(Import-Csv $f | Where-Object status -eq "ok" | ForEach-Object { "$($_.repeat):$($_.fold)" } | Sort-Object -Unique)
        if ($ok.Count -lt $nFolds) { return $false }
    }
    return $true
}

Log "queue $Name start (pid $PID): datasets $($Datasets -join ', ')"
Log "D-009: per-call cap $CapHours h (safety net); timed-out calls are rerun up to $maxReruns times from their cached folds"
foreach ($d in $Datasets) {
    foreach ($r in $runs) {
        $sel = $r[0]; $kf = $r[1]
        $extra = if ($kf) { "--k-from $kf" } else { "" }
        $label = if ($kf) { "$sel@eq" } else { $sel }
        if (Done $d $label) { Log "skip $d $label (already complete)"; continue }
        if ($kf) {
            $refs = @(Get-ChildItem (Join-Path $resDir "$d\subsets") -Filter "${kf}_r*_f*.json" -ErrorAction SilentlyContinue)
            if ($refs.Count -lt $nFolds) { Log "skip $d $label (only $($refs.Count) of $nFolds $kf reference subsets)"; continue }
        }
        for ($attempt = 0; $attempt -le $maxReruns; $attempt++) {
            Log "begin $d $label$(if ($attempt) { " (rerun $attempt)" })"
            $cmd = "`"$b\Scripts\conda.exe`" run -n cs-svf --no-capture-output python -u run.py --dataset $d --selector $sel $extra --n-jobs 4 --results-dir `"$resDir`" >> `"$log`" 2>&1"
            $p = Start-Process -FilePath cmd.exe -ArgumentList "/c", "`"$cmd`"" -WindowStyle Hidden -PassThru
            $null = $p.Handle  # keeps ExitCode readable after exit
            if ($p.WaitForExit($limitMs)) { Log "end $d $label exit $($p.ExitCode)"; break }
            taskkill /PID $p.Id /T /F | Out-Null
            Log "$(if ($attempt -lt $maxReruns) { 'rerunning after' } else { 'timeout' }) $d $label (attempt $($attempt + 1) of $($maxReruns + 1) hit the $CapHours h cap)"
        }
    }
}
Log "queue $Name done"
