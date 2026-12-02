# Audit items 5 and 7 (Nov 6, 2026), real-data lane, evaluation only, CPU, BelowNormal.
#   powershap_sel   Powershap selection on 22 datasets x 10 folds in the separate env ps045
#                   (shap 0.45.1, numpy 1.26.4, xgboost 2.1.4) -> results_powershap_shap045/
#   powershap_eval  the same cached subsets re-scored in the cs-svf env, so the classifiers run
#                   on exactly the benchmark package versions (rows from ps045 kept in _ps045_env_rows/)
#   archive         per-instance predictions for every results_full row (analysis/audit/archive_predictions.py)
# -WaitPid waits for another job (e.g. the synthetic queue) to exit first. Every step resumes.
# Log: results_audit\audit_real_queue.log
param([int]$WaitPid = 0, [string[]]$Steps = @("powershap_sel", "powershap_eval", "archive"))
$ErrorActionPreference = "Continue"
$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $root
$b = "<conda>"
(Get-Process -Id $PID).PriorityClass = "BelowNormal"
$out = Join-Path $root "results_audit"
New-Item -ItemType Directory -Force $out | Out-Null
$log = Join-Path $out "audit_real_queue.log"
function Log($m) { Add-Content -Path $log -Value "[$(Get-Date -Format s)] $m" -Encoding utf8 }
if ($WaitPid) { Log "waiting for pid $WaitPid"; Wait-Process -Id $WaitPid -ErrorAction SilentlyContinue }
$folds = @(foreach ($r in 0..1) { foreach ($f in 0..4) { "${r}:$f" } })
$ps = Join-Path $root "results_powershap_shap045"

function Step($name, $exe, $envdir, [string[]]$a) {
    Log "begin $name"
    $env:Path = "$envdir;$envdir\Library\mingw-w64\bin;$envdir\Library\bin;$b;$b\Library\bin;$env:Path"
    $p = Start-Process -FilePath $exe -WindowStyle Hidden -PassThru -Wait -ArgumentList $a `
        -RedirectStandardOutput (Join-Path $out "$name.out") -RedirectStandardError (Join-Path $out "$name.err")
    Log "end $name exit $($p.ExitCode)"
    return $p.ExitCode
}

Log "queue start (pid $PID): $($Steps -join ', ')"
foreach ($s in $Steps) {
    switch ($s) {
        "powershap_sel" {
            $rc = Step $s "$b\envs\ps045\python.exe" "$b\envs\ps045" @("-u", "-W", "ignore", "analysis\audit\run_powershap_shap045.py")
        }
        "powershap_eval" {
            $keep = Join-Path $ps "_ps045_env_rows"
            if (-not (Test-Path $keep)) {
                New-Item -ItemType Directory -Force $keep | Out-Null
                Get-ChildItem $ps -Directory | Where-Object { $_.Name -match '^\d+$' } | ForEach-Object {
                    New-Item -ItemType Directory -Force (Join-Path $keep $_.Name) | Out-Null
                    Copy-Item (Join-Path $_.FullName "*.csv") (Join-Path $keep $_.Name)
                }
                Log "ps045-env rows copied to $keep"
            }
            $rc = Step $s "$b\envs\cs-svf\python.exe" "$b\envs\cs-svf" (@("-u", "-W", "ignore", "scripts\run_real_extra_baselines.py",
                "--selectors", "powershap", "--results-dir", $ps, "--folds") + $folds)
        }
        "archive" {
            $rc = Step $s "$b\envs\cs-svf\python.exe" "$b\envs\cs-svf" @("-u", "-W", "ignore", "analysis\audit\archive_predictions.py", ".", "--n-jobs", "4")
        }
    }
    if ($rc -ne 0) { Log "queue stopped after failed step $s"; exit 2 }
}
Log "queue done"
