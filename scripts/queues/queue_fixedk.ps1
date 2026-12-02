# Fixed-k SHAP top-k stability check (D-024, E16). Evaluation only: cssvf/ and run.py unchanged.
# Recomputes the shap_topk ranking scores per outer fold into results_fixedk\ (resumable), then
# writes analysis\stability_fixedk\outputs\fixedk_summary.md. BelowNormal priority, 4 threads
# (the benchmark setting, so the stored rankings should reproduce). Refuses to start if a python
# process from the cs-svf env is running (other Pythons, e.g. idle MCP servers, do not block).
param([int]$Threads = 4)
$ErrorActionPreference = "Continue"
$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $root
$b = "<conda>"
$py = "$b\envs\cs-svf\python.exe"
$env:Path = "$b;$b\Library\mingw-w64\bin;$b\Library\usr\bin;$b\Library\bin;$b\Scripts;$env:Path"
foreach ($v in "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS") {
    Set-Item "env:$v" "$Threads"
}
$out = Join-Path $root "results_fixedk"
New-Item -ItemType Directory -Force $out | Out-Null
$log = Join-Path $out "fixedk.log"
if (Get-CimInstance Win32_Process -Filter "Name like 'python%'" | Where-Object { $_.ExecutablePath -like '*\envs\cs-svf\python.exe' }) {
    Add-Content $log "[$(Get-Date -Format s)] refused: a cs-svf env python process is running" -Encoding utf8
    exit 1
}
$script = "analysis\stability_fixedk\fixedk_stability.py"
Add-Content $log "[$(Get-Date -Format s)] begin score threads $Threads" -Encoding utf8
$p = Start-Process -FilePath $py -WindowStyle Hidden -PassThru -ArgumentList @("-u", "-W", "ignore", $script, "score", ".", "--n-jobs", "$Threads") `
    -RedirectStandardOutput "$log.score.out" -RedirectStandardError "$log.score.err"
$null = $p.Handle   # cache the handle, or ExitCode is blank after a -PassThru start
$p.PriorityClass = "BelowNormal"
$p.WaitForExit()
Add-Content $log "[$(Get-Date -Format s)] score exit $($p.ExitCode)" -Encoding utf8
$p = Start-Process -FilePath $py -WindowStyle Hidden -PassThru -Wait -ArgumentList @("-u", "-W", "ignore", $script, "analyze", ".", "analysis\stability_fixedk\outputs") `
    -RedirectStandardOutput "$log.analyze.out" -RedirectStandardError "$log.analyze.err"
Add-Content $log "[$(Get-Date -Format s)] analyze exit $($p.ExitCode)" -Encoding utf8
Add-Content $log "[$(Get-Date -Format s)] end" -Encoding utf8
