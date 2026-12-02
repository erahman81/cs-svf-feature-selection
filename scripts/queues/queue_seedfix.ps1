# Audit item 1 (Nov 6, 2026): rerun every synthetic study with collision-free seeds
# (scripts/synthetic_seeds.py). One heavy job, steps strictly one after another, BelowNormal.
# The old CSVs must already be in results\_superseded_seed_collision_2026-11-06\synthetic\.
# Every runner skips finished cells, so a relaunch resumes. -Steps runs a subset.
# Log: results\synthetic\seedfix_queue.log (one "begin"/"end ... exit N" line per step);
# per-step stdout/stderr in results\synthetic\seedfix_<step>.out/.err.
param([string[]]$Steps = @("main", "signflip", "abl_main", "abl_signflip", "abl_signflip_mc100",
                            "baselines", "contrast", "d013_cpu", "d013_gpu", "nonlinear"))
$ErrorActionPreference = "Continue"
$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $root
$b = "<conda>"
$py = "$b\envs\cs-svf\python.exe"
$env:Path = "$b;$b\Library\mingw-w64\bin;$b\Library\usr\bin;$b\Library\bin;$b\Scripts;$env:Path"
(Get-Process -Id $PID).PriorityClass = "BelowNormal"
$syn = Join-Path $root "results\synthetic"
New-Item -ItemType Directory -Force $syn | Out-Null
$log = Join-Path $syn "seedfix_queue.log"
function Log($m) { Add-Content -Path $log -Value "[$(Get-Date -Format s)] $m" -Encoding utf8 }

$busy = Get-CimInstance Win32_Process -Filter "Name like 'python%'" |
    Where-Object { $_.CommandLine -like "*envs\cs-svf*" -and $_.ProcessId -ne $PID }
if ($busy) { Log "refused: a cs-svf python is running ($($busy.ProcessId -join ', '))"; exit 1 }

$args_ = @{
    main               = @("scripts\run_synthetic.py", "--n-jobs", "4")
    signflip           = @("scripts\run_synthetic.py", "--sign-flip", "--n-jobs", "4")
    abl_main           = @("scripts\run_ablations.py", "--design", "main", "--n-jobs", "4")
    abl_signflip       = @("scripts\run_ablations.py", "--design", "signflip", "--n-jobs", "4")
    abl_signflip_mc100 = @("scripts\run_ablations.py", "--design", "signflip_mc100", "--n-jobs", "4")
    baselines          = @("scripts\run_synthetic_baselines.py", "--n-jobs", "4")
    contrast           = @("scripts\run_contrast_vs_raw.py", "--n-jobs", "4")
    d013_cpu           = @("scripts\run_d013_ablations.py", "--part", "synthetic-cpu", "--n-jobs", "4")
    d013_gpu           = @("scripts\run_d013_ablations.py", "--part", "synthetic-gpu", "--n-jobs", "4")
    nonlinear          = @("scripts\run_nonlinear_synthetic.py", "--n-jobs", "4", "--device", "cuda")
}

Log "queue start (pid $PID): $($Steps -join ', ')"
foreach ($s in $Steps) {
    Log "begin $s"
    $p = Start-Process -FilePath $py -WindowStyle Hidden -PassThru -Wait `
        -ArgumentList (@("-u", "-W", "ignore") + $args_[$s]) `
        -RedirectStandardOutput (Join-Path $syn "seedfix_$s.out") -RedirectStandardError (Join-Path $syn "seedfix_$s.err")
    Log "end $s exit $($p.ExitCode)"
    if ($p.ExitCode -ne 0) { Log "queue stopped after failed step $s"; exit 2 }
}
Log "queue done"
