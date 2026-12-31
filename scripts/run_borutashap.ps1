# BorutaShap comparison, launched as a Windows Scheduled Task (see register_borutashap_task.ps1).
# Order: timing (fold 0:0 of thyroid-new, satimage, letter), full main arm, random-forest arm, synthetic cells,
# BorutaPy check. Every step skips finished work, so after a restart just start the task again.
$ErrorActionPreference = "Continue"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$b = "<conda>"
$env:Path = "$b;$b\Library\mingw-w64\bin;$b\Library\usr\bin;$b\Library\bin;$b\Scripts;$env:Path"
$env:PYTHONUTF8 = "1"
$main = "$b\envs\cs-svf\python.exe"
$bs = "<workdir>\envs\borutashap\Scripts\python.exe"
(Get-Process -Id $PID).PriorityClass = "BelowNormal"      # children inherit it
# Keep Windows from idling to sleep while this process runs (ends with the process; closing the lid still sleeps).
Add-Type -Namespace Win32 -Name Power -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint f);'
[void][Win32.Power]::SetThreadExecutionState([uint32]2147483649)

function Step($name, $stepArgs) {
    Write-Output "[$(Get-Date -Format s)] STEP $name start"
    & $main -u -W ignore scripts\run_borutashap.py --python $bs --n-jobs 4 @stepArgs
    Write-Output "[$(Get-Date -Format s)] STEP $name exit $LASTEXITCODE"
}
Write-Output "[$(Get-Date -Format s)] borutashap run start (pid $PID)"
Step "timing" @("--part", "real", "--arm", "borutashap", "--datasets", "40682", "182", "6", "--folds", "0:0")
Step "real-main" @("--part", "real", "--arm", "borutashap")
Step "real-rf" @("--part", "real", "--arm", "borutashap_rf")
Step "synthetic" @("--part", "synthetic")
Step "borutapy" @("--part", "borutapy")
Write-Output "[$(Get-Date -Format s)] ALL STEPS FINISHED"
