# Registers and starts the scheduled task "cssvf-borutashap" (same pattern as "dupaudit-full").
$root = Split-Path -Parent $PSScriptRoot
$out = Join-Path $root "results_borutashap_2026_12_28"
New-Item -ItemType Directory -Force $out | Out-Null
$cmd = "/c powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts\run_borutashap.ps1 >> results_borutashap_2026_12_28\run.log 2>> results_borutashap_2026_12_28\run.err.log"
$a = New-ScheduledTaskAction -Execute "cmd.exe" -Argument $cmd -WorkingDirectory $root
$s = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -ExecutionTimeLimit ([TimeSpan]::Zero) -MultipleInstances IgnoreNew
$p = New-ScheduledTaskPrincipal -UserId "$env:USERDOMAIN\$env:USERNAME" -LogonType Interactive
Register-ScheduledTask -TaskName "cssvf-borutashap" -Action $a -Settings $s -Principal $p | Out-Null
Start-ScheduledTask -TaskName "cssvf-borutashap"
Get-ScheduledTask -TaskName "cssvf-borutashap" | Select-Object TaskName, State
