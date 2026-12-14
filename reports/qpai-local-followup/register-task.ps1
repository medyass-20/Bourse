$ErrorActionPreference = 'Stop'
$taskName = 'QuantAmplitude-DailyCycle'
$repo = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
$owner = [Security.Principal.WindowsIdentity]::GetCurrent().Name
$shell = (Get-Command powershell.exe).Source
$runner = Join-Path $PSScriptRoot 'run-task.ps1'
$arguments = '-NoProfile -NonInteractive -WindowStyle Hidden -ExecutionPolicy RemoteSigned -File "{0}"' -f $runner
$action = New-ScheduledTaskAction -Execute $shell -Argument $arguments -WorkingDirectory $repo
$triggers = foreach ($time in '07:30', '12:30', '22:30') {
    New-ScheduledTaskTrigger -Weekly -DaysOfWeek Monday,Tuesday,Wednesday,Thursday,Friday -At $time
}
$principal = New-ScheduledTaskPrincipal -UserId $owner -LogonType Interactive -RunLevel Limited
$settings = New-ScheduledTaskSettingsSet -MultipleInstances IgnoreNew -StartWhenAvailable `
    -ExecutionTimeLimit (New-TimeSpan -Minutes 20) -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
Register-ScheduledTask -TaskName $taskName -Action $action -Trigger $triggers -Principal $principal `
    -Settings $settings -Description 'Publication NYSE et association des resultats QuantAmplitude.' | Out-Null
Start-ScheduledTask -TaskName $taskName
Get-ScheduledTask -TaskName $taskName | Select-Object TaskName, State, @{Name='UserId';Expression={$_.Principal.UserId}}
Get-ScheduledTaskInfo -TaskName $taskName | Select-Object LastRunTime, NextRunTime, LastTaskResult
