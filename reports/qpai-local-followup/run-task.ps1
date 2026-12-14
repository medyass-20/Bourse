$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
$taskName = 'QuantAmplitude-DailyCycle'
$python = Join-Path $PSScriptRoot 'venv/Scripts/python.exe'
$workDir = Join-Path $PSScriptRoot 'cycle'
$seed = Join-Path $repo 'reports/qpai-prospective-2026-12-14/prospective/signals.sqlite3'
$logs = Join-Path $PSScriptRoot 'logs'
New-Item -ItemType Directory -Path $logs -Force | Out-Null

$started = [datetime]::UtcNow
$stamp = $started.ToString('yyyyMMddTHHmmssfffZ') + '-' + $PID
$stdout = Join-Path $logs "$stamp.stdout.log"
$stderr = Join-Path $logs "$stamp.stderr.log"
$entry = [ordered]@{
    task = $taskName
    started_at_utc = $started.ToString('o')
    finished_at_utc = $null
    next_run_at_utc = $null
    exit_code = 1
    status = 'error'
    reason = $null
    scheduler_error = $null
    stdout = [IO.Path]::GetFileName($stdout)
    stderr = [IO.Path]::GetFileName($stderr)
}
try {
    $arguments = '-B -X utf8 -m QuantPilot_Risk_AI.risk_ai.daily_cycle --work-dir "{0}" --seed-archive "{1}"' -f $workDir, $seed
    $process = Start-Process -FilePath $python -ArgumentList $arguments -WorkingDirectory $repo `
        -WindowStyle Hidden -RedirectStandardOutput $stdout -RedirectStandardError $stderr -Wait -PassThru
    $entry.exit_code = $process.ExitCode
    $statePath = Join-Path $workDir 'daily_status.json'
    if ((Test-Path -LiteralPath $statePath) -and (Get-Item -LiteralPath $statePath).LastWriteTimeUtc -ge $started) {
        $cycle = Get-Content -LiteralPath $statePath -Raw -Encoding UTF8 | ConvertFrom-Json
        $entry.status = $cycle.status
        $entry.reason = $cycle.reason
        $entry['cycle'] = $cycle
    } elseif ($entry.exit_code -ne 0) {
        $detail = ([string](Get-Content -LiteralPath $stderr -Raw -Encoding UTF8)).Trim()
        $entry.reason = if ($detail) { $detail } else { "daily_cycle a retourne le code $($entry.exit_code) sans nouvel etat." }
    } else {
        $entry.exit_code = 1
        $entry.reason = 'Le cycle a termine sans produire de nouvel etat.'
    }
} catch {
    $entry.exit_code = 1
    $entry.status = 'error'
    $entry.reason = $_.Exception.Message
} finally {
    $entry.finished_at_utc = [datetime]::UtcNow.ToString('o')
    try {
        $next = (Get-ScheduledTaskInfo -TaskName $taskName).NextRunTime
        if ($next -and $next.Year -gt 2000) {
            $entry.next_run_at_utc = $next.ToUniversalTime().ToString('o')
        }
    } catch {
        $entry.scheduler_error = $_.Exception.Message
    }
    $entry | ConvertTo-Json -Depth 8 -Compress | Add-Content -LiteralPath (Join-Path $logs 'runs.jsonl') -Encoding UTF8
    $temp = Join-Path $logs "$stamp.json"
    $entry | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $temp -Encoding UTF8
    $last = Join-Path $logs 'last-run.json'
    if (Test-Path -LiteralPath $last) {
        [IO.File]::Replace($temp, $last, [System.Management.Automation.Language.NullString]::Value)
    } else {
        [IO.File]::Move($temp, $last)
    }
}
exit $entry.exit_code
