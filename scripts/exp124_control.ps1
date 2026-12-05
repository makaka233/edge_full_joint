param([ValidateSet('smoke','main','pause','resume','report')][string]$Mode='main')
$ErrorActionPreference='Stop'
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
if ($Mode -eq 'report') { python -B -m scripts.exp124_finalize --require-complete; exit $LASTEXITCODE }
if ($Mode -eq 'pause') { python -B -m scripts.exp124_run pause; exit $LASTEXITCODE }
$pythonPath=(Get-Command python).Source
$outputDir=Join-Path (Get-Location) 'runs/results/EXP124'
$stamp=Get-Date -Format 'yyyyMMdd_HHmmss'
$launcher=Start-Process -FilePath $pythonPath -ArgumentList @('-B','-m','scripts.exp124_run',$Mode) -WorkingDirectory (Get-Location).Path -WindowStyle Hidden -PassThru -RedirectStandardOutput (Join-Path $outputDir "$Mode.$stamp.launcher.stdout.log") -RedirectStandardError (Join-Path $outputDir "$Mode.$stamp.launcher.stderr.log")
if ($Mode -in @('main','resume')) {
    $handler=Start-Process -FilePath $pythonPath -ArgumentList @('-B','-m','scripts.exp124_after','--pid',"$($launcher.Id)") -WorkingDirectory (Get-Location).Path -WindowStyle Hidden -PassThru -RedirectStandardOutput (Join-Path $outputDir "after.$stamp.stdout.log") -RedirectStandardError (Join-Path $outputDir "after.$stamp.stderr.log")
    Write-Output "Launcher PID $($launcher.Id); one-shot completion handler PID $($handler.Id)."
} else { Write-Output "Smoke launcher PID $($launcher.Id)." }
