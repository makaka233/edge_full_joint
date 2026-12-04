param(
  [Parameter(ValueFromRemainingArguments=$true)][string[]] $Arguments
)
Push-Location $PSScriptRoot
try {
  python -m edge_joint @Arguments
  $runExit = $LASTEXITCODE
} finally { Pop-Location }
exit $runExit
