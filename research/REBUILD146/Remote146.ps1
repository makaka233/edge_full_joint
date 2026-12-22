[CmdletBinding()]
param(
    [Parameter(Mandatory=$true,Position=0)]
    [ValidateSet('Prepare','Check','Start','Resume','Status','Export')]
    [string]$Mode,
    [string]$Repo = 'E:\HQS\edge_full_joint',
    [string]$Python = 'python'
)
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
function Assert-ReleaseFile([string]$File,[string]$Digest) {
    if ((Get-FileHash -LiteralPath $File -Algorithm SHA256).Hash -ne $Digest) {
        throw "Incorrect SHA256 for $File"
    }
}
function Invoke-ReleaseGit {
    & git @args
    if ($LASTEXITCODE -ne 0) { throw "Git failed with exit code $LASTEXITCODE" }
}
function Invoke-DeploymentStep([string]$Step) {
    & $Exe -B -u -m training.deployment rebuild146 $Step
    if ($LASTEXITCODE -ne 0) { throw "rebuild146 $Step exited with code $LASTEXITCODE" }
}
$Exe = (Get-Command $Python -CommandType Application | Select-Object -First 1).Source
$meta = Get-Content -LiteralPath (Join-Path $PSScriptRoot 'release.json') -Raw -Encoding UTF8 | ConvertFrom-Json
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:PYTHONIOENCODING='utf-8'
Push-Location -LiteralPath $Repo
try {
    $project = (Get-Location).Path
    $gitRoot = (Resolve-Path -LiteralPath (Invoke-ReleaseGit rev-parse --show-toplevel)).Path
    if ($gitRoot -ne $project) {throw 'Repo must be the existing checkout root'}
    $out = Join-Path $project 'runs\results\REBUILD146'
    $inputs = Join-Path $out 'inputs'
    if ($Mode -eq 'Prepare') {
        if (Test-Path -LiteralPath (Join-Path $out 'manifest.json')) {throw 'Run exists. Use Status.'}
        if (Invoke-ReleaseGit status --porcelain --untracked-files=no) {throw 'Tracked changes present. Preserve your work before switching.'}
        $bundle = Join-Path $PSScriptRoot 'source.bundle'
        Assert-ReleaseFile $bundle $meta.bundle
        foreach ($item in $meta.inputs) {
            if ($item.name -notin @('engine.dll','transfer.npz')) {throw 'Unexpected input'}
            Assert-ReleaseFile (Join-Path $PSScriptRoot $item.name) $item.sha256
            $to = Join-Path $inputs $item.name
            if (Test-Path -LiteralPath $to) {Assert-ReleaseFile $to $item.sha256}
        }
        if ((Invoke-ReleaseGit rev-parse HEAD) -ne $meta.commit) {
            Invoke-ReleaseGit bundle verify $bundle
            Invoke-ReleaseGit fetch $bundle 'refs/heads/rebuild/REBUILD146'
            if ((Invoke-ReleaseGit rev-parse FETCH_HEAD) -ne $meta.commit) {throw 'Bundle mismatch'}
            Invoke-ReleaseGit switch --detach $meta.commit
        }
        New-Item -ItemType Directory -Path $inputs -Force | Out-Null
        foreach ($item in $meta.inputs) {
            $to = Join-Path $inputs $item.name
            if (-not (Test-Path -LiteralPath $to)) {
                Copy-Item -LiteralPath (Join-Path $PSScriptRoot $item.name) -Destination $to
            }
            Assert-ReleaseFile $to $item.sha256
        }
    }
    if ((Invoke-ReleaseGit rev-parse HEAD) -ne $meta.commit) {throw 'Checkout is not the release revision. Use Prepare.'}
    if ($Mode -in @('Prepare','Check')) { Invoke-DeploymentStep 'check' }
    elseif ($Mode -in @('Start','Resume')) {
        $exists = Test-Path -LiteralPath (Join-Path $out 'manifest.json')
        if (($Mode -eq 'Resume') -ne $exists) {throw 'Start requires a new run. Resume requires an existing manifest.'}
        if ($Mode -eq 'Start') {Invoke-DeploymentStep 'check'}
        $id = Get-Date -Format 'yyyyMMdd-HHmmss-fff'
        $log = Join-Path $out "$id.log"
        $err = Join-Path $out "$id.err"
        $worker = Start-Process -FilePath $Exe -WorkingDirectory $project -WindowStyle Hidden -PassThru -ArgumentList @('-B','-u','-m','training.deployment','rebuild146',$Mode.ToLowerInvariant()) -RedirectStandardOutput $log -RedirectStandardError $err
        Write-Output "Launched PID $($worker.Id). Check progress with Status."
        Write-Output "stdout $log"
        Write-Output "stderr $err"
    } else {Invoke-DeploymentStep $Mode.ToLowerInvariant()}
} finally {
    Pop-Location
}
