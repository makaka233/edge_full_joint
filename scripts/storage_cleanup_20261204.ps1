$ErrorActionPreference = 'Stop'
$taskRoot = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$resultsRoot = [IO.Path]::GetFullPath((Join-Path $taskRoot 'runs/results'))
$auditRoot = Join-Path $resultsRoot 'STORAGE_CLEANUP_20261204'
$planPath = Join-Path $auditRoot 'deletion_plan.json'
$expectedHash = (Get-Content -LiteralPath (Join-Path $auditRoot 'deletion_plan.sha256') -Raw).Trim()
if ((Get-FileHash -LiteralPath $planPath -Algorithm SHA256).Hash.ToLowerInvariant() -ne $expectedHash) { throw 'Plan hash mismatch' }
$plan = Get-Content -LiteralPath $planPath -Raw -Encoding UTF8 | ConvertFrom-Json
if ($plan.root -ne $taskRoot) { throw 'Workspace mismatch' }
$receiptPath = Join-Path $auditRoot 'deletion_receipt.jsonl'
if (Test-Path -LiteralPath $receiptPath) { throw 'Receipt exists; do not silently repeat cleanup' }
$checkedDirectories = [Collections.Generic.HashSet[string]]::new([StringComparer]::OrdinalIgnoreCase)
$targets = @()
# Validate every absolute path before the first deletion. Never recurse-delete.
foreach ($entry in $plan.deletions) {
    $target = [IO.Path]::GetFullPath((Join-Path $taskRoot $entry.path))
    if (-not $target.StartsWith($resultsRoot + '\', [StringComparison]::OrdinalIgnoreCase)) { throw "Out-of-scope path: $target" }
    $relative = $target.Substring($resultsRoot.Length + 1)
    $experiment = $relative.Split('\')[0]
    if ($experiment -in @('EXP114', 'EXP115') -or $experiment -notmatch '^EXP\d+') { throw "Protected path: $target" }
    if ($entry.path -in $plan.required_paths) { throw "Required dependency: $target" }
    $item = Get-Item -LiteralPath $target -Force
    if ($item.PSIsContainer -or $item.Length -ne $entry.bytes) { throw "Identity changed: $target" }
    if (($item.Attributes -band [IO.FileAttributes]::ReparsePoint) -ne 0) { throw "Reparse file: $target" }
    $directory = $item.Directory
    while ($null -ne $directory -and $directory.FullName -ne $taskRoot) {
        if ($checkedDirectories.Add($directory.FullName)) {
            if (($directory.Attributes -band [IO.FileAttributes]::ReparsePoint) -ne 0) { throw "Reparse directory: $($directory.FullName)" }
        }
        $directory = $directory.Parent
    }
    $targets += [pscustomobject]@{path=$target; record=$entry}
}
$started = [DateTimeOffset]::Now.ToString('o')
$writer = [IO.StreamWriter]::new($receiptPath, $false, [Text.UTF8Encoding]::new($false))
$writer.AutoFlush = $true
$deletedBytes = [long]0
$deletedCount = 0
try {
    foreach ($target in $targets) {
        Remove-Item -LiteralPath $target.path -Force
        $deletedBytes += $target.record.bytes
        $deletedCount++
        $writer.WriteLine((@{path=$target.record.path; bytes=$target.record.bytes; deleted_at=[DateTimeOffset]::Now.ToString('o')} | ConvertTo-Json -Compress))
    }
} finally {
    $writer.Dispose()
    @{started=$started; ended=[DateTimeOffset]::Now.ToString('o'); deleted_files=$deletedCount; deleted_bytes=$deletedBytes; planned_files=$targets.Count; complete=($deletedCount -eq $targets.Count); plan_sha256=$expectedHash} |
        ConvertTo-Json | Set-Content -LiteralPath (Join-Path $auditRoot 'deletion_completion.json') -Encoding UTF8
}
Write-Output ("Deleted {0} files, {1:N3} GiB. EXP114 and EXP115 excluded." -f $deletedCount, ($deletedBytes / 1GB))
