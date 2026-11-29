# Applies only the explicit, user-approved per-file manifest. No recursive delete.
param([switch]$ValidateOnly)
$ErrorActionPreference = 'Stop'
$taskRoot = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..')).TrimEnd('\')
$expectedRoot = 'C:\Users\1\Desktop\edge_full_joint'
if (-not $taskRoot.Equals($expectedRoot, [StringComparison]::OrdinalIgnoreCase)) { throw 'Unexpected workspace' }
$auditRoot = Join-Path $taskRoot 'runs\results\STORAGE_CLEANUP_20261129'
$planPath = Join-Path $auditRoot 'deletion_plan.json'
$receiptPath = Join-Path $auditRoot 'deletion_receipt.json'
$journalPath = Join-Path $auditRoot 'deletion_journal.jsonl'
$utf8 = New-Object System.Text.UTF8Encoding($false)
$plan = Get-Content -LiteralPath $planPath -Raw -Encoding UTF8 | ConvertFrom-Json
if (-not $plan.root.Equals($taskRoot, [StringComparison]::OrdinalIgnoreCase)) { throw 'Manifest workspace mismatch' }
if ($plan.scope -ne 'runs only') { throw 'Unexpected scope' }
$protected = @(19,23,28,29,37,41,43,55,56,61,75,76,77,78,79,80,81,82,84,85,86,87,88,89,90,91,60,62,63,64,65,66,67,68,69,70,71,72,73,74)
$legacyKeep = @(
    'runs/archive/legacy/runs/exp016/seed20261113/train.jsonl',
    'runs/archive/legacy/runs/exp016/seed20261114/train.jsonl',
    'runs/archive/legacy/runs/exp018/main/seed20261113/train.jsonl',
    'runs/archive/legacy/runs/exp018/main/seed20261114/train.jsonl'
)
$tracked = New-Object 'System.Collections.Generic.HashSet[string]' ([StringComparer]::OrdinalIgnoreCase)
git -C $taskRoot ls-files | ForEach-Object { [void]$tracked.Add($_) }
if ($LASTEXITCODE -ne 0) { throw 'Cannot inspect Git tracked files' }
$already = @{}
$deleted = New-Object 'System.Collections.Generic.List[object]'
$failed = New-Object 'System.Collections.Generic.List[object]'
if (Test-Path -LiteralPath $journalPath) {
    Get-Content -LiteralPath $journalPath -Encoding UTF8 | ForEach-Object {
        if ($_.Trim()) {
            $j = $_ | ConvertFrom-Json
            if ($j.status -eq 'deleted') { $already[$j.path] = $j; $deleted.Add($j) }
        }
    }
}
function Assert-ContainedPath([string]$relative) {
    if ([IO.Path]::IsPathRooted($relative) -or $relative -match '(^|[\\/])\.\.([\\/]|$)') { throw "Unsafe relative path: $relative" }
    $absolute = [IO.Path]::GetFullPath((Join-Path $taskRoot $relative))
    $runsPrefix = (Join-Path $taskRoot 'runs') + '\'
    if (-not $absolute.StartsWith($runsPrefix, [StringComparison]::OrdinalIgnoreCase)) { throw "Outside runs: $absolute" }
    $cursor = $absolute
    while (-not $cursor.Equals($taskRoot, [StringComparison]::OrdinalIgnoreCase)) {
        if (Test-Path -LiteralPath $cursor) {
            $item = Get-Item -LiteralPath $cursor -Force
            if ($item.Attributes -band [IO.FileAttributes]::ReparsePoint) { throw "Reparse point: $cursor" }
        }
        $cursor = [IO.Path]::GetDirectoryName($cursor)
        if (-not $cursor) { throw 'Path traversal escaped workspace' }
    }
    return $absolute
}
$seen = New-Object 'System.Collections.Generic.HashSet[string]' ([StringComparer]::OrdinalIgnoreCase)
$validated = New-Object 'System.Collections.Generic.List[object]'
# Complete preflight before deleting any file.
$protectedInventory = Get-Content -LiteralPath (Join-Path $auditRoot 'protected_inventory.json') -Raw -Encoding UTF8 | ConvertFrom-Json
foreach ($p in $protectedInventory.PSObject.Properties) {
    $item = Get-Item -LiteralPath (Join-Path $taskRoot $p.Name) -Force
    $mtime = [long](($item.LastWriteTimeUtc.Ticks - 621355968000000000L) * 100L)
    if ($item.Length -ne $p.Value.bytes -or $mtime -ne [long]$p.Value.mtime_ns) { throw "Protected file changed: $($p.Name)" }
}
foreach ($e in $plan.deletions) {
    $name = [string]$e.path
    if (-not $seen.Add($name)) { throw "Duplicate deletion entry: $name" }
    if ($tracked.Contains($name)) { throw "Tracked file: $name" }
    $absolute = Assert-ContainedPath $name
    if ($e.category -eq 'legacy') {
        if (-not $name.StartsWith('runs/archive/legacy/')) { throw 'Invalid legacy scope' }
        if ($name -match '^runs/archive/legacy/(evidence|checks)/' -or $name -in $legacyKeep -or
            [IO.Path]::GetDirectoryName($absolute) -eq (Join-Path $taskRoot 'runs\archive\legacy')) { throw "Protected legacy file: $name" }
    } elseif ($e.category -in @('model','physical_ledger')) {
        if ($name -notmatch '^runs/results/EXP(\d{3})/') { throw "Invalid experiment path: $name" }
        if ([int]$Matches[1] -in $protected) { throw "Protected experiment: $name" }
        if ($e.category -eq 'model' -and -not $name.EndsWith('.pt')) { throw 'Invalid model extension' }
        if ($e.category -eq 'physical_ledger') {
            if (-not $e.compact -or -not $e.compact_sha256) { throw 'Missing preserved evidence' }
            $compact = Assert-ContainedPath $e.compact
            if (-not $compact.StartsWith($auditRoot + '\compact\', [StringComparison]::OrdinalIgnoreCase)) { throw 'Invalid compact destination' }
            if ((Get-FileHash -LiteralPath $compact -Algorithm SHA256).Hash.ToLowerInvariant() -ne $e.compact_sha256) { throw "Compact mismatch: $name" }
        }
    } else { throw "Unknown category: $($e.category)" }
    if ($already.ContainsKey($name)) {
        if (Test-Path -LiteralPath $absolute) { throw "Previously deleted file reappeared: $name" }
        if ($already[$name].sha256 -ne $e.sha256) { throw 'Journal identity mismatch' }
        continue
    }
    $item = Get-Item -LiteralPath $absolute -Force
    if ($item.PSIsContainer -or $item.Length -ne $e.bytes) { throw "File identity/size mismatch: $name" }
    if ((Get-FileHash -LiteralPath $absolute -Algorithm SHA256).Hash.ToLowerInvariant() -ne $e.sha256) { throw "SHA256 mismatch: $name" }
    $validated.Add([PSCustomObject]@{ entry=$e; absolute=$absolute })
}
Write-Output "Preflight passed: $($validated.Count) files; prior deletions $($deleted.Count)."
if ($ValidateOnly) { return }
$start = [DateTimeOffset]::Now.ToString('o')
foreach ($v in $validated) {
    $e = $v.entry
    try {
        # Recheck containment immediately before mutation. Native PowerShell only.
        $absolute = Assert-ContainedPath $e.path
        Remove-Item -LiteralPath $absolute -Force -ErrorAction Stop
        $r = [PSCustomObject]@{ path=$e.path; bytes=$e.bytes; sha256=$e.sha256; category=$e.category; status='deleted' }
        [IO.File]::AppendAllText($journalPath, ($r | ConvertTo-Json -Compress) + "`n", $utf8)
        $deleted.Add($r)
    } catch {
        $failed.Add([PSCustomObject]@{path=$e.path; error=$_.Exception.Message})
    }
}
$receipt = [PSCustomObject]@{ started=$start; completed=[DateTimeOffset]::Now.ToString('o');
    plan_sha256=(Get-FileHash -LiteralPath $planPath -Algorithm SHA256).Hash.ToLowerInvariant();
    deleted=@($deleted.ToArray()); failed=@($failed.ToArray()) }
$tmp = $receiptPath + '.tmp'
[IO.File]::WriteAllText($tmp, ($receipt | ConvertTo-Json -Depth 12), $utf8)
Move-Item -LiteralPath $tmp -Destination $receiptPath -Force
Write-Output "Deleted $($deleted.Count) files. Failures: $($failed.Count). Receipt: $receiptPath"
if ($failed.Count) { exit 2 }
