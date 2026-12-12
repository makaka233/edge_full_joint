param([Parameter(Mandatory=$true)][int]$Driver, [Parameter(Mandatory=$true)][string]$OutputFile)
$ErrorActionPreference = 'Stop'
if (Test-Path -LiteralPath $OutputFile) { throw 'Choose a new metrics path' }
$instance = Get-Process -Id $Driver
while (-not $instance.HasExited) {
    $all = Get-CimInstance Win32_Process -Filter "Name='python.exe'"
    $ids = @($Driver)
    for ($depth = 0; $depth -lt 4; $depth++) {
        $ids += @($all | Where-Object { $_.ParentProcessId -in $ids } | Select-Object -ExpandProperty ProcessId)
    }
    $all | Where-Object { $_.ProcessId -in $ids } | ForEach-Object {
        [pscustomobject]@{
            utc = [DateTime]::UtcNow.ToString("o")
            pid = $_.ProcessId
            parent = $_.ParentProcessId
            rss_bytes = $_.WorkingSetSize
            peak_rss_kib = $_.PeakWorkingSetSize
            kernel_100ns = $_.KernelModeTime
            user_100ns = $_.UserModeTime
        }
    } | Export-Csv -NoTypeInformation -Append -LiteralPath $OutputFile
    Start-Sleep -Seconds 5
}
