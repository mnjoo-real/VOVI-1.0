param([Parameter(Mandatory=$true)][string]$PlanPath)
$ErrorActionPreference = 'Stop'
$plan = Get-Content -LiteralPath $PlanPath -Raw -Encoding UTF8 | ConvertFrom-Json
$expectedRoot = 'C:\Users\mnjoo\Desktop\VOVI\emotion-dataset'
$resolvedRoot = (Resolve-Path -LiteralPath $plan.dataset_root).Path.TrimEnd('\')
if ($resolvedRoot -ne $expectedRoot) { throw 'Unexpected dataset root' }
$rootPrefix = $resolvedRoot + '\'
$completedCount = 0
# Validate every absolute path before creating or moving anything.
foreach ($item in $plan.moves) {
    $sourcePath = [IO.Path]::GetFullPath($item.source)
    $targetPath = [IO.Path]::GetFullPath($item.destination)
    if (-not $sourcePath.StartsWith($rootPrefix,[StringComparison]::OrdinalIgnoreCase) -or
        -not $targetPath.StartsWith($rootPrefix,[StringComparison]::OrdinalIgnoreCase)) { throw 'Move escaped dataset root' }
    if ([IO.Path]::GetDirectoryName($sourcePath) -ne $resolvedRoot) { throw 'Only loose root files may move' }
    if ([IO.Path]::GetFileName($sourcePath) -ne [IO.Path]::GetFileName($targetPath) -or
        [IO.Path]::GetExtension($sourcePath) -ne '.wav') { throw 'Unexpected filename change' }
    if (-not (Test-Path -LiteralPath $sourcePath -PathType Leaf)) { throw "Missing source: $sourcePath" }
    if ((Get-Item -LiteralPath $sourcePath).Length -ne $item.bytes) { throw "Source size changed: $sourcePath" }
    if (Test-Path -LiteralPath $targetPath) { throw "Destination exists: $targetPath" }
}
foreach ($directory in $plan.create_directories) {
    $directoryPath = [IO.Path]::GetFullPath($directory)
    if (-not $directoryPath.StartsWith($rootPrefix,[StringComparison]::OrdinalIgnoreCase) -or
        [IO.Path]::GetDirectoryName($directoryPath) -ne $resolvedRoot) { throw 'Invalid destination directory' }
    if (-not (Test-Path -LiteralPath $directoryPath)) { New-Item -ItemType Directory -Path $directoryPath | Out-Null }
}
foreach ($item in $plan.moves) {
    Move-Item -LiteralPath $item.source -Destination $item.destination -ErrorAction Stop
    $completedCount++
    if ($completedCount % 1000 -eq 0) { Write-Output "Moved $completedCount/$($plan.move_count) WAVs" }
}
$result = [ordered]@{completed_moves=$completedCount;expected_moves=$plan.move_count;dataset_root=$resolvedRoot;no_overwrite=$true}
$result | ConvertTo-Json | Set-Content -LiteralPath ([IO.Path]::Combine([IO.Path]::GetDirectoryName([IO.Path]::GetFullPath($PlanPath)),'emotion_dataset_reorganization_result.json')) -Encoding UTF8
Write-Output "Completed $completedCount moves without overwriting files"
