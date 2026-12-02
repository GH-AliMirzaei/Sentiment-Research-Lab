param(
    [Parameter(Mandatory=$true)][string]$ZipPath,
    [string]$RunId = (Get-Date -Format 'yyyyMMdd-HHmmss')
)
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
$repo = git -C $Root rev-parse --show-toplevel 2>$null
if ($LASTEXITCODE -ne 0) { throw 'Copy paper-reproductions inside your existing Git repository first.' }
$inputZip = (Resolve-Path -LiteralPath $ZipPath).Path
$target = Join-Path $Root "results/p02_sdgcn/$RunId"
if (Test-Path -LiteralPath $target) { throw "Result destination already exists: $target" }
Add-Type -AssemblyName System.IO.Compression
$archive = [System.IO.Compression.ZipFile]::OpenRead($inputZip)
try {
    $allowed = @('metrics.json', 'environment.json', 'confusion_matrix.csv', 'SUMMARY.md')
    foreach($entry in $archive.Entries) {
        if ($allowed -notcontains $entry.FullName) { throw "Unexpected file in archive: $($entry.FullName)" }
    }
    $required = @('metrics.json','environment.json')
    foreach($filename in $required) {
        if ($archive.Entries.FullName -notcontains $filename) { throw "Missing file in archive: $filename" }
    }
} finally { $archive.Dispose() }
New-Item -ItemType Directory -Path $target -Force | Out-Null
Expand-Archive -LiteralPath $inputZip -DestinationPath $target -Force
Write-Host "Imported curated results to: $target"
Write-Host 'Review the artifacts first. Then from repository root:'
Write-Host 'git add paper-reproductions/results/p02_sdgcn'
Write-Host 'git commit -m "Add P02 SD-GCN Colab evaluation artifacts"'
Write-Host 'git push'
