param([string]$Branch='feature/sentiment-paper-reproductions')
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
$RepoRoot = git -C $Root rev-parse --show-toplevel
if ($LASTEXITCODE -ne 0) { throw 'Run from within a Git repository; copy paper-reproductions into Sentiment-Research-Lab first.' }
Set-Location $RepoRoot
Write-Host 'Review git status before committing:'
git status --short
Write-Host "Target branch: $Branch"
Write-Host 'This script deliberately does not push or commit without review.'
Write-Host 'When ready: git add paper-reproductions; git commit -m "Add research paper reproduction workspace"; git push -u origin HEAD'
