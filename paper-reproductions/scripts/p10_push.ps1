$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

$repo = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
Set-Location $repo

$branch = (& git branch --show-current).Trim()
if ($LASTEXITCODE -ne 0 -or $branch -ne 'feature/sentiment-paper-reproductions') {
    throw "Expected feature/sentiment-paper-reproductions, found '$branch'"
}
$before = @(& git diff --cached --name-only)
if ($LASTEXITCODE -ne 0) { throw 'Unable to inspect staged files.' }
if ($before.Count -ne 0) {
    throw "Existing staged changes must be reviewed first; P10 push will not mix commits: $($before -join ', ')"
}
$run = 'twitter2015_ekmgtransfer_5epochs_seed42'
$files = @(
    'paper-reproductions/docs/P10_EKMG_RESEARCH_NOTES.md'
    "paper-reproductions/results/p10_ekmg/${run}_metrics.json"
    "paper-reproductions/results/p10_ekmg/${run}_report.md"
    'paper-reproductions/scripts/p10_push.ps1'
    'paper-reproductions/scripts/p10_run.py'
    'paper-reproductions/src/paperlab/p10_ekmg.py'
    'paper-reproductions/tests/test_p10_ekmg.py'
)
foreach ($file in $files) {
    if (-not (Test-Path -LiteralPath $file -PathType Leaf)) {
        throw "P10 required file is absent: $file. Run both training variants first."
    }
}
& git add -- $files
if ($LASTEXITCODE -ne 0) { throw 'P10 explicit staging failed.' }
$staged = @(& git diff --cached --name-only)
if ($LASTEXITCODE -ne 0) { throw 'Cannot inspect staged paths.' }
$diff = @(Compare-Object -ReferenceObject ($files | Sort-Object) -DifferenceObject ($staged | Sort-Object))
if ($diff.Count -ne 0 -or $staged.Count -ne 7) {
    & git diff --cached --name-status
    throw 'Staged files differ from the exact seven P10 paths. No commit or push was performed.'
}
& git diff --cached --check
if ($LASTEXITCODE -ne 0) { throw 'Staged whitespace check failed.' }
& git diff --cached --stat
& git diff --cached --name-status
Write-Host 'Seven P10 paths are staged. No raw images, dataset, weights, caches, or previous papers staged.'
$consent = Read-Host 'Review paths. Type PUBLISH to commit and push P10'
if ($consent -cne 'PUBLISH') {
    Write-Host 'Cancelled; staged P10 files remain staged. No commit or push.'
    exit 0
}
& git commit -m 'Add P10 image-tag fusion with finetuned text baseline and evaluation'
if ($LASTEXITCODE -ne 0) { throw 'P10 commit failed.' }
& git push origin feature/sentiment-paper-reproductions
if ($LASTEXITCODE -ne 0) { throw 'P10 push failed; commit is local.' }
& git log -1 --oneline
& git status -sb
