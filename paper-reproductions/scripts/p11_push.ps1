$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

$repo = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
Set-Location $repo
$branch = (& git branch --show-current).Trim()
if ($LASTEXITCODE -ne 0 -or $branch -ne 'feature/sentiment-paper-reproductions') {
    throw "Expected branch feature/sentiment-paper-reproductions; found '$branch'"
}
$existing = @(& git diff --cached --name-only)
if ($LASTEXITCODE -ne 0 -or $existing.Count -gt 0) {
    throw 'Existing staged changes must be reviewed before committing P11.'
}
$run = 'mosi_tmfn_transfer_5epochs_seed42'
$files = @(
    'paper-reproductions/docs/P11_TMFN_RESEARCH_NOTES.md'
    ("paper-reproductions/results/p11_tmfn/{0}_metrics.json" -f $run)
    ("paper-reproductions/results/p11_tmfn/{0}_report.md" -f $run)
    'paper-reproductions/scripts/p11_push.ps1'
    'paper-reproductions/scripts/p11_run.py'
    'paper-reproductions/src/paperlab/p11_tmfn.py'
    'paper-reproductions/tests/test_p11_tmfn.py'
)
if ($files.Count -ne 7) { throw "Internal P11 file-list error: count=$($files.Count)" }
foreach ($file in $files) {
    if (-not (Test-Path -LiteralPath $file -PathType Leaf)) {
        throw "P11 required file absent: $file (real training and result export must succeed first)."
    }
}
& git add -- $files
if ($LASTEXITCODE -ne 0) { throw 'P11 staging failed.' }
$staged = @(& git diff --cached --name-only)
if ($LASTEXITCODE -ne 0) { throw 'Cannot inspect staged paths.' }
$comparison = @(Compare-Object -ReferenceObject @($files | Sort-Object) -DifferenceObject @($staged | Sort-Object))
if ($staged.Count -ne 7 -or $comparison.Count -gt 0) {
    & git diff --cached --name-status
    throw 'Staged paths differ from seven expected P11 files. No commit performed.'
}
& git diff --cached --check
if ($LASTEXITCODE -ne 0) { throw 'Staged whitespace check failed.' }
& git diff --cached --stat
& git diff --cached --name-status
Write-Host 'P11: exactly seven files staged; no dataset, model checkpoint or previous experiment staged.'
$answer = Read-Host 'Review the seven paths. Type PUBLISH to commit and push P11'
if ($answer -cne 'PUBLISH') { Write-Host 'Not committed or pushed. Staged P11 files remain staged.'; exit 0 }
& git commit -m 'Add P11 TMFN-inspired MOSI aligned-feature multimodal sentiment experiment'
if ($LASTEXITCODE -ne 0) { throw 'Commit failed.' }
& git push origin feature/sentiment-paper-reproductions
if ($LASTEXITCODE -ne 0) { throw 'Push failed; the commit remains local.' }
& git log -1 --oneline
& git status -sb
