$ErrorActionPreference = 'Stop'
$repo = 'C:\Users\Mr.Mirzaie\source\repos\Sentiment-Research-Lab'
$branch = 'feature/sentiment-paper-reproductions'
Set-Location $repo
if ((git branch --show-current) -ne $branch) { throw 'Incorrect branch. Nothing staged.' }
$staged = @(git diff --cached --name-only)
if ($LASTEXITCODE -ne 0) { throw 'Unable to check Git index.' }
if ($staged.Count -gt 0) {
    git diff --cached --name-only
    throw 'Files already staged. Review existing staged changes first.'
}
$files = @(
    'paper-reproductions/docs/P06_CORMULT_VSCODE_GUIDE.md',
    'paper-reproductions/scripts/p06_run.py',
    'paper-reproductions/scripts/p06_push.ps1',
    'paper-reproductions/src/paperlab/p06_cormult.py',
    'paper-reproductions/tests/test_p06_cormult.py',
    'paper-reproductions/results/p06_cormult/twitter2015_cormult_transfer_5pre5ft_seed42_metrics.json',
    'paper-reproductions/results/p06_cormult/twitter2015_cormult_transfer_5pre5ft_seed42_report.md'
)
foreach ($file in $files) {
    if (-not (Test-Path -LiteralPath $file -PathType Leaf)) {
        throw "Missing P06 code or test results: $file"
    }
}
# Avoid publishing fabricated, missing, or unfinished test numbers.
$metric = Get-Content -LiteralPath $files[5] -Raw -Encoding UTF8 | ConvertFrom-Json
if ($metric.experiment -ne 'P06_CorMulT_inspired_TEXT_IMAGE_TRANSFER' -or
    $metric.config.epochs_stage1 -ne 5 -or $metric.config.epochs_stage2 -ne 5 -or
    -not $metric.test_metrics.clean -or -not $metric.not_official_reproduction) {
    throw 'P06 metric validation failed.'
}
& git add -- $files
if ($LASTEXITCODE -ne 0) { throw 'git add failed.' }
& git -c core.pager=cat diff --cached --check
if ($LASTEXITCODE -ne 0) { throw 'Whitespace errors. Fix only those lines; do not re-run script while staged.' }
$actual = @(git diff --cached --name-only)
$diff = @(Compare-Object ($files | Sort-Object) ($actual | Sort-Object))
if ($diff.Count -gt 0) { throw 'Index contains unexpected/missing files; do not publish.' }
& git -c core.pager=cat diff --cached --stat
Write-Host 'Review the 7 P06 files. No old paper files, datasets, checkpoints or raw images are staged.'
$confirm = Read-Host 'Type uppercase PUBLISH to commit and push these exact P06 files'
if ($confirm -cne 'PUBLISH') { Write-Host 'Not published. Staged files kept for review.'; exit 0 }
& git commit -m 'Add P06 CorMulT-inspired two-stage transfer baseline and GPU metrics'
if ($LASTEXITCODE -ne 0) { throw 'Git commit failed.' }
& git push origin $branch
if ($LASTEXITCODE -ne 0) { throw 'Git push failed.' }
& git log -1 --oneline
& git status -sb
Write-Host 'P06 code and results successfully pushed.' -ForegroundColor Green
