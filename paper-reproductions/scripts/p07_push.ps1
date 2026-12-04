$ErrorActionPreference = 'Stop'
$repo = 'C:\Users\Mr.Mirzaie\source\repos\Sentiment-Research-Lab'
$branch = 'feature/sentiment-paper-reproductions'
Set-Location $repo
if ((git branch --show-current) -ne $branch) { throw 'Incorrect Git branch.' }
$staged = @(git diff --cached --name-only)
if ($LASTEXITCODE -ne 0) { throw 'Git index read failed.' }
if ($staged.Count -gt 0) {
    git diff --cached --name-only
    throw 'Files already staged. Review and commit/unstage before rerunning P07 push.'
}
$files = @(
    'paper-reproductions/docs/P07_MGT_VSCODE_GUIDE.md',
    'paper-reproductions/scripts/p07_run.py',
    'paper-reproductions/scripts/p07_push.ps1',
    'paper-reproductions/src/paperlab/p07_mgt.py',
    'paper-reproductions/tests/test_p07_mgt.py',
    'paper-reproductions/results/p07_mgt/twitter2015_mgt_parallel_gate_5epochs_seed42_metrics.json',
    'paper-reproductions/results/p07_mgt/twitter2015_mgt_parallel_gate_5epochs_seed42_report.md'
)
foreach ($file in $files) {
    if (-not (Test-Path -LiteralPath $file -PathType Leaf)) { throw "Missing P07 file: $file" }
}
$metric = Get-Content -LiteralPath $files[5] -Raw -Encoding UTF8 | ConvertFrom-Json
if ($metric.experiment -ne 'P07_MGT_INSPIRED_TWITTER2015_TRANSFER' -or
    $metric.config.epochs -ne 5 -or $metric.official_reproduction -ne $false -or
    -not $metric.test_metrics.clean -or $metric.audit.data_exclusions -ne 0) {
    throw 'P07 results are incomplete or inconsistent.'
}
& git add -- $files
if ($LASTEXITCODE -ne 0) { throw 'Git add failed.' }
& git -c core.pager=cat diff --cached --check
if ($LASTEXITCODE -ne 0) { throw 'Whitespace check failed. Fix those lines, then commit staged files manually.' }
$actual = @(git diff --cached --name-only)
if (@(Compare-Object ($files | Sort-Object) ($actual | Sort-Object)).Count -ne 0) {
    throw 'Staged files differ from the exact P07 allowlist.'
}
& git -c core.pager=cat diff --cached --stat
Write-Host 'Only seven P07 files staged. Checkpoints, cache, images, prior papers excluded.'
$approval = Read-Host 'Type uppercase PUBLISH to commit and push P07'
if ($approval -cne 'PUBLISH') { Write-Host 'Not published. Staged files kept for review.'; exit 0 }
& git commit -m 'Add P07 MGT-inspired text-image transfer baseline and GPU results'
if ($LASTEXITCODE -ne 0) { throw 'Git commit failed.' }
& git push origin $branch
if ($LASTEXITCODE -ne 0) { throw 'Git push failed.' }
& git log -1 --oneline
& git status -sb
Write-Host 'P07 code and results pushed successfully.' -ForegroundColor Green
