$ErrorActionPreference = 'Stop'
$repo = 'C:\Users\Mr.Mirzaie\source\repos\Sentiment-Research-Lab'
$branch = 'feature/sentiment-paper-reproductions'
Set-Location $repo
if ((git branch --show-current) -ne $branch) { throw "Wrong branch. Required: $branch" }
$stagedBefore = @(git diff --cached --name-only)
if ($LASTEXITCODE -ne 0) { throw 'Cannot inspect staged files.' }
if ($stagedBefore.Count -gt 0) { git diff --cached --name-only; throw 'Other staged changes exist. Stopping without modifying them.' }
$prefix = 'paper-reproductions'
$sourceFiles = @(
    "$prefix/docs/P09_SSAPOINTER_VSCODE_GUIDE.md",
    "$prefix/scripts/p09_run.py",
    "$prefix/scripts/p09_push.ps1",
    "$prefix/src/paperlab/p09_ssa.py",
    "$prefix/tests/test_p09_ssa.py"
)
$resultsFolder = Join-Path $repo "$prefix/results/p09_ssapointer"
$metrics = @(Get-ChildItem -LiteralPath $resultsFolder -Filter '*_metrics.json' -File -ErrorAction SilentlyContinue)
$reports = @(Get-ChildItem -LiteralPath $resultsFolder -Filter '*_report.md' -File -ErrorAction SilentlyContinue)
if ($metrics.Count -ne 1 -or $reports.Count -ne 1) { throw 'Expected exactly one completed P09 metrics and report. Train first; do not publish incomplete work.' }
$sourceFiles += "$prefix/results/p09_ssapointer/$($metrics[0].Name)"
$sourceFiles += "$prefix/results/p09_ssapointer/$($reports[0].Name)"
foreach ($item in $sourceFiles) {
    if (-not (Test-Path -LiteralPath (Join-Path $repo $item))) { throw "Expected P09 file missing: $item" }
}
git add -- $sourceFiles
if ($LASTEXITCODE -ne 0) { throw 'P09 git add failed.' }
$staged = @(git diff --cached --name-only --diff-filter=ACMRT)
if ($LASTEXITCODE -ne 0) { throw 'Cannot verify Git index.' }
$extras = @($staged | Where-Object { $sourceFiles -notcontains $_ })
if ($extras.Count -gt 0 -or $staged.Count -ne $sourceFiles.Count) { git diff --cached --name-only; throw 'Unexpected staged files. Do not commit.' }
git diff --cached --stat
Write-Host 'Review the seven exact P09 files above. No existing paper code, data, or checkpoints are staged.'
$approval = Read-Host 'Type uppercase PUBLISH to commit and push P09'
if ($approval -cne 'PUBLISH') { Write-Host 'Canceled. No commit or push.'; exit 0 }
git commit -m 'Add P09 SSA transition-pointer dependency arc baseline and GPU results'
if ($LASTEXITCODE -ne 0) { throw 'Commit failed.' }
git push origin $branch
if ($LASTEXITCODE -ne 0) { throw 'Push failed.' }
git log -1 --oneline
git status -sb
Write-Host 'P09 code and graph-arc results pushed successfully.'
