# Publish P03 source and VERIFIED MAMS results only; no P02 or unrelated files.
$ErrorActionPreference = "Stop"
$repo = "C:\Users\Mr.Mirzaie\source\repos\Sentiment-Research-Lab"
$branch = "feature/sentiment-paper-reproductions"
Set-Location $repo

$current = (git branch --show-current)
if ($LASTEXITCODE -ne 0 -or $current -ne $branch) {
    throw "Expected Git branch $branch; current: $current"
}

$files = @(
    "paper-reproductions/src/paperlab/p03_atesa.py",
    "paper-reproductions/scripts/p03_run.py",
    "paper-reproductions/scripts/p03_push.ps1",
    "paper-reproductions/tests/test_p03_atesa.py",
    "paper-reproductions/docs/P03_ATESA_VSCODE_GUIDE.md",
    "paper-reproductions/results/p03_atesa/mams_bert_linear_5epochs_seed42_metrics.json",
    "paper-reproductions/results/p03_atesa/mams_bert_linear_5epochs_seed42_report.md"
)

foreach ($file in $files) {
    if (-not (Test-Path -LiteralPath $file -PathType Leaf)) {
        throw "Expected P03 file missing (train and inspect results first): $file"
    }
}

$alreadyStaged = @(git diff --cached --name-only)
if ($LASTEXITCODE -ne 0) { throw "Unable to examine staged files." }
if ($alreadyStaged.Count -gt 0) {
    throw "There are already staged files. Review them first; nothing was committed."
}

git add -- $files
if ($LASTEXITCODE -ne 0) { throw "Git add failed." }
$staged = @(git diff --cached --name-only)
if ($LASTEXITCODE -ne 0) { throw "Could not read staged file list." }
$unexpected = @($staged | Where-Object { $_ -notin $files })
if ($unexpected.Count -gt 0 -or $staged.Count -ne $files.Count) {
    throw "Unexpected staged files or missing files. Commit cancelled. Review git status."
}
git diff --cached --check
if ($LASTEXITCODE -ne 0) { throw "Git whitespace check failed." }
git -c core.pager=cat diff --cached --stat

Write-Host "Review the seven P03 files above. No data/raw, model weights, or older P02 files will be committed." -ForegroundColor Cyan
$answer = Read-Host "Type uppercase PUSH to publish P03 code and results"
if ($answer -cne "PUSH") {
    git restore --staged -- $files
    Write-Host "Cancelled. No commit or push performed." -ForegroundColor Yellow
    exit 0
}

git commit -m "Add P03 ATESA inspired MAMS baseline and local GPU results"
if ($LASTEXITCODE -ne 0) { throw "Commit failed." }
git push origin $branch
if ($LASTEXITCODE -ne 0) { throw "Push failed." }
git log -1 --oneline
git status -sb
Write-Host "P03 source and results pushed successfully." -ForegroundColor Green
