# Publish only P05 source and P05 five-epoch metrics. Never stages raw tweets/images or model weights.
$ErrorActionPreference = 'Stop'
$repo = 'C:\Users\Mr.Mirzaie\source\repos\Sentiment-Research-Lab'
$branch = 'feature/sentiment-paper-reproductions'
Set-Location $repo
$current = (git branch --show-current)
if ($LASTEXITCODE -ne 0 -or $current -ne $branch) { throw "Incorrect branch: $current" }
$stagedBefore = @(git diff --cached --name-only)
if ($stagedBefore.Count -ne 0) { throw 'Pre-existing staged files. Inspect them first; no files staged by this script.' }
$run = 'twitter2015_bert_resnet18_gated_5epochs_seed42'
$paths = @(
    'paper-reproductions/src/paperlab/p05_andf.py',
    'paper-reproductions/scripts/p05_run.py',
    'paper-reproductions/scripts/p05_push.ps1',
    'paper-reproductions/tests/test_p05_andf.py',
    'paper-reproductions/docs/P05_ANDF_VSCODE_GUIDE.md',
    "paper-reproductions/results/p05_andf/${run}_metrics.json",
    "paper-reproductions/results/p05_andf/${run}_report.md"
)
foreach ($p in $paths) {
    if (-not (Test-Path -LiteralPath $p -PathType Leaf)) {
        throw "P05 source/result missing: $p. Finish training and evaluation before pushing."
    }
}
git add -- $paths
if ($LASTEXITCODE -ne 0) { throw 'Git add failed' }
$staged = @(git diff --cached --name-only)
$unwanted = @($staged | Where-Object { $_ -notin $paths })
if ($unwanted.Count -ne 0 -or $staged.Count -ne $paths.Count) {
    throw 'Unexpected staged files. Inspect git diff --cached --name-only before proceeding.'
}
git diff --cached --check
if ($LASTEXITCODE -ne 0) { throw 'Git whitespace check failed. Fix only reported P05 whitespace; then commit staged files.' }
Write-Host '=== P05 SEVEN FILES READY FOR REVIEW ===' -ForegroundColor Cyan
git -c core.pager=cat diff --cached --stat
$answer = Read-Host 'Type PUBLISH to commit and push the seven P05 code and result files'
if ($answer -cne 'PUBLISH') {
    Write-Host 'Cancelled. Files remain staged for manual review; nothing committed or pushed.' -ForegroundColor Yellow
    exit 0
}
git commit -m 'Add P05 ANDF-inspired real-image multimodal baseline and GPU results'
if ($LASTEXITCODE -ne 0) { throw 'Git commit failed' }
git push origin $branch
if ($LASTEXITCODE -ne 0) { throw 'Git push failed. Local commit preserved.' }
git log -1 --oneline
git status -sb
Write-Host 'P05 source and five-epoch results pushed successfully.' -ForegroundColor Green
