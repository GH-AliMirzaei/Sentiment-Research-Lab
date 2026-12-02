# Add-only publication for P04. Does not stage unrelated old projects or model weights.
$ErrorActionPreference = 'Stop'
$repo = 'C:\Users\Mr.Mirzaie\source\repos\Sentiment-Research-Lab'
$branch = 'feature/sentiment-paper-reproductions'
Set-Location $repo
$current = (git branch --show-current)
if ($LASTEXITCODE -ne 0 -or $current -ne $branch) {
    throw "Wrong branch: $current"
}
$existing = @(git diff --cached --name-only)
if ($existing.Count -gt 0) {
    throw 'Files are already staged. Review existing staged files first.'
}
$paths = @(
    'paper-reproductions/src/paperlab/p04_fehle.py',
    'paper-reproductions/scripts/p04_run.py',
    'paper-reproductions/scripts/p04_push.ps1',
    'paper-reproductions/tests/test_p04_fehle.py',
    'paper-reproductions/docs/P04_FEHLE_VSCODE_GUIDE.md',
    'paper-reproductions/results/p04_fehle/rest16_qwen05b_lora_acsa_50shot_5epochs_seed42_metrics.json',
    'paper-reproductions/results/p04_fehle/rest16_qwen05b_lora_acsa_50shot_5epochs_seed42_report.md'
)
foreach ($p in $paths) {
    if (-not (Test-Path -LiteralPath $p -PathType Leaf)) {
        throw "P04 source/result missing: $p. Training must finish before push."
    }
}
git add -- $paths
if ($LASTEXITCODE -ne 0) { throw 'Git add failed' }
$staged = @(git diff --cached --name-only)
$extra = @($staged | Where-Object { $_ -notin $paths })
if ($extra.Count -gt 0 -or $staged.Count -ne $paths.Count) {
    git reset -q -- $paths
    throw "Unexpected staged files. Staging of P04 paths reversed."
}
git diff --cached --check
if ($LASTEXITCODE -ne 0) { throw 'Git diff whitespace check failed' }
Write-Host '=== REVIEW P04 FILES AND RESULTS ===' -ForegroundColor Cyan
git -c core.pager=cat diff --cached --stat
$answer = Read-Host 'Type PUBLISH to commit and push only the seven P04 files'
if ($answer -cne 'PUBLISH') {
    git reset -q -- $paths
    Write-Host 'Cancelled. P04 staging undone. No commit or push.' -ForegroundColor Yellow
    exit 0
}
git commit -m 'Add P04 Rest16 Qwen LoRA low-resource ABSA baseline and GPU results'
if ($LASTEXITCODE -ne 0) { throw 'Commit failed' }
git push origin $branch
if ($LASTEXITCODE -ne 0) { throw 'Push failed (local commit is preserved)' }
git log -1 --oneline
git status -sb
Write-Host 'P04 code and results pushed successfully.' -ForegroundColor Green
