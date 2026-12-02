# Publish only the P02 workspace; never stage unrelated root files.
$ErrorActionPreference = "Stop"
$repo = "C:\Users\Mr.Mirzaie\source\repos\Sentiment-Research-Lab"
$branch = "feature/sentiment-paper-reproductions"
Set-Location $repo

if ((git branch --show-current) -ne $branch) { throw "Wrong branch. Nothing pushed." }
if ($LASTEXITCODE -ne 0) { throw "Git branch check failed." }

# Stage existing research workspace (and P02 metrics if training completed).
git add -- paper-reproductions
if ($LASTEXITCODE -ne 0) { throw "git add failed." }

$staged = @(git diff --cached --name-only)
if ($LASTEXITCODE -ne 0) { throw "Could not inspect staged files." }
if ($staged.Count -eq 0) { Write-Host "No changes staged for commit." }

foreach ($file in $staged) {
    if (-not $file.StartsWith("paper-reproductions/")) {
        throw "Unexpected staged path: $file; commit not attempted."
    }
    if ($file -match '(?i)(^|/)(\.venv|\.env|checkpoints|data/raw|data/processed)(/|$)|\.(pt|pth|ckpt|safetensors|bin)$') {
        throw "Restricted file staged: $file; commit not attempted."
    }
}

# Disable the pager so PowerShell does not pause on ':' again.
Write-Host "=== STAGED RESEARCH FILES ===" -ForegroundColor Cyan
git -c core.pager=cat diff --cached --stat
if ($LASTEXITCODE -ne 0) { throw "Diff failed." }

git -c core.pager=cat diff --cached --check
if ($LASTEXITCODE -ne 0) { throw "Staged whitespace verification failed." }

if ($staged.Count -gt 0) {
    $answer = Read-Host "Review the files above. Type COMMIT to commit and push"
    if ($answer -cne "COMMIT") { Write-Host "Cancelled. No commit or push."; exit 0 }
    git commit -m "Add P02 SD-GCN VS Code workflow and research results"
    if ($LASTEXITCODE -ne 0) { throw "Commit failed." }
}

git push -u origin $branch
if ($LASTEXITCODE -ne 0) { throw "GitHub push failed." }

git status -sb
Write-Host "Git push successful." -ForegroundColor Green
