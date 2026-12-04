$ErrorActionPreference = 'Stop'
$repo = 'C:\Users\Mr.Mirzaie\source\repos\Sentiment-Research-Lab'
$branch = 'feature/sentiment-paper-reproductions'
Set-Location $repo
if ((git branch --show-current) -ne $branch) { throw 'Wrong branch. Expected feature/sentiment-paper-reproductions.' }
$staged = @(git diff --cached --name-only)
if ($LASTEXITCODE -ne 0) { throw 'Unable to read Git index.' }
if ($staged.Count -gt 0) { git diff --cached --name-only; throw 'Other files are already staged. Review them first.' }
$stem = 'lisa_en_de_fr_gcn_gat_5epochs_seed42'
$prefix = 'paper-reproductions'
$files = @(
    "$prefix/docs/P08_LISA_VSCODE_GUIDE.md",
    "$prefix/scripts/p08_run.py",
    "$prefix/scripts/p08_push.ps1",
    "$prefix/src/paperlab/p08_lisa.py",
    "$prefix/tests/test_p08_lisa.py",
    "$prefix/results/p08_lisa/${stem}_metrics.json",
    "$prefix/results/p08_lisa/${stem}_report.md"
)
foreach ($f in $files) { if (-not (Test-Path -LiteralPath $f -PathType Leaf)) { throw "Missing P08 output: $f" } }
$metrics = Get-Content -LiteralPath $files[5] -Raw -Encoding UTF8 | ConvertFrom-Json
if ($metrics.experiment -ne 'P08_LISA_PAPER_ALIGNED_STUDY' -or $metrics.official_reproduction -ne $false -or $metrics.configuration.epochs -ne 5) { throw 'P08 metrics incomplete/incorrect.' }
foreach ($language in @('en','de','fr')) {
    foreach ($model in @('gcn','gat')) {
        $name = "${language}_${model}"
        $run = $metrics.runs.PSObject.Properties[$name].Value
        if ($null -eq $run -or $run.history.Count -ne 5 -or $null -eq $run.test.macro_f1) { throw "Missing result: $name" }
    }
}
& git add -- $files
if ($LASTEXITCODE -ne 0) { throw 'git add failed' }
& git -c core.pager=cat diff --cached --check
if ($LASTEXITCODE -ne 0) { throw 'Whitespace errors in staged P08 files' }
$actual = @(git diff --cached --name-only)
if (@(Compare-Object ($files | Sort-Object) ($actual | Sort-Object)).Count -ne 0) { throw 'Unexpected staged files; NOT committing' }
& git -c core.pager=cat diff --cached --stat
Write-Host 'Review exact seven P08 files above. No dataset, Word2Vec, or model checkpoints staged.'
$confirmation = Read-Host 'Type PUBLISH to commit and push P08'
if ($confirmation -cne 'PUBLISH') { Write-Host 'Not published. Staged files retained for review.'; exit 0 }
& git commit -m 'Add P08 LISA paper-aligned GCN GAT multilingual experiment'
if ($LASTEXITCODE -ne 0) { throw 'Git commit failed' }
& git push origin $branch
if ($LASTEXITCODE -ne 0) { throw 'Git push failed' }
& git log -1 --oneline
& git status -sb
Write-Host 'P08 code and results pushed successfully.' -ForegroundColor Green
