$ErrorActionPreference='Stop'
$Root=Split-Path -Parent $PSScriptRoot
Set-Location $Root
if (-not (Test-Path '.venv')) { py -3.12 -m venv .venv; if ($LASTEXITCODE -ne 0) { throw 'Failed to create .venv' } }
& '.\.venv\Scripts\python.exe' -m pip install -r requirements-bert.txt pytest
if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed' }
& '.\.venv\Scripts\python.exe' -m pytest -q tests
if ($LASTEXITCODE -ne 0) { throw 'Unit tests failed' }
& '.\.venv\Scripts\python.exe' -m src.paperlab.train_sdgcn --smoke-test --output runs/sdgcn_smoke
if ($LASTEXITCODE -ne 0) { throw 'Smoke train failed' }
Write-Host 'P02 educational baseline ready. This is NOT author-code reproduction.'
