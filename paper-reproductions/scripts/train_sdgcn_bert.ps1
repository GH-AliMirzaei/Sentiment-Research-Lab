param(
    [Parameter(Mandatory=$true)][string]$TrainCsv,
    [Parameter(Mandatory=$true)][string]$ValidCsv,
    [Parameter(Mandatory=$true)][string]$TestCsv,
    [int]$Epochs=3
)
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
& '.\.venv\Scripts\python.exe' -m src.paperlab.train_sdgcn `
  --encoder bert --bert-model google-bert/bert-base-uncased `
  --train $TrainCsv --valid $ValidCsv --test $TestCsv `
  --epochs $Epochs --max-length 128 --batch-size 8 `
  --output runs/sdgcn_bert
exit $LASTEXITCODE
