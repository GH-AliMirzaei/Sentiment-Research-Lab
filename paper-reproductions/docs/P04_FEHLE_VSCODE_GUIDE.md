# P04 — Fehle et al. (2026) Rest-16 laptop baseline

**Research status:** Independent teaching/research baseline, **NOT an exact reproduction**.

## Original paper vs this implementation

| | Fehle et al. (2026) | Local P04 baseline |
|---|---|---|
| Model | LLaMA 3 8B | Qwen2.5 0.5B Instruct |
| Adaptation | 4-bit QLoRA + Unsloth | FP16 LoRA + PEFT |
| Task | ACD, ACSA, E2E, TASD | ACSA only; derived ACD report |
| Dataset | Rest-16 and GERestaurant | SemEval 2016 Restaurants corrected XML mirror |
| Resource study | Full, 1000, 500, 50 | First run 50 training sentences; optional other conditions |
| Compute | RTX A5000, 24 GB | CUDA laptop GPU, 6 GB |

Original paper: Jakob Fehle, Udo Kruschwitz, Nils Constantin Hellwig, Christian Wolff, *Knowledge-Based Systems*, 336 (2026), 115277. DOI 10.1016/j.knosys.2026.115277.

Official authors' code (GPL-3.0): https://github.com/JakobFehle/Fine-Tuning-LLMs-for-ABSA
Small model: https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct
Original SemEval 2016 corrected data mirror: https://github.com/YaxinCui/ABSADataset
Original SemEval Task: https://alt.qcri.org/semeval2016/task5/

## Installation

Extract the ZIP **into the repository root** (`Sentiment-Research-Lab`). Files must be created under `paper-reproductions/scripts`, `src/paperlab`, `tests`, and `docs`.

This add-only archive does not alter existing P02/P03 source, models, or results.

PowerShell (VS Code terminal):

```powershell
$ErrorActionPreference = 'Stop'
$repo = 'C:\Users\Mr.Mirzaie\source\repos\Sentiment-Research-Lab'
$zip = Join-Path $HOME 'Downloads\P04_FEHLE_VSCode_AddOnly.zip'
if (-not (Test-Path -LiteralPath $zip)) { throw "ZIP missing: $zip" }
Expand-Archive -LiteralPath $zip -DestinationPath $repo -Force
Set-Location "$repo\paper-reproductions"
$python = Join-Path $repo '.venv\Scripts\python.exe'
& $python scripts/p04_run.py --mode check
if ($LASTEXITCODE -ne 0) { throw 'P04 check failed' }
```

Check uses the existing CUDA-enabled root `.venv` and unit tests; does not download the LLM.

## Prepare the original train/test XML from a documented third-party mirror

```powershell
& $python scripts/p04_run.py --mode prepare
if ($LASTEXITCODE -ne 0) { throw 'P04 prepare failed' }
```

This uses the original SemEval **train/test roles**, creates a new 15% validation grouped by normalized sentence (seed 42), audits any exact text overlap, removes overlap from **training only**, and never uses test to tune the model. It retains the original XML files locally, ignored by Git. The data are a corrected mirror, not an assurance of exact equivalence to author-preprocessed Rest-16.

## Train on RTX 4050 laptop (5 epochs, 50-sentence low-resource run)

```powershell
& $python scripts/p04_run.py --mode train --task acsa --train-size 50 --epochs 5 --batch-size 1 --grad-accum 4 --max-length 320
if ($LASTEXITCODE -ne 0) { throw 'P04 train failed' }
```

`train` also prepares/audits dataset from cached XML. The first run downloads **Qwen/Qwen2.5-0.5B-Instruct** weights from Hugging Face, and PEFT trains only LoRA adapters. The `torch` environment is already CUDA-enabled from P02/P03. If a dependency is missing, resolve only the reported dependency; avoid blanket updates to original environment.

The five epochs include validation each epoch, best checkpoint selection by **validation tuple micro-F1**, and a **single test evaluation** using the best checkpoint.

Expected local run and outputs:

- `runs/p04_fehle/rest16_qwen05b_lora_acsa_50shot_5epochs_seed42/best_lora_adapter/` (local only, ignored)
- `results/p04_fehle/rest16_qwen05b_lora_acsa_50shot_5epochs_seed42_metrics.json` (Git)
- `results/p04_fehle/rest16_qwen05b_lora_acsa_50shot_5epochs_seed42_report.md` (Git)

A metric is only produced after successful train/validation/test. Accuracy must **not** be invented based on check/prepare. Never report this as an exact LLaMA 3/QLoRA reproduction.

## Publish only after success

```powershell
Set-Location 'C:\Users\Mr.Mirzaie\source\repos\Sentiment-Research-Lab'
& .\paper-reproductions\scripts\p04_push.ps1
```

Review seven paths then enter **PUBLISH** (uppercase). This stages **only P04 new code + both result files**. No model weights, cached raw files or strange untracked root files are staged.

## Later experimental conditions

The script supports `--train-size 500`, `--train-size 1000`, `--train-size 0` (full), and `--task acd`. Each combination outputs separate named run/results; compare **under same dataset/split/seed and metric**. For other tasks (E2E/TASD), alternative prompts and aligned gold extraction must be implemented and tested separately.
