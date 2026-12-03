# P05: ANDF-inspired Multimodal Aspect Sentiment (Twitter2015)

Paper: Shuwan Yang et al., An aspect-centric, noise-resilient cross-modal dynamic fusion framework for fine-grained sentiment analysis (2026), DOI 10.1007/s40747-026-02521-y.

This educational baseline is **not the published ANDF implementation**: it freezes BERT-base and ResNet18 pretrained encoders, and trains a small aspect-conditioned visual gate, Transformer layer, and 3-way classifier. It does not reproduce the author's distillation, cross-modal prototype learning or all image-space noise experiments. The model uses real text, gold aspect, and associated real images. Output is MASC (known aspect sentiment), not automatic aspect extraction.

## Files and environments

- Code: `src/paperlab/p05_andf.py` and `scripts/p05_run.py`
- Tests: `tests/test_p05_andf.py` (offline)
- Source dataset: `https://github.com/CopotronicRifat/TwitterDataMABSA`
- Raw dataset path, kept local: `data/raw/p05_twitter_mabsa/`
- Expected source split files: `twitter2015/train.tsv`, `dev.tsv`, `test.tsv` (or `val.tsv` for dev)
- Expected source images: `twitter2015_images/` containing real JPG/PNG images
- Feature cache: `data/processed/p05_andf/` (kept local)
- Best model: `runs/p05_andf/twitter2015_bert_resnet18_gated_5epochs_seed42/best_model.pt` (kept local)
- Results: `results/p05_andf/` (small JSON + Markdown; publish these only after training)

## Step 1: Extract code ZIP to repository root (never to paper-reproductions directory)

In VS Code PowerShell terminal:

```powershell
$ErrorActionPreference = 'Stop'
$repo = 'C:\Users\Mr.Mirzaie\source\repos\Sentiment-Research-Lab'
$zip = "$HOME\Downloads\P05_ANDF_VSCode_AddOnly.zip"
if (-not (Test-Path $zip)) { throw 'P05 code ZIP not in Downloads' }
Expand-Archive -LiteralPath $zip -DestinationPath $repo -Force
cd "$repo\paper-reproductions"
$python = Join-Path $repo '.venv\Scripts\python.exe'
& $python .\scripts\p05_run.py --mode check
if ($LASTEXITCODE -ne 0) { throw 'P05 offline checks failed' }
```

## Step 2: Acquire official-format paired real images (never commit raw Twitter content)

The public dataset GitHub repo has `twitter2015`/`twitter2015_images` and `twitter2017`/`twitter2017_images` folders. Its data licensing is separate from this code; respect provider and Twitter terms.

Use Git sparse clone to fetch Twitter2015 text and images while avoiding Twitter2017 files:

```powershell
cd "$repo\paper-reproductions"
$dest = '.\data\raw\p05_twitter_mabsa'
if (Test-Path $dest) { throw 'P05 dataset directory exists. Inspect rather than overwriting.' }
New-Item -ItemType Directory -Force '.\data\raw' | Out-Null
git clone --depth 1 --filter=blob:none --sparse 'https://github.com/CopotronicRifat/TwitterDataMABSA.git' $dest
if ($LASTEXITCODE -ne 0) { throw 'Dataset clone failed' }
git -C $dest sparse-checkout set twitter2015 twitter2015_images
if ($LASTEXITCODE -ne 0) { throw 'Sparse checkout failed' }
& $python .\scripts\p05_run.py --mode prepare
if ($LASTEXITCODE -ne 0) { throw 'Data audit failed: inspect missing files/images' }
```

If the dataset structure differs from the expected TSV format, stop and inspect the directory; do not invent images or modify official labels/splits. Data audit refuses missing images by default and checks cross-split duplication. The local data lives under the ignored raw-data area and will not be staged for publication.

## Step 3: Train five epochs (only after audit succeeds)

```powershell
& $python .\scripts\p05_run.py --mode train --epochs 5 --batch-size 32 --feature-batch-size 8 --max-length 96
if ($LASTEXITCODE -ne 0) { throw 'P05 training/evaluation failed' }
```

On first run, BERT and ResNet18 pretrained weights may download. Frozen text+vision features are computed once, cached locally, then the gated fusion head is trained for 5 epochs. Best checkpoint selected by validation Macro-F1; original test used only for final results. The test includes clean, no-image, shuffled-image and 30% feature-masked variants. Feature masking is NOT equivalent to corrupting input image pixels.

## Step 4: Inspect & publish

Results will be in:

- `results/p05_andf/twitter2015_bert_resnet18_gated_5epochs_seed42_metrics.json`
- `results/p05_andf/twitter2015_bert_resnet18_gated_5epochs_seed42_report.md`

From repository root:

```powershell
cd $repo
& .\paper-reproductions\scripts\p05_push.ps1
# After reviewing the seven staged files, type PUBLISH when prompted.
git log -1 --oneline
git status -sb
```

Six unrelated untracked files at repository root from older PowerShell experiments are left untouched. Never use `git add .`. Do not publish real images, raw tweets, pretrained weights, model checkpoint or feature cache.
