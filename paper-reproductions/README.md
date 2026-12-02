# Sentiment Analysis — Paper Reproductions (13 research papers)

This folder is designed to live **inside the existing `Sentiment-Research-Lab` Git repository**.
It keeps the earlier 12 experiments untouched. It excludes the systematic review by
Mostafavi et al. (2026), which is a literature source and not a trainable model.

## Important scientific distinction

- **Author reproduction**: execute the authors' original repository with matching data,
  preprocessing, hyperparameters, splits and metrics; archive version/commit and environment.
- **Independent reconstruction**: rebuild the proposed architecture ourselves from the PDF,
  verify every module and report deviations.
- **Educational baseline**: a deliberately simplified, runnable model designed to understand
  an architectural idea; results must never be presented as the paper's numbers.

This starter includes: a verified 13-paper registry, links to six author repositories,
author-source cloning with commit logging, and an executable **SD-GCN-inspired educational
baseline**, including learned biaffine relations, multi-channel GCN, aspect masking, and
BERT mode. Other architectures are documented for staged reproduction; they are **not**
misrepresented as implemented or trained.

## File structure

```
paper-reproductions/
  manifest.json                 Paper catalog: DOI, architecture, tasks, data, code status
  requirements.txt              PyTorch smoke-test dependencies
  requirements-bert.txt         Pretrained BERT training dependencies
  README.md                     This guide
  GUIDE_FA.md                   Persian step-by-step instructions
  docs/ARCHITECTURES_FA.md      Details of all 13 papers
  docs/REPRO_PROTOCOL_FA.md     Scientific evaluation/reproducibility rules
  data/toy/                     Tiny illustrative aspect CSVs, NOT research data
  src/paperlab/registry.py      List/info/fetch authors' repos
  src/paperlab/sdgcn.py         Independent educational model
  src/paperlab/datasets.py      Aspect-CSV and classic ABSA .raw converter
  src/paperlab/train_sdgcn.py   Trainer/evaluation/checkpoints/metrics
  tests/test_sdgcn.py          Shape/mask/gradient unit tests
  scripts/*.ps1                 Windows 11 / VS Code workflow
  notebooks/                    Optional Colab quickstart
  third_party/                  Excluded from git; authors' source downloaded locally
  runs/                         Excluded from git; generated results/checkpoints
```

## VS Code quickstart — Windows / PowerShell

Run these commands in VS Code's PowerShell terminal from within `paper-reproductions`:

```powershell
.\scripts\setup.ps1
.\scripts\smoke.ps1
.\.venv\Scripts\python.exe -m src.paperlab.registry list
.\.venv\Scripts\python.exe -m src.paperlab.registry info p02_sdgcn
```

A smoke test uses an **offline, randomly initialized TinyContextEncoder** to test shape,
backpropagation, masking and saving. It does NOT reproduce the paper's reported results.

## Real BERT + Biaffine + GCN baseline training

Get aspect-level CSV data with columns:

```csv
text,aspect,label
"The food was delicious but service was awful.",food,positive
"The food was delicious but service was awful.",service,negative
```

Labels are `negative`, `neutral`, `positive` (or -1, 0, 1).
Every aspect must occur literally in its sentence. Prepare independent train/valid/test
files using a legitimate dataset (for example SemEval-2014 Restaurant/Laptop).

```powershell
.\scripts\train_sdgcn_bert.ps1 -TrainCsv "data/raw/train.csv" -ValidCsv "data/raw/valid.csv" -TestCsv "data/raw/test.csv" -Epochs 3
```

First run needs internet to download `google-bert/bert-base-uncased` to the local HF cache.
Subsequent steps run locally on GPU if available, otherwise CPU. Checkpoints and metrics
are saved in `runs/sdgcn_bert/` (ignored by Git).

Many public ABSA repositories use a three-line `.raw` data format, with `'$T$'` replacing
an aspect term and polarity on line 3. Convert with:

```powershell
.\.venv\Scripts\python.exe -m src.paperlab.train_sdgcn --convert-raw "path/to/train.raw" --csv-out "data/raw/train.csv"
```

Do **not** split records from the original test data into training; follow the source
paper's actual dataset protocol.

## Author code (for exact reproduction)

Use the registry to inspect and fetch **only the specific author's verified repository**:

```powershell
.\.venv\Scripts\python.exe -m src.paperlab.registry list
.\.venv\Scripts\python.exe -m src.paperlab.registry fetch p02_sdgcn
.\.venv\Scripts\python.exe -m src.paperlab.registry fetch p03_atesa
.\.venv\Scripts\python.exe -m src.paperlab.registry fetch p04_fehle
```

Git clone requires an internet connection; it does not run any training. The sources
are kept in an ignored `third_party` directory to avoid vendoring code under uncertain
licenses. Read each author's README and license and reproduce the dependency and data
setup separately. `third_party/<paper_id>_source.json` records the fetched commit.

Confirmed official repo IDs: `p02_sdgcn`, `p03_atesa`, `p04_fehle`, `p06_cormult`,
`p08_lisa`, and `p09_ssa_pointer`. For the other papers, no authors' code URL has been
verified from these PDFs, so please do not claim a faithful reimplementation yet.

## Git workflow (in original repository)

Copy this whole `paper-reproductions` folder to the root of the user's existing
`Sentiment-Research-Lab` clone. **Do not run `git init` in this folder.**

```powershell
cd "C:\Users\Mr.Mirzaie\source\repos\Sentiment-Research-Lab"
git switch -c feature/sentiment-paper-reproductions
# Copy/extract paper-reproductions here, then:
git add paper-reproductions
git status
git commit -m "Add 13-paper reproduction workspace and SD-GCN baseline"
git push -u origin feature/sentiment-paper-reproductions
```

If the branch already exists, use `git switch feature/sentiment-paper-reproductions`
instead of `git switch -c`. Never commit downloaded model weights, raw dataset copies,
credentials, third-party checkouts or enormous generated result files.

## Before publication

Use authors' actual datasets and preprocessing, compare against authors' reported numbers,
control versions/seed/hardware, report accuracy **and macro-F1** when appropriate, and
run at least three seeds. Cross-dataset tasks need task-specific evaluation metrics;
multimodal MOSI/MOSEI regression is not equivalent to aspect classification. A paper is
not "replicated" just because a model can train or a unit test passes.

## Two-commit P02 workflow — GitHub → Colab → GitHub

1. Commit+push `paper-reproductions/` to `feature/sentiment-paper-reproductions`.
2. Open `notebooks/colab_sdgcn_from_github.ipynb` in Colab; it clones the pushed branch.
3. Upload real train/valid/test ABSA CSVs. It checks overlap and trains the independent baseline.
4. Download a small `p02_sdgcn_results.zip` containing only metrics, environment, confusion matrix, summary.
5. Import with `scripts/import_colab_results.ps1` on Windows. Review, then commit+push `results/p02_sdgcn/<run-id>`.

Do not publish raw data/checkpoints. `results/p02_sdgcn/PAPER_REPORTED_METRICS.md` contains official Table 3 numbers for reference only.
