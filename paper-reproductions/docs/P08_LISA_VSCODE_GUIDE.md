# P08 — LISA (2026): original processed EN/DE/FR data, GCN/GAT experimental reimplementation

Original paper: Zaki, Youssef, El-gamal & Abd-Elrahem (2026), *LISA: language independent sentiment analysis using graph neural networks*, Complex & Intelligent Systems, 12, 45.
DOI: https://doi.org/10.1007/s40747-025-02145-8
Authors' code + processed data: https://github.com/mabdelrahem202/LISA

## Scientific status

**Paper-aligned study, NOT exact reproduction of reported numbers.** Unlike previous P05-P07 text+image studies, this paper targets **text-only, binary multilingual sentiment**. The authors compare GCN and GAT using English, German, French and 2 corpora; this package uses their six `*.processed` language-specific train/test files for one processed corpus, and trains a GCN and GAT for each language. It uses 5-epoch training as requested for a quick experimental first pass; authors report much longer runs (50–200 epochs). Models include graph-based word-level convolution or attention and binary graph classification. Not directly comparable to P05-P07 accuracy/F1 (different data, modalities, task, and classes).

### Transparent changes from paper/official scripts

- Uses **the authors' original processed EN/DE/FR training and testing files**, with no text substitution or label fabrication. Word-frequency strings converted to token sequences.
- Fresh train-only per-language Word2Vec (skip-gram) instead of downloading pretrained German/French embeddings referenced in official source.
- New standalone pure-PyTorch GCN/GAT with adjacent-token undirected sentence graphs and masked graph-mean pooling, rather than the authors' torch-geometric scripts, semantic SRL/SENNA, or FRED RDF pipeline.
- Creates an 85/15 stratified train/validation split **within** the original author train file; original test is held out until final evaluation. Word2Vec is trained only on the 85% portion.
- **Separate model for each language**; no true cross-language zero-shot transfer test or multilingual embedding alignment. Do not conclude “language independence” from this alone.
- 5 supervised epochs and 10 Word2Vec training epochs by default; original uses different/much longer schedules. Runs GCN and GAT on all three languages (six experiments).
- Per-language per-model best epoch chosen by validation Macro-F1, test measured after selection; raw processed data, embeddings, checkpoints stay local.

## Windows VS Code — commands

Repository root: `C:\Users\Mr.Mirzaie\source\repos\Sentiment-Research-Lab`.

```powershell
$repo = 'C:\Users\Mr.Mirzaie\source\repos\Sentiment-Research-Lab'
Expand-Archive "$HOME\Downloads\P08_LISA_VSCode_AddOnly.zip" -DestinationPath $repo -Force
Set-Location "$repo\paper-reproductions"
$python = Join-Path $repo '.venv\Scripts\python.exe'
& $python .\scripts\p08_run.py --mode check
if ($LASTEXITCODE -ne 0) { throw 'P08 check failed' }
```

Clone external authors' source to **local ignored data directory**. This step downloads the authors' six original processed files; it does not change the user's GitHub repository or any P02-P07 code:

```powershell
$source = Join-Path $repo 'paper-reproductions\data\raw\p08_lisa_source'
if (-not (Test-Path (Join-Path $source '.git'))) {
    if (Test-Path $source) { throw 'Target directory exists but is not a Git checkout; inspect before cloning.' }
    git clone --depth 1 https://github.com/mabdelrahem202/LISA.git $source
    if ($LASTEXITCODE -ne 0) { throw 'Official source clone failed' }
}
& $python .\scripts\p08_run.py --mode prepare
if ($LASTEXITCODE -ne 0) { throw 'P08 source audit failed' }
```

Check `--mode prepare` prints 3 languages' exact counts and file sha256. Expected typically ~2000 train/~200 test per language; use **actual audit** as authoritative, not expected guesses.

Run **six actual experiments** (three languages × GCN and GAT), each 5 epochs. Runs on CUDA automatically when available:

```powershell
& $python .\scripts\p08_run.py --mode train --epochs 5 --batch-size 32 --word2vec-epochs 10 --max-tokens 64
if ($LASTEXITCODE -ne 0) { throw 'P08 training failed' }
```

Output on successful completion:

- `results/p08_lisa/lisa_en_de_fr_gcn_gat_5epochs_seed42_metrics.json`
- `results/p08_lisa/lisa_en_de_fr_gcn_gat_5epochs_seed42_report.md`
- `runs/p08_lisa/lisa_en_de_fr_gcn_gat_5epochs_seed42/{en,de,fr}_{gcn,gat}_best.pt` (LOCAL ONLY)

Script refuses to overwrite checkpoints/results. If a run crashes midway, inspect `runs/p08_lisa/` and discuss safe resume; do not delete files blindly.

For reference, authors run longer trials; separate new experiment can use `--epochs 150`, resulting in a distinct filename. Keep metrics separate and note changed hyperparameters.

After **all six actual test results** appear, run from repo root:

```powershell
Set-Location $repo
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned -Force
& .\paper-reproductions\scripts\p08_push.ps1
```

Type `PUBLISH` only after reviewing the seven allowlisted P08 files. Never `git add .`. Six stray unnamed untracked files in the root may remain from prior PowerShell pastes; do not modify or stage them.

## How to interpret results

Test Accuracy, Macro-F1, negative/positive precision/recall/F1, and binary confusion matrices are reported per language and architecture. Different results than official paper are **expected** because pretrained embeddings, graph construction and epochs differ. This is a valid controlled *new experiment on the authors' source data*, not an exact replication. Future genuine reproduction must use original complete code, embeddings, graph-construction methods, data filtering and training schedule, and document seeds and source commits.
