# P03 — ATESA-BÆRT: local GPU BERT baseline (MAMS-ATSA)

## What the paper does

Apostol et al. (Knowledge-Based Systems, 2025), ATESA-BÆRT, DOI 10.1016/j.knosys.2025.113987.
Official authors' code: https://github.com/DS4AI-UPB/ATESA-BAERT

It splits ABSA into ATE (identify aspect spans using IOB tags) and ATSA (sentiment of each detected aspect). The full paper combines BERT and BART with Linear, BiLSTM and CNN-BiLSTM models in a heterogeneous ensemble. **This P03 starter trains one BERT+Linear model for each of the two tasks, with the original MAMS-ATSA XML train/val/test splits. It does not reproduce the complete ensemble.**

## Files added (no previous P02 files touched)

- `src/paperlab/p03_atesa.py` — dataset parser/validation, char-offset-based IOB labels, model heads, training evaluation functions.
- `scripts/p03_run.py` — check, MAMS XML download, independent BERT training for both tasks and recording output.
- `tests/test_p03_atesa.py` — offline tests for XML parsing, offsets, IOB, metrics and gradient flow.
- `docs/P03_ATESA_VSCODE_GUIDE.md` — this guide.

## Prerequisites

Existing repo root Python `..\.venv\Scripts\python.exe` with CUDA-enabled PyTorch, Transformers and scikit-learn. Confirmed by previous P02 GPU run, but check again. First dataset/model download requires internet; dataset rights/attribution remain with original authors.

**PowerShell in VS Code:**

```powershell
cd "C:\Users\Mr.Mirzaie\source\repos\Sentiment-Research-Lab\paper-reproductions"
$python = "..\.venv\Scripts\python.exe"

# 1. Tests and GPU check. No download and no training:
& $python .\scripts\p03_run.py --mode check

# 2. Obtain MAMS-ATSA official splits and inspect source/counts:
& $python .\scripts\p03_run.py --mode prepare

# 3. Run 5 epochs for ATE plus 5 epochs for ATSA on local GPU:
& $python .\scripts\p03_run.py --mode train --epochs 5 --batch-size 2 --max-length 96
```

Each task is fine-tuned separately; epochs are *per task*. First run downloads `google-bert/bert-base-uncased` from Hugging Face if not cached. CUDA GPU is required by default. If OOM, choose a **new** `--run-id` and `--batch-size 1` rather than overwriting the previous run.

## Outputs

With defaults:
- `results/p03_atesa/mams_bert_linear_5epochs_seed42_metrics.json` — versioned full evidence: dataset SHA256, environment, hyperparameters, val curves, test classification report and E2E metrics.
- `results/p03_atesa/mams_bert_linear_5epochs_seed42_report.md` — short report.
- `runs/p03_atesa/mams_bert_linear_5epochs_seed42/ate_linear_best.pt` — local checkpoint (ignored).
- `runs/p03_atesa/mams_bert_linear_5epochs_seed42/atsa_linear_best.pt` — local checkpoint (ignored).

The original XML is cached under `data/raw/p03_mams/` and ignored by Git, as are model checkpoints. The script deliberately refuses to overwrite a previous run with the same run ID.

Three **different** metrics must not be confused:
1. **ATE exact-span F1** — can the model extract aspect text spans?
2. **ATSA gold-aspect Accuracy / Macro-F1** — given *correct* aspect, how well can it classify sentiment?
3. **End-to-end exact aspect+polarity F1** — can both parts jointly extract an aspect with correct sentiment?

Validation selects the checkpoint separately for each task; test metrics are computed **only after both are trained**.

## Before pushing to GitHub

Inspect the JSON and MD reports, verify values, then stage just the **four new project files** above and **two results files** (six files total). Do **not** use `git add .`; previous stray untracked PowerShell-named files must remain excluded. Do not push `data/raw/`, `runs/`, `.venv/`, or `*.pt`.

A convenience guarded script `scripts/p03_push.ps1` is included; it checks the exact file paths, stages only them, requires `PUSH` in uppercase, and then commits/pushes to `feature/sentiment-paper-reproductions`. Do not run it until training finishes and results have been reviewed. The push script itself is a seventh new source file that will be committed.

## Reproducibility caveats

The original article also uses SemEval 2016 Restaurants, BART and ensemble voting, with different training/validation and evaluation procedures; paper scores **are not directly comparable** to our P03 baseline. The original raw data and exact SHA256 hashes are logged.

## Official MAMS overlapping span handling (P03 correction)

The original `train.xml`, `val.xml`, and `test.xml` may have two aspect spans
that overlap in character offsets. This is valid for the XML annotation format
but cannot be encoded in a *single* O/B/I label per token. Earlier parser code
incorrectly stopped on the first such sentence.

The corrected parser keeps **all** original aspects for the ATSA task and the
unchanged gold spans used for evaluation. For *ATE training targets only*,
`ate_iob_projection` chooses a deterministic maximum-cardinality subset of
non-overlapping spans. This choice is logged separately per split in
`data/raw/p03_mams/p03_split_manifest.json` under
`ate_single_iob_overlap_audit`. Thus ATE is **not a lossless encoding** of
the official gold annotations, and ATE/e2e scores must be interpreted with
this limitation in mind. No source XML is changed or truncated.

The original dataset is preserved, and all test annotations are evaluated.
No model rearchitecture or changes to earlier P02 experiments are made.
