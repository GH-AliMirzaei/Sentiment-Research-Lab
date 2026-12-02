# P02 SD-GCN — run locally in VS Code and push

## What this contains
Two **new files only**, under `paper-reproductions/scripts/`:
- `p02_vscode_run.py` — downloads real SemEval14 Restaurant ABSA-PyTorch 3-line files; prepares a grouped 10% validation split; runs existing project tests and independent BERT+Biaffine+GCN training; writes a safe metrics report. **No original Python source files overwritten**.
- `p02_push.ps1` — checks the current branch, stages only `paper-reproductions/`, blocks unrelated and model/dataset files, commits with approval, pushes to the existing `origin`.

## Precondition
Your repo already contains `paper-reproductions/src/paperlab/{sdgcn.py, train_sdgcn.py, datasets.py}`, `scripts/prepare_absa_splits.py`, and Python venvs as previously configured.
- Project Python for pytest: `paper-reproductions/.venv/Scripts/python.exe` (CPU).
- Repository Python for BERT training: `.venv/Scripts/python.exe` (CUDA GPU, if working).
- Internet access needed on first execution for dataset (from ABSA-PyTorch) and BERT weights (from Hugging Face).

## PowerShell in VS Code
```powershell
cd "C:\Users\Mr.Mirzaie\source\repos\Sentiment-Research-Lab\paper-reproductions"
& .\.venv\Scripts\python.exe .\scripts\p02_vscode_run.py --mode check
& .\.venv\Scripts\python.exe .\scripts\p02_vscode_run.py --mode all --epochs 1 --batch-size 2
# If the first run succeeds, a deeper run:
& .\.venv\Scripts\python.exe .\scripts\p02_vscode_run.py --mode train --epochs 3 --batch-size 2
```
**Note:** The executable `paper-reproductions/.venv` merely launches the wrapper; actual training defaults to repo root `.venv` (CUDA), not the CPU env.

After training, metrics are in `results/p02_sdgcn/p02_rest14_local_metrics.json` and report in `results/p02_sdgcn/P02_REST14_LOCAL_REPORT.md`. Model weights are in ignored `runs/`.

Publish (optional, after checking output):
```powershell
cd "C:\Users\Mr.Mirzaie\source\repos\Sentiment-Research-Lab"
& .\paper-reproductions\scripts\p02_push.ps1
```
If the `.ps1` execution policy blocks it, open the `.ps1` file and execute its commands in PowerShell, or temporarily use `Set-ExecutionPolicy -Scope Process Bypass` only if permitted by your organization.

**Scientific warning:** This is a real-data training run of an independent architecture-inspired model; it is not an exact reproduction of the authors' SD-GCN implementation. The validation split and training hyperparameters differ.
