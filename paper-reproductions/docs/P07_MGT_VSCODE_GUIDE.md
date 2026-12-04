# P07 — MGT-inspired Parallel Gated Transfer Baseline (5 epochs)

**Original study:** Sijie Mai, Ying Zeng, Aolin Xiong, Haifeng Hu (2025), *Injecting Multimodal Information Into Pre-Trained Language Model for Multimodal Sentiment Analysis*, IEEE Transactions on Affective Computing. DOI: https://doi.org/10.1109/TAFFC.2025.3553149

**Authors' GitHub:** https://github.com/TmacMai/Multimodal-Gating-Transformer (observed README-only; do not assume full author source is available)

## Scientific scope — essential

Original MGT uses a pretrained **T5** with **language, acoustic and visual** sequences on **CMU-MOSI/MOSEI** for continuous sentiment regression, incorporating parallel cross-modal additive attention, a gate and matching/margin losses. **This is NOT that model.** Our transfer baseline uses the actual cached **P05 BERT-base [CLS] text+aspect and ResNet18 global image embeddings** for Twitter-2015 gold-aspect 3-class sentiment classification.

The parallel additive attention distributes one **global visual feature vector** across two text-derived tokens. It is **not** frame/pixel-level attention or fine-tuning of T5/BERT/ResNet18. The learnable visual gate and auxiliary matching/margin loss are architectural ideas inspired by MGT. It is suitable for comparison against P05/P06 **on the same fixed feature cache**, not a direct comparison to the original paper's reported regression metrics.

## Steps in VS Code PowerShell

Run from `paper-reproductions` with **repository ROOT** `.venv` Python (CUDA-enabled):

```powershell
$repo = 'C:\Users\Mr.Mirzaie\source\repos\Sentiment-Research-Lab'
Set-Location "$repo\paper-reproductions"
$python = Join-Path $repo '.venv\Scripts\python.exe'
& $python .\scripts\p07_run.py --mode check
& $python .\scripts\p07_run.py --mode prepare --max-length 96 --max-missing 0
& $python .\scripts\p07_run.py --mode train --epochs 5 --batch-size 32 --max-length 96 --max-missing 0
```

Check/prepare **do not download or train**. The code uses the original Twitter-2015 TSVs, images and cached P05 features already present. It requires `paper-reproductions/src/paperlab/p05_andf.py` (including the prior v3 TSV parser fix), the original downloaded dataset and P05 feature caches.

### Integrity guards

- Original TSV SHA256 values are pinned to the verified P05 experiment. All train/validation/test sample order, image filenames, aspect text and labels are compared with the cache.
- All 3,179 train / 1,122 val / 1,037 test original aspect rows required; no image removal is allowed.
- Image IDs must not repeat across splits; Test never used for checkpoint selection.
- Local model checkpoint saved at each epoch and resumed after an interruption. Final result files are never overwritten.
- `--epochs 5` is mandatory for the canonical output, and seed is fixed at 42.

### Outputs

`results/p07_mgt/twitter2015_mgt_parallel_gate_5epochs_seed42_metrics.json`

`results/p07_mgt/twitter2015_mgt_parallel_gate_5epochs_seed42_report.md`

Local weights under `runs/p07_mgt/twitter2015_mgt_parallel_gate_5epochs_seed42/`, excluded from Git.

The final selected model is assessed for `clean`, `no_image`, `image_shuffled`, `no_gate`, `vision_feature_mask30`. These are **inference perturbations**, not independently trained ablations.

## GitHub (after successful training only)

Run `& .\paper-reproductions\scripts\p07_push.ps1` from the repository root. Only seven P07 source/report files are staged. Approve with uppercase `PUBLISH` after reviewing the file list. If the repository contains other staged files, the script refuses to run. No raw dataset, image, cache or model weights are committed.
