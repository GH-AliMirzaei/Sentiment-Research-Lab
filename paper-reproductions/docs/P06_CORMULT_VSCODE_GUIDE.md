# P06 - CorMulT-inspired correlation-learning transfer (Twitter-2015)

**DO NOT CITE THIS EXPERIMENT AS A REPRODUCTION OF THE ORIGINAL CorMulT.**

## Exact source paper / reproducibility distinction

- Li, Yangmin; Zhu, Ruiqi; Li, Wengen. *CorMulT: A Semi-Supervised Modality Correlation-Aware Multimodal Transformer for Sentiment Analysis*. IEEE Transactions on Affective Computing 16(3), 2025. DOI: https://doi.org/10.1109/TAFFC.2025.3559866
- Author repository: https://github.com/YAMY1234/CorMulT
- Original **three modalities**: text, audio, video; benchmark **CMU-MOSEI**; two-stage correlation contrastive pretraining followed by correlation-aware sentiment prediction.
- This independent **adaptation** is **two modalities**: text/aspect, image; benchmark **Twitter-2015 gold-aspect Multimodal Aspect Sentiment Classification (MASC)**. It reuses the frozen pooled BERT-base and ResNet18 vectors actually extracted from original real images during P05.
- This is neither the exact CorMulT authors' code nor a direct comparison to original CMU-MOSEI paper results. It is an ablation/transfer experiment alongside P05.

## Architecture and protocol

1. **Stage 1: unsupervised** correspondence pretraining. BERT-text+aspect vectors and ResNet18 image vectors are projected into a normalized shared 64-D correlation embedding. A symmetric text-to-image and image-to-text in-batch InfoNCE loss learns matching. Stage 1 ignores sentiment labels entirely. Since the original Twitter MASC data repeat images for multiple aspects, **one aspect row per unique image is sampled deterministically in each stage-1 epoch** to eliminate the known false-negative duplicate-image issue within a batch. Validation selects the best stage-1 checkpoint by its contrastive loss.
2. **Stage 2: supervised** sentiment classifier. Its frozen stage-1 evaluator produces a per-row cosine correlation coefficient. The coefficient weights the visual representation, then a four-token two-layer Transformer predicts three-way (negative/neutral/positive) gold-aspect sentiment. **All 3,179 original train rows** are used. Validation Macro-F1 selects the best checkpoint. The original untouched **1,037-row Test split** is evaluated only after both stage checkpoints are selected.
3. **Ablations** at the selected test checkpoint: clean, no image, shuffled image features, no correlation weighting, and masked 30% of vision feature dimensions. These are **inference-only ablations**, not independently retrained baselines.

## Dataset, split & cache (no new downloads)

This run requires files already created and audited during P05:

- `paper-reproductions/data/raw/p05_twitter_mabsa/twitter2015/{train,dev,test}.tsv`
- `paper-reproductions/data/raw/p05_twitter_mabsa/twitter2015_images/` (3,502 original images)
- `paper-reproductions/data/processed/p05_andf/twitter2015_{train,val,test}_bert_resnet18_mlen96.pt`

Data SHA-256 from prior verified P05 audit is checked and all cached feature metadata, label order and feature shapes must match the original TSV rows. **No missing images, sample drops, substitutions, or image re-download** are allowed. We audit exact text+aspect+image overlaps across splits and also report shared image IDs separately; sharing a picture alone does not prove exact record duplication. No P05 cache is modified.

## VS Code commands (PowerShell)

From repository root:

```powershell
cd "C:\Users\Mr.Mirzaie\source\repos\Sentiment-Research-Lab\paper-reproductions"
$python = "..\.venv\Scripts\python.exe"
& $python .\scripts\p06_run.py --mode check
& $python .\scripts\p06_run.py --mode prepare --max-length 96 --max-missing 0
& $python .\scripts\p06_run.py --mode train --pretrain-epochs 5 --epochs 5 --pretrain-batch-size 64 --batch-size 32 --max-length 96 --max-missing 0
```

For canonical naming and reproducibility, epochs, seed 42, max-length 96 are fixed. **5 pretraining epochs + 5 classifier epochs**. This is *not* five total epochs.

## Outputs

- `results/p06_cormult/twitter2015_cormult_transfer_5pre5ft_seed42_metrics.json`
- `results/p06_cormult/twitter2015_cormult_transfer_5pre5ft_seed42_report.md`
- Local-only weights and training resume state under `runs/p06_cormult/twitter2015_cormult_transfer_5pre5ft_seed42/`.

Interrupted training can be restarted with the **same** train command: completion checkpoints and optimizer state are loaded and completed epochs are not repeated. Running with final results already present refuses overwrites.

## Git publishing (only after verified final test)

From the repository root:

```powershell
& .\paper-reproductions\scripts\p06_push.ps1
```

Read the staged file summary before entering `PUBLISH`. The script refuses any pre-existing staged files, wrong branch, missing metrics/report or whitespace errors, and never stages the raw data, feature caches or model weights. Pre-existing stray untracked filenames in the root remain untouched.

## Research limitations

- Not a replica of CorMulT's three-modal audio/video/text topology or original benchmark.
- The pooled frozen BERT/ResNet18 embeddings exclude token-level and frame-level temporal alignment; compared to original CorMulT, this is a simplified transfer study.
- In-batch InfoNCE may contain *semantic* false negatives despite image-ID deduplication.
- Reusing P05 frozen embeddings makes a controlled comparison but does not fine-tune the BERT or ResNet18 encoders.
- Test ablations alone do not establish causal performance gains; reproduce across seeds, confidence intervals and additional independent datasets before making publication-grade claims.
