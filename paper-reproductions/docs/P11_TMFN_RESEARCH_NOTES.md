# P11 — CMU-MOSI multimodal sentiment regression

**Reference:** Fu, J., Fu, Y., Xue, H., and Xu, Z. (2025). *TMFN: a text-based multimodal fusion network with multi-scale feature extraction and unsupervised contrastive learning for multimodal sentiment analysis.* Complex & Intelligent Systems 11:133. DOI: https://doi.org/10.1007/s40747-024-01724-5

## Experimental scope

Independent **TMFN-inspired** experiment using the CMU-MOSI benchmark. This implementation is **not** an exact architectural or experimental reproduction of the original TMFN. It focuses on continuous sentiment regression (`[-3, 3]`) using pre-extracted, aligned **text, acoustic, and facial-visual** features from the *Self-MM* dataset release. No Twitter-2015, Twitter-2017, image-tag, or aspect-based labels are involved.

The paper reports CMU-MOSI binary Acc-2 (two conventions): 83.10 / 85.28; F1: 83.13 / 85.37; MAE: 0.709; Pearson correlation: 0.791. Those values describe the source study, not this repository. The exact F1 aggregation of this transfer implementation is explicitly reported and should not be conflated with the paper's score unless the protocols match.

## Data provenance

- Dataset: **CMU-MOSI** with original `train`, `valid`, and `test` partitions.
- Feature provider: https://github.com/thuiar/Self-MM (MMSA feature release), `MOSI/aligned_50.pkl`.
- Reference SHA1 (as published in Self-MM README): `5c62b896619a334a7104c8bef05d82b05272c71c`.
- Trusted pickle input location: `paper-reproductions/data/raw/p11_tmfn_mosi/MOSI/aligned_50.pkl`. Python pickle execution is unsafe for unknown/untrusted downloads; only use the cited academic source.
- The data reader checks modality dimensions, finite values, label range, original partitions, cross-split IDs where supplied, source SHA1 and row counts. A SHA1 mismatch is explicitly recorded, not silently ignored.

## Model and optimization

Text-only and three-modality variants are independently trained. Precomputed feature tensors are inputs, not gradients through an original BERT model or raw video/audio feature extractor. All **P11 multi-scale convolutional encoders**, projection layers, text-guided audio/video gates, cross-attention, fusion modules and regression heads are trainable.

- Depthwise temporal convolutions at kernels 1, 3, 5, 7; channel-wise feature selection.
- Text-guided audio/video gating and cross-modal attention.
- In-batch cross-modal symmetric InfoNCE contrastive regularizer (multimodal only).
- Smooth-L1 sentiment regression and AdamW; default 5 epochs, seed 42, minibatch 32.
- Model selection by lowest validation MAE only. Held-out test evaluation follows validation checkpoint selection, with feature-removed and shuffled-modality ablations.

## Metrics and interpretation

Continuous metrics: MAE (lower is better), Pearson correlation. Binary derived metrics: Accuracy/F1 under negative vs nonnegative, and negative vs positive excluding zero labels. The metric file distinguishes **weighted F1** from **macro F1**; binary class partitions cannot be compared directly with aspect-level sentiment results in other experiments.

The results report and metric files are generated **only after actual training on the real CMU-MOSI source**. No offline unit test or synthetic smoke run is treated as a scientific result.

## Execution

```text
python paper-reproductions/scripts/p11_run.py --mode check
python paper-reproductions/scripts/p11_run.py --mode prepare
python paper-reproductions/scripts/p11_run.py --mode train --epochs 5 --batch-size 32 --seed 42
```

The `data/raw` and `runs` folders remain local and are not included in the Git commit. Generated metrics and report reside in `results/p11_tmfn/`. The script refuses to overwrite an existing run. The independent transfer baseline does not claim the paper's reported effectiveness or exact module-by-module reproducibility.
