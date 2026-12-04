# P06 CorMulT-inspired transfer baseline - 5+5 epochs

**NOT an exact reproduction.** Original CorMulT is text/audio/video on CMU-MOSEI;
this experiment transfers the two-stage correlation learning idea to text/image gold-aspect Twitter-2015.

## Validation selection
- Contrastive stage: epoch 1; validation loss 3.982886
- Classifier: epoch 3; validation Macro-F1 0.576441

## Held-out test
| Mode | Accuracy | Macro-F1 |
|---|---:|---:|
| clean | 0.6480 | 0.6033 |
| no_image | 0.6606 | 0.5694 |
| image_shuffled | 0.6548 | 0.6102 |
| no_correlation | 0.6316 | 0.5942 |
| vision_feature_mask30 | 0.6596 | 0.6208 |

## Method and limitations
- All 3,179 train, 1,122 validation and 1,037 test aspect rows from P05 retained; zero missing images.
- P05 frozen feature cache reused; no image/weight re-download; model learns correlations and classification only.
- Contrastive positives: original matched text-aspect/image; negatives: within-batch nonmatching images.
- Duplicate image IDs within each contrastive batch excluded by selecting one row per image each epoch.
- Frozen feature pooling loses token/frame-level alignment; not audio/visual/language CMU-MOSEI.
- Ablations measured on selected Test checkpoint, not separate retrained models.
- Original data, TSV, image files, and P02-P05 outputs are not modified.

Source paper: https://doi.org/10.1109/TAFFC.2025.3559866
Author code: https://github.com/YAMY1234/CorMulT
