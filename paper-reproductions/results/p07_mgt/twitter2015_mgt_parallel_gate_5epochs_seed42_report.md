# P07 MGT-inspired Twitter-2015 transfer baseline (5 epochs)

**Not an exact author reproduction.** Original MGT uses T5 with text/audio/vision on CMU-MOSI/MOSEI.
This baseline uses text+aspect+real-image cached BERT/ResNet18 embeddings on Twitter-2015.

## Validation model selection
- Best epoch: 3 / 5
- Validation Macro-F1: 0.558693

## Test evaluation
| Image condition | Accuracy | Macro-F1 |
|---|---:|---:|
| clean | 0.681774 | 0.575958 |
| no_image | 0.675024 | 0.593940 |
| image_shuffled | 0.675988 | 0.577951 |
| no_gate | 0.684667 | 0.580668 |
| vision_feature_mask30 | 0.684667 | 0.587209 |

## Methodological constraints
- All 3179/1122/1037 original train/val/test aspect rows retained; no missing images.
- Source TSV SHA256 and ordered feature-cache vectors verified before training.
- Frozen ResNet18 global pooled image vector has NO patch/region granularity.
- Validation selects checkpoint; Test is evaluated once only on that checkpoint.
- No visual ablation is claimed as a separately retrained model.
- The auxiliary alignment loss uses only train batch matched/different-image pairs.
- Small test fluctuations do not establish statistical significance.
- No data downloads, raw media, pretrained backbones or checkpoints are published.

Paper DOI: https://doi.org/10.1109/TAFFC.2025.3553149
Authors README: https://github.com/TmacMai/Multimodal-Gating-Transformer
