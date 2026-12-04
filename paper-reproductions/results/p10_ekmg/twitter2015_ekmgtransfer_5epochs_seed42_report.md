# P10 — MASC transfer experiment (twitter2015_ekmgtransfer_5epochs_seed42)

Liu et al., Neural Processing Letters (2025), DOI: 10.1007/s11063-025-11737-x.

## Scope

Aspect-conditioned MASC on the original Twitter-2015 or Twitter-2017 train/dev/test splits.
Independent PyTorch transfer model, **not the author’s EKMG implementation**.
The paper additionally uses BART, AMR, constituency parsing, ResNet-101, Faster R-CNN,
and joint aspect-term extraction; these components are not reproduced here.

## Model and validation protocol

- Finetuned pretrained BERT-base for both variants; contrast with P05–P07 frozen-encoder baselines.
- Multimodal model fine-tunes ResNet18 layer4, integrates spatial/global image evidence,
  aspect attention, multiscale text convolution and ImageNet category label semantics.
- Independent text-only control trained for an equal number of epochs.
- Five epochs per variant; seed 42; best validation Macro-F1 selects checkpoints.
- Test used once per selected model; image ablations apply to the fixed multimodal checkpoint.

## Held-out MASC test

| Model | Accuracy | Macro-F1 | Micro-F1 |
|---|---:|---:|---:|
| Text-only BERT | 0.7647 | 0.7138 | 0.7647 |
| Image/tag fusion | 0.7705 | 0.7256 | 0.7705 |

### Multimodal checkpoint ablations

| Ablation | Accuracy | Macro-F1 |
|---|---:|---:|
| clean | 0.7705 | 0.7256 |
| no_image | 0.7647 | 0.7190 |
| no_tags | 0.7686 | 0.7233 |
| shuffled_image | 0.7695 | 0.7251 |

Test accuracy difference (multimodal − text-only): +0.0058.
Test Macro-F1 difference: +0.0118.

Macro-F1, Micro-F1, and Accuracy are distinct; single-label three-class Micro-F1 equals Accuracy.
No JMABSA/MATE scores are claimed. No direct comparison with EKMG end-to-end JMABSA F1.
Image weights, raw data and checkpoints remain local.
