# P05 ANDF-inspired MASC baseline: twitter2015_bert_resnet18_gated_5epochs_seed42

This is NOT the original ANDF implementation or its published Accuracy/F1 reproduction.

- Dataset: twitter2015; source: https://github.com/CopotronicRifat/TwitterDataMABSA
- Input: real tweet text, gold aspect and real image.
- Encoders: frozen BERT-base-uncased and frozen pretrained ResNet18.
- Learned: aspect-conditioned visual gate, Transformer fusion, sentiment classifier.
- Epochs: 5; selected by validation Macro-F1: 5.
- Official train/dev/test split identities untouched; test held out until model selection.
- Clean test Accuracy: 0.664417
- Clean test Macro-F1: 0.583704
- No-image test Macro-F1: 0.592304
- Shuffled-image test Macro-F1: 0.542371
- Masked-feature test Macro-F1: 0.595737

Feature perturbations are proxy ablations, not image-space occlusion tests.
Source images, model weights and pretrained feature caches remain local.
