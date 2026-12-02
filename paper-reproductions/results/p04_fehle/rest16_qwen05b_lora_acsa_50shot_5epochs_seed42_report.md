# P04 Fehle-inspired Rest-16 ACSA laptop experiment

**Not the original paper's LLaMA3-8B QLoRA implementation.**

- Architecture: Qwen/Qwen2.5-0.5B-Instruct, fp16 LoRA rank 8; task: ACSA
- Training sentences: 50; epochs: 5; batch: 1; grad accum: 4
- Original train/test mirror: https://raw.githubusercontent.com/YaxinCui/ABSADataset/main/SemEval2016Task5Corrected/train/restaurants_train_english.xml / https://raw.githubusercontent.com/YaxinCui/ABSADataset/main/SemEval2016Task5Corrected/test/restaurants_test_english.xml
- Original test untouched; best epoch 2 selected on validation only
- Best validation tuple micro-F1: 0.5265
- Held-out test tuple micro-F1: 0.5034
- Held-out test exact sentence accuracy: 0.4009
- Invalid test predictions: 11/676
- Derived ACD test micro-F1: 0.5687 (not a separate model)

## Research caveats
Different model, LoRA rather than QLoRA, third-party corrected SemEval XML mirror, separately seeded validation split; these metrics must not be presented as Fehle et al.'s reproduction.
The small 50-sentence condition is a pilot; confirm across seeds and 500/full training settings.
