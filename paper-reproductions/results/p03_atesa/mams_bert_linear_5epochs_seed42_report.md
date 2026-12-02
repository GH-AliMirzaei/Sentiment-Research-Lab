# P03 ATESA-BÆRT — MAMS-ATSA local BERT baseline

**Not the complete author ensemble.** This independently trains BERT+Linear ATE and BERT+Linear ATSA.

- Source Git commit (pre-run): `a3fe92c63aad29034f7b06beea4d42e8a6df004b`
- Dataset: MAMS-ATSA, original official train/val/test XML
- Epochs per task: 5; batch=2; seed=42
- ATE exact span Test F1: **0.7619**
- ATSA Test accuracy (gold aspects): **0.8211**
- ATSA Test macro-F1 (gold aspects): **0.8139**
- End-to-end Test exact span + polarity F1: **0.6362**

Validation used to select checkpoints; test used only after both models were trained.
Original model weights are under ignored `runs/`; do not push them.
Overlapping MAMS gold aspects are preserved; single-label IOB ATE training can represent only a deterministic non-overlapping subset. See split_manifest.splits[*].ate_single_iob_overlap_audit.
Official paper also evaluates BART, BiLSTM, CNN-BiLSTM ensembles and SemEval2016; do not claim score parity.
