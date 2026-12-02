# P02 — SemEval 2014 Restaurant local training

**Status:** real dataset trained; independent architecture-inspired baseline, NOT an exact reproduction of the SD-GCN authors' implementation.

- Train / valid / test: {'train': 3239, 'valid': 368, 'test': 1120}
- Test accuracy: 0.8339
- Test macro-F1: 0.7486
- Test loss: 0.6591
- Epochs: 1
- Seed: 42
- Model selection: validation macro-F1 = 0.7155
- Data: ABSA-PyTorch SemEval14 Restaurant raw splits; valid is grouped 10% from training, seeded; test kept separate.
- Metric and source hashes: `p02_rest14_local_metrics.json`.
- Not comparable as exact author-code reproduction without matching architecture, preprocessing, splits, and hyperparameters.
