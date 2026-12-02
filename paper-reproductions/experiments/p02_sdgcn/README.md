# SD-GCN — 2024

**Title:** Graph Convolutional Network with Syntactic Dependency for Aspect-Based Sentiment Analysis

**DOI:** https://doi.org/10.1007/s44196-024-00419-6

**Task:** Aspect sentiment classification

**Architecture:** BERT sentence-aspect pair -> biaffine word-relation scoring -> multi-channel GCN -> aspect pooling -> sentiment classifier

**Original data:** SemEval14 Restaurant, SemEval14 Laptop, SemEval15 Restaurant, Twitter

**Author code:** https://github.com/z1898/SD-GCN

**Status:** official repo link in source PDF; experimental local baseline provided

## Reproduction checklist

- [ ] Explain each architecture component and all relevant equations.
- [ ] Confirm dataset provenance and license.
- [ ] Verify identical train/validation/test splits and preprocessing.
- [ ] Record official author commit if available.
- [ ] Freeze dependency versions and record hardware.
- [ ] Train a tiny smoke run without reporting paper-level scores.
- [ ] Train full experiment and record seeds, hyperparameters and checkpoints.
- [ ] Evaluate using metrics appropriate for THIS paper's task.
- [ ] Compare author-reported and reproduced results without mixing datasets.
- [ ] Run ablation and analyze error cases.

The presence of this study card does not mean its architecture has been reproduced.
