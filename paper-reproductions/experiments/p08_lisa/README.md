# LISA — 2026

**Title:** LISA: language independent sentiment analysis using graph neural networks

**DOI:** https://doi.org/10.1007/s40747-025-02145-8

**Task:** Multilingual sentiment classification

**Architecture:** Text-to-graph -> Word2Vec features -> GCN/GAT -> sentiment classifier

**Original data:** English, French, German

**Author code:** https://github.com/mabdelrahem202/LISA

**Status:** official authors repository verified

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
