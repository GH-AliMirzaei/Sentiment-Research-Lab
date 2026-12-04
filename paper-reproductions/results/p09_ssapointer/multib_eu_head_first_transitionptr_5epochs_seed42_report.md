# P09 Transition-Pointer Dependency Graph Baseline

- Paper: Fernández-González (2026), DOI: 10.1007/s10462-025-11463-9
- **Not the original SSAPointer model, and not a sentiment graph SF1 reproduction.**
- Dataset: multib_eu; encoding: head-first; original intermediate CoNLL-U source commit: e73628aa193945661a5852b3b05d22612129573a
- Train/dev/test sentences: 1064/152/305
- Epochs: 5; validation-selected epoch: 5; seed: 42
- **Test labeled dependency arc micro-F1**: 0.343470
- **Test unlabeled dependency arc micro-F1**: 0.460948

## Scientific limitations
- Does not implement the published BiLSTM/co-parent/PoS/lemma/mBERT/beam-search configuration.
- Does not convert decoded dependencies back into full sentiment opinion tuples; **SF1 cannot be reported**.
- Gold dependency structures were already encoded by the 2021 Barnes preprocessing; not original opinion quadruples.
- Exact reproduction must use the original SSAPointer code and its sentiment-graph evaluation.
- The train-derived vocabulary is not fine-tuned with a pretrained LLM.
