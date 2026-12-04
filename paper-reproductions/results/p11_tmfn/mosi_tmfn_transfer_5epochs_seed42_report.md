# P11 — MOSI multimodal sentiment regression

**Reference:** Fu, J.; Fu, Y.; Xue, H.; Xu, Z. (2025). TMFN: a text-based multimodal fusion network with multi-scale feature extraction and unsupervised contrastive learning for multimodal sentiment analysis. *Complex & Intelligent Systems* 11:133. https://doi.org/10.1007/s40747-024-01724-5

**Protocol:** CMU-MOSI, Self-MM `MOSI/aligned_50.pkl`; original train/valid/test partitions; seed 42; 5 epochs. Select checkpoint by validation MAE; held-out test evaluated once per selected variant. Acoustic and vision features are precomputed; model contains trainable multi-scale, gating, cross-attention and InfoNCE layers.

| Variant | Test MAE ↓ | Pearson Corr ↑ | Acc2 (negative/nonnegative) ↑ | Acc2 (negative/positive; zeros excluded) ↑ |
|---|---:|---:|---:|---:|
| Text-only | 0.9500 | 0.6694 | 76.97% | 77.59% |
| Text+audio+vision | 0.9537 | 0.6866 | 77.84% | 79.27% |

**Held-out ablations:** no-audio, no-vision, shuffled-audio and shuffled-vision results are recorded in the JSON metrics file. Any improvement over text alone must be interpreted in light of these ablations and repeat-seed uncertainty.

**Scope:** Independent TMFN-inspired transfer model, **not the authors' complete implementation**. Original TMFN includes BERT, COVAREP/FACET and distinct feature-processing/optimization choices. Published reference scores cannot be presented as reproduced results. F1 values in this experiment are explicitly labeled weighted and macro binary F1 and may use different aggregation conventions from the source paper.

**Source validation:** Self-MM feature-file SHA1 `5c62b896619a334a7104c8bef05d82b05272c71c`, reference SHA1 `5c62b896619a334a7104c8bef05d82b05272c71c`, match `True`.
