# P08 LISA — GCN vs GAT, English/German/French

**Important:** Paper-aligned experimental reimplementation on the authors' processed data; **NOT** an exact reproduction.
Code and dataset: https://github.com/mabdelrahem202/LISA
Paper DOI: https://doi.org/10.1007/s40747-025-02145-8

Source commit: `f675c94a1134e09cf49bb480f70058340522c050`
Epochs: 5; word2vec epochs: 10; seed: 42

| Language | Model | Best epoch (Val) | Original Test Accuracy | Original Test Macro-F1 |
|---|---|---:|---:|---:|
| en | gcn | 3 | 0.6465 | 0.6461 |
| en | gat | 5 | 0.6390 | 0.6266 |
| de | gcn | 1 | 0.5605 | 0.5600 |
| de | gat | 3 | 0.6305 | 0.6060 |
| fr | gcn | 3 | 0.6770 | 0.6769 |
| fr | gat | 3 | 0.6615 | 0.6524 |

## Differences from official paper

- Fresh train-only per-language Word2Vec rather than authors external pretrained embeddings
- Local pure-PyTorch sentence-graph GCN/GAT rather than authors PyTorch Geometric scripts
- Stratified validation created only from original training split
- 5 supervised epochs by default; authors also report 50-200 epochs
- Language-specific models only; no cross-lingual alignment or transfer claim
- Sentence adjacency between successive token occurrences; no SRL/SENNA or FRED RDF

## Scope

Text-only binary sentiment. This is not comparable directly with prior P05-P07 multimodal 3-class gold-aspect Twitter-2015 scores.
Each language has its own Word2Vec and separately trained GNN; results do NOT demonstrate zero-shot cross-lingual transfer.
Source test records were never used for model selection. Local checkpoints and raw data excluded from Git.
