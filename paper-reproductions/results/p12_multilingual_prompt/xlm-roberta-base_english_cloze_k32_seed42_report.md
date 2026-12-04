# P12 xlm-roberta-base_english_cloze_k32_seed42

## Protocol
Exploratory implementation; not an exact replication of the paper.
Source training language: english; 32 rows/class; seed: 42.
Model: xlm-roberta-base; method: cloze; source validation selected epoch: 5.
All target-language test sets were held out until checkpoint selection.

## Test results

| Language | Macro-F1 | Accuracy |
|---|---:|---:|
| arabic | 0.5885 | 0.6103 |
| english | 0.5919 | 0.6264 |
| french | 0.4943 | 0.4862 |
| german | 0.5553 | 0.5782 |
| hindi | 0.3881 | 0.4655 |
| italian | 0.4869 | 0.5494 |
| portuguese | 0.4265 | 0.5207 |
| spanish | 0.4948 | 0.5667 |

Paper: https://doi.org/10.1038/s41598-025-03559-7
Data: https://huggingface.co/datasets/cardiffnlp/tweet_sentiment_multilingual

The cloze verbalizer is English and single-token; cross-language bias is a study limitation.
