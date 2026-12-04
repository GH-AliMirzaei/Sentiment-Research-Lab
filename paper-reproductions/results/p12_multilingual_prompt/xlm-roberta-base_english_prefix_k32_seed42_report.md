# P12 xlm-roberta-base_english_prefix_k32_seed42

## Protocol
Exploratory implementation; not an exact replication of the paper.
Source training language: english; 32 rows/class; seed: 42.
Model: xlm-roberta-base; method: prefix; source validation selected epoch: 5.
All target-language test sets were held out until checkpoint selection.

## Test results

| Language | Macro-F1 | Accuracy |
|---|---:|---:|
| arabic | 0.4467 | 0.5218 |
| english | 0.5539 | 0.5989 |
| french | 0.3405 | 0.4287 |
| german | 0.4236 | 0.4770 |
| hindi | 0.3479 | 0.4253 |
| italian | 0.4489 | 0.5172 |
| portuguese | 0.3674 | 0.4460 |
| spanish | 0.3712 | 0.4667 |

Paper: https://doi.org/10.1038/s41598-025-03559-7
Data: https://huggingface.co/datasets/cardiffnlp/tweet_sentiment_multilingual

The cloze verbalizer is English and single-token; cross-language bias is a study limitation.
