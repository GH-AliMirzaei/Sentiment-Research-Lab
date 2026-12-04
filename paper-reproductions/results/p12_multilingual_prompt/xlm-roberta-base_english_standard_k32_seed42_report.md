# P12 xlm-roberta-base_english_standard_k32_seed42

## Protocol
Exploratory implementation; not an exact replication of the paper.
Source training language: english; 32 rows/class; seed: 42.
Model: xlm-roberta-base; method: standard; source validation selected epoch: 4.
All target-language test sets were held out until checkpoint selection.

## Test results

| Language | Macro-F1 | Accuracy |
|---|---:|---:|
| arabic | 0.4188 | 0.4874 |
| english | 0.4895 | 0.5057 |
| french | 0.2577 | 0.3678 |
| german | 0.4569 | 0.4793 |
| hindi | 0.3107 | 0.3713 |
| italian | 0.4071 | 0.4736 |
| portuguese | 0.4036 | 0.4379 |
| spanish | 0.3768 | 0.4586 |

Paper: https://doi.org/10.1038/s41598-025-03559-7
Data: https://huggingface.co/datasets/cardiffnlp/tweet_sentiment_multilingual

The cloze verbalizer is English and single-token; cross-language bias is a study limitation.
