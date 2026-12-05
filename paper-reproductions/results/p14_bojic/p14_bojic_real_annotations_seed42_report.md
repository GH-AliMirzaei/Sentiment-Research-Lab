# P14 – Human vs LLM Annotation Re-analysis

**This is an independent re-analysis of supplied annotations, not a verified exact reproduction.**

- Input SHA256: `1fd8991df71a3582e3c7e419181f132a2d4e15cb98b1e3cbba23808ae735e5ba`
- Total rows: 5700
- Unique item IDs: 100
- Human annotators: 33
- LLM model variants: GPT-3.5, GPT-4, GPT-4o, GPT-4o-mini, Gemini, Hard Prompt GPT-4o, Lamma-3.1, Mixtral

Inter-rater alpha is ordinal; repeat-time ICC is ICC(3,1) (explicit assumption);
human item means are *reference judgments*, not definitive gold labels.

## sentiment

- Human ordinal alpha: 0.8852966636333779
- LLM first-round ordinal alpha: 0.9621747842227792

| Model | Paired items | MAE vs human mean | Pearson r | ICC(3,1) |
|---|---:|---:|---:|---:|
| GPT-3.5 | 25 | 0.2848 | 0.9776 | 0.9837 |
| GPT-4 | 25 | 0.1988 | 0.9935 | 0.9692 |
| GPT-4o | 25 | 0.2121 | 0.9869 | 0.9757 |
| GPT-4o-mini | 25 | 0.2339 | 0.9884 | 0.9845 |
| Gemini | 25 | 0.2000 | 0.9947 | 0.9751 |
| Hard Prompt GPT-4o | 25 | 0.2606 | 0.9816 | 0.9908 |
| Lamma-3.1 | 25 | 0.2630 | 0.9840 | 1.0000 |
| Mixtral | 25 | 0.2473 | 0.9857 | 0.9955 |

## political_leaning

- Human ordinal alpha: 0.5695917939666912
- LLM first-round ordinal alpha: 0.8635734531529741

| Model | Paired items | MAE vs human mean | Pearson r | ICC(3,1) |
|---|---:|---:|---:|---:|
| GPT-3.5 | 25 | 0.4630 | 0.9629 | 0.9023 |
| GPT-4 | 25 | 0.6242 | 0.9603 | 0.9605 |
| GPT-4o | 25 | 0.6061 | 0.9698 | 0.9504 |
| GPT-4o-mini | 25 | 0.5236 | 0.9652 | 0.9664 |
| Gemini | 25 | 0.5600 | 0.8731 | -0.1078 |
| Hard Prompt GPT-4o | 25 | 0.5818 | 0.9682 | 0.9629 |
| Lamma-3.1 | 25 | 0.6703 | 0.9599 | 0.9924 |
| Mixtral | 25 | 0.7067 | 0.9411 | 0.9680 |

## emotional_intensity

- Human ordinal alpha: 0.6566613411952138
- LLM first-round ordinal alpha: 0.8817929154702259

| Model | Paired items | MAE vs human mean | Pearson r | ICC(3,1) |
|---|---:|---:|---:|---:|
| GPT-3.5 | 25 | 0.4958 | 0.9491 | 0.9304 |
| GPT-4 | 25 | 0.3285 | 0.9643 | 0.9471 |
| GPT-4o | 25 | 0.3745 | 0.9540 | 0.9499 |
| GPT-4o-mini | 25 | 0.3564 | 0.9580 | 0.9870 |
| Gemini | 25 | 0.4315 | 0.9583 | 0.9050 |
| Hard Prompt GPT-4o | 25 | 0.5030 | 0.9491 | 0.9384 |
| Lamma-3.1 | 25 | 0.2739 | 0.9745 | 0.9800 |
| Mixtral | 25 | 0.5261 | 0.9350 | 0.9687 |

## sarcasm

- Human ordinal alpha: 0.1324140462225334
- LLM first-round ordinal alpha: 0.04271599375818613

| Model | Paired items | MAE vs human mean | Pearson r | ICC(3,1) |
|---|---:|---:|---:|---:|
| GPT-3.5 | 25 | 0.5927 | 0.5228 | 0.6317 |
| GPT-4 | 25 | 0.6376 | 0.6471 | 0.1244 |
| GPT-4o | 25 | 0.3927 | 0.2589 | 0.4336 |
| GPT-4o-mini | 25 | 0.4824 | 0.5093 | 0.4825 |
| Gemini | 25 | 0.7248 | 0.0115 | -0.0208 |
| Hard Prompt GPT-4o | 25 | 0.4545 | 0.1595 | 0.1783 |
| Lamma-3.1 | 25 | 0.4279 | 0.0833 | 0.3827 |
| Mixtral | 25 | 0.4327 | 0.4307 | 0.5237 |

## Reproducibility / caveats

- The 2025 paper studies 100 texts, 33 humans, 8 LLM variants, 4 dimensions, 3 LLM time points.
- Paper-specific SPSS t-tests, ANOVAs and all 1000 simulations are not claimed to be reproduced by this package.
- Do not upload raw human annotation data, API keys, or OSF private material to GitHub.
