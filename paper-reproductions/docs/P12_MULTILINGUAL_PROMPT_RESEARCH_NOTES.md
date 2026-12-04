# P12 — Multilingual Prompt Fine-Tuning (UMSAB)

## Reference
Faizad Ullah et al., **Prompt-based fine-tuning with multilingual transformers for language-independent sentiment analysis**, *Scientific Reports* 15, 20834 (2025). DOI: https://doi.org/10.1038/s41598-025-03559-7

## Data provenance
UMSAB / Cardiff NLP XLM-T: https://github.com/cardiffnlp/xlm-t ; alternative hosting: https://huggingface.co/datasets/cardiffnlp/tweet_sentiment_multilingual

There are 8 languages: Arabic, English, French, German, Hindi, Italian, Portuguese and Spanish. Original released splits in the Hugging Face card are 1,838 train, 323 validation and 869 test items **per language** (3,030 each). The paper states somewhat different tweet totals; report the downloaded split counts and hashes instead of assuming they match its descriptive counts. Labels are 0=negative, 1=neutral, 2=positive.

## Scope and scientific caveats

This is an **independent exploratory implementation of the paper's approach**, not a verified identical replication of its unpublished training code. To compare with exact paper results, reproduce its hyperparameters, prompt wording, tokenizer/verbalizer choices, sample construction, held-out-language protocol and metrics from the full paper. Do not claim that one-seed outcomes demonstrate superiority.

We implement 3 consistently seeded methods on the same 32-examples-per-class English train subset:
- `standard`: multilingual LM + sequence classification head; ordinary tweet inputs.
- `prefix`: same architecture and training examples, but text contains an English instructional prefix (a discrete prefix prompt, NOT prefix-tuning of learned vectors).
- `cloze`: masked LM and a single mask token, scored against an English single-token sentiment verbalizer. This is discriminative masked-token training and not free-form text generation.

Language-generalization protocol: train on **English only**, pick checkpoints with English validation Macro-F1, then test on each language **once** after checkpoint selection. Strictly keep other language train/validation/test outside model fitting/selection. English test is in-language; the other seven tests are cross-language.

Tracked metrics: per-language accuracy, Macro-F1 and per-class F1. Record per-file data SHA-256, precise train sample count, RNG seed, model name, selected epochs, and model configuration. **Macro-F1 is the primary metric** (see Cardiff benchmark). Report language-average Macro-F1 separately; do not claim equal sample sizes imply statistical significance.

## Run from `Sentiment-Research-Lab\paper-reproductions` (PowerShell)

```powershell
& ..\.venv\Scripts\python.exe .\scripts\p12_run.py --mode check
& ..\.venv\Scripts\python.exe .\scripts\p12_run.py --mode prepare
& ..\.venv\Scripts\python.exe .\scripts\p12_run.py --mode train --model xlm-roberta-base --source english --methods standard,prefix,cloze --k-per-class 32 --epochs 3 --batch-size 4 --gradient-accumulation 4 --seed 42
```

`prepare` downloads 8 × 3 JSONL benchmark files from the hosted original corpus. Network is required. `train` downloads model weights via Hugging Face if not already cached. Package uses existing venv; requires `pytest`, `torch`, `transformers`. No external original data or weights are included in this archive.

## Publishing discipline

- Commit only P12 source, tests, docs, and generated `results/p12_multilingual_prompt/*_metrics.json` and `*_report.md` after inspecting them.
- Do **not** stage `data/`, `runs/`, checkpoints, models, caches, datasets, or unrelated untracked files.
- Branch: `feature/sentiment-paper-reproductions`; do not modify any P1–P11 files.
- For doctoral-grade validation next: 5 seeds, more source languages, language-pair matrix, 8/16/32/64 samples per class, translated verbalizers, mBERT vs XLM-R, language-balanced macro-F1 and confidence intervals.

## Limitations

No numerical results are provided or invented. `--mode check` performs unit tests only, not benchmark training. The use of English-only verbalizers introduces a cross-lingual prior. Dataset redistribution may be restricted by originating corpora and social-platform terms.
