# P14 – Bojić et al. (2025): LLMs vs Human Annotators

**Primary article:** https://doi.org/10.1038/s41598-025-96508-3

**Author GitHub repository:** https://github.com/zagovora/LLM-Laten-Content-Analysis

**Author OSF dataset, instructions and prompts:** https://osf.io/a43pj/?view_only=829339c653774ebb86123ca99b6551f5

## Study and reproducibility constraints

The study compares 33 human annotators, eight variants of LLMs, and 100 curated English texts over four dimensions (25 texts per dimension): sentiment, political leaning, emotional intensity, and sarcasm. Values use a **1–5 Likert scale**. LLM ratings were gathered on three dates; authors report 3,300 human and 19,200 LLM annotations. See paper's Methods and associated official sources for study details.

This independent package **does not train a neural network**. Consequently there is **no 5-epoch parameter** for P14, unlike P01–P13. It implements an inspect-first pipeline for real author data, and metrics requiring *real*, normalized annotations. Its unit-test fixtures are synthetic and are never submitted as study results.

## Files and setup

Only four files from this package enter the project:

- `paper-reproductions/docs/P14_BOJIC_RESEARCH_NOTES.md`
- `paper-reproductions/scripts/p14_run.py`
- `paper-reproductions/src/paperlab/p14_bojic.py`
- `paper-reproductions/tests/test_p14_bojic.py`

`python scripts/p14_run.py --mode check` executes tests without downloading any files. `--mode prepare` audits actual sources placed at `data/raw/p14_bojic` (file names, sizes, SHA256, CSV header only), and saves `results/p14_bojic/p14_source_inventory.json`. It **does not pretend the author's raw tables share a known schema**.

Suggested approach (from the repository's root):

```powershell
cd "C:\Users\Mr.Mirzaie\source\repos\Sentiment-Research-Lab\paper-reproductions"
& ..\.venv\Scripts\python.exe .\scripts\p14_run.py --mode check

New-Item -ItemType Directory -Force -Path .\data\raw\p14_bojic | Out-Null
# Get actual data from authors' GitHub / OSF, preserving source files and licensing.
git clone --depth 1 https://github.com/zagovora/LLM-Laten-Content-Analysis.git .\data\raw\p14_bojic\authors_repo

& ..\.venv\Scripts\python.exe .\scripts\p14_run.py --mode prepare
```

If OSF files are required in addition to the repository, download into `data/raw/p14_bojic/osf/` manually and rerun `--mode prepare`. No private credentials or APIs required for the analysis.

## Canonical CSV for analysis

The script deliberately **does not auto-guess source-column mappings** from the author's raw data, because such guessing can cause silent scientific errors. The normalized input is:

`paper-reproductions/data/processed/p14_bojic/annotations.csv`

Column order: `item_id,annotator_id,source,model,dimension,round,score`

- `item_id`: exact identifier of the same statement across human and model sources. Use unique IDs across the 100 statements.
- `annotator_id`: unique human rater, or stable LLM variant identity. Do **not** embed repeated time points in separate model names.
- `source`: `human` or `llm`.
- `model`: `human` for humans; model/variant label for LLMs (include `GPT-4o-hard-prompt` as separate variant where applicable).
- `dimension`: exactly `sentiment`, `political_leaning`, `emotional_intensity`, `sarcasm`.
- `round`: `1` for human annotation; `1`, `2`, `3` for repeated LLM observations.
- `score`: integer 1–5; no recoding without confirming directions from grading form.

**Do not infer any of these fields from filename names without inspecting the author's source tables.** The author data may be organised in wide files, `.sav` files, or spreadsheets. Inspect audit first, then perform an explicitly documented schema transformation. For transparent comparisons, never pretend a human mean is a true gold standard.

Then:

```powershell
& ..\.venv\Scripts\python.exe .\scripts\p14_run.py --mode analyze
```

Outputs: `results/p14_bojic/p14_bojic_real_annotations_seed42_metrics.json` and `.md` (the seed is only a naming convention for future stochastic extensions: this base analysis itself is deterministic).

## Metrics implemented vs not implemented

Implemented in pure Python:

- Per-dimension **Krippendorff's ordinal alpha** for humans and first-round LLMs; missing ratings allowed.
- LLM model vs human per-item means: mean absolute deviation, Pearson correlation, number of paired items.
- For model output over repeated rounds: **ICC(3,1), two-way mixed consistency, single rating** *assumption* using complete panels; result may be undefined. The article does not fully specify the ICC variant in its text. Do not confuse this choice with an exact reproduction of the authors' ICC.
- SHA256 and count audit for lineage and data integrity.

Not claimed: the paper's 1,000 random-subset simulations, SPSS exact ANOVA/t-tests, Bonferroni post-hocs, original ICC settings, and the original annotations if absent. Their analysis scripts should be inspected and compared before a final dissertation reproduction claim.

## Git discipline

Only commit reviewed code/docs, test results if relevant, sanitized audit summary and verified metrics/reports. **Never commit raw survey data, private human annotations, downloaded source packages, API keys, caches, or model weights.** A Git Push is *not* automatically performed.
