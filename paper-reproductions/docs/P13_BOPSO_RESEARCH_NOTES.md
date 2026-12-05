# P13 – BOPSO for sentiment feature selection

**Reference:** Harish Dutt Sharma, Raja Rao Budaraju, Neeraj Kumar, Vijay Kumar, Nemi Chandra Rathore, Gaddam Ravindra Babu, Arvind Dhaka. “Sentiment classification via improved feature selection using Boolean operator-based particle swarm optimization,” *Scientific Reports* **15**, article 38923 (2025). DOI: https://doi.org/10.1038/s41598-025-22894-3. Published 6 Nov 2025.

## What is actually in the paper

- A Boolean-operator PSO for feature selection: adder = OR, subtractor = AND NOT, EXOR = XOR. Eq. (8) is Boolean velocity; Eq. (9) is position OR velocity.
- Swarm = **30** particles, **100** iterations; w = **0.729**, c1 = c2 = **1.494**; uniform random coefficients.
- Feature scoring by Chi-Square, Correlation, Gain Ratio, Information Gain, Symmetrical Uncertainty.
- Classifiers: Naive Bayes, SVM, ANN. Original pipeline: WEKA/StringToWordVector + unigram TF-IDF.
- 9 domain datasets: Camera (98 rows / 1,457 features), Camp (804 / 1,810), Doctor (1,478 / 1,811), Drug (802 / 1,312), Laptop (176 / 1,840), Lawyer (220 / 2,123), Music (582 / 1,441), Radio (1,004 / 1,758), TV (470 / 2,423). Original *raw files and exact split configuration not included* in this ZIP and not provided by the article PDF.

## What this independent implementation does — and does NOT claim

**This is a transparent research approximation**, NOT an exact result reproduction or the authors' code. It implements the Boolean operations, default PSO hyperparameters, five filter measures, three classifiers and train-only TF-IDF. It uses a held-out validation set to select a feature-filter method per classifier and evaluates the independent held-out test only after method selection.

Important deviations/ambiguities:

1. The authors do not fully specify how real-valued w, c1, c2, r1 and r2 become Boolean operands in Eq. (8). We declare the convention **Bernoulli gate with probability `clip(coefficient * U[0,1], 0, 1)`**, reproducible via seed. This is **our operational interpretation**, not a confirmed equation from the authors.
2. Eq. (9) says `position = position OR velocity`. That means a 1 can never revert to 0 during an individual's trajectory. We retain this as `--update paper_or`; `--update reversible_xor` is an **experimental extension** for an ablation, not paper's method. This potential flaw is an important methodological observation for a thesis.
3. The paper does not explicitly provide an implementable complete subset fitness function/weight. We use `alpha * (1 - normalized summed filter importance) + (1-alpha) * fraction of features kept`, default alpha=.85. **This is a declared assumption**, not a parameter supplied by the paper.
4. Article used WEKA filters. For IG, SU and gain ratio, this pipeline bins TF-IDF to **term present vs absent** and calculates mutual information based on this discretization; it is not guaranteed numerically identical to WEKA.
5. We implement ANN as a small PyTorch MLP, optimized with AdamW, training for **5 epochs** by our project's convention. Number of ANN epochs/architecture is NOT established as 5 by the paper. NB and SVM have no concept of these neural-network epochs.
6. The sample `--dataset imdb` uses publicly available IMDB sentiment data via `stanfordnlp/imdb` from Hugging Face. **IMDB is not any of the nine datasets in the BOPSO paper**. The sample is a valid functional experiment / transfer baseline only. A faithful nine-dataset comparison requires those original datasets and labels.
7. Original experiment compares DE/GWO/ABC/CS and ANOVA over nine datasets; **those optimizers and ANOVA are not implemented** in this initial P13 package. Do not claim the article's accuracy or p-value is reproduced.
8. Given small original datasets, repeated stratified folds and multi-seed evaluation are necessary before research claims. Single seed 42 is the local functional run.

## Workflow

Save the ZIP in Downloads, extract to the *repository root* (AddOnly; do not overwrite previous papers). Commands from `paper-reproductions`:

```powershell
& ..\.venv\Scripts\python.exe .\scripts\p13_run.py --mode check
& ..\.venv\Scripts\python.exe .\scripts\p13_run.py --mode prepare --dataset imdb --max-train 1800 --max-test 600 --seed 42
& ..\.venv\Scripts\python.exe .\scripts\p13_run.py --mode train --dataset imdb --swarm-size 30 --iterations 100 --epochs 5 --seed 42 --update paper_or
```

To use the article's **real domain dataset** (when the source CSV is available), prepare a CSV file with `text,label` columns (binary sentiment). Set `--dataset local --dataset-tag laptop --input-csv "C:\path\to\Laptop.csv"` on `--mode prepare`; train with `--dataset local --dataset-tag laptop`. Use a different tag for each of the nine domains; its results and prepared splits are saved separately. You can instead provide actual train/valid/test CSVs with `--train-csv`, `--valid-csv`, `--test-csv`, ensuring the data partition is the intended article split.

No downloads of article PDFs, source datasets, images, trained weights or other paper projects are included. The scripts **do not run Git** and **do not push**.

## Reporting checklist for thesis

For each dataset: provenance/sha256, label distribution, split structure, vocabulary size, filter and optimizer configs, selected feature count/reduction %, val-selected method, test precision/recall/F1/accuracy, class imbalance, convergence traces, no-test-leakage audit, multi-seed variance, results vs ANN/NB/SVM without selection, and explicit deviations from published method. Do not compare IMDB scores directly with the paper's domain benchmark values.
