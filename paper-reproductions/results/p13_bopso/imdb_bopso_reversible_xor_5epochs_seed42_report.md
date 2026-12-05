# P13 BOPSO independent reproduction: imdb

**Paper:** https://doi.org/10.1038/s41598-025-22894-3

**Status:** independent approximation, not paper-exact; original nine datasets and Boolean control conversion not verified.

**BOPSO:** 30/100 paper defaults (actual run 30/100); update=reversible_xor; seed=42; ANN epochs=5.

| Classifier | Validation-chosen feature filter | Features | Test accuracy | Test Macro-F1 | Baseline Macro-F1 |
|---|---|---:|---:|---:|---:|
| nb | information_gain | 942 | 0.8217 | 0.8216 | 0.8198 |
| svm | information_gain | 942 | 0.8267 | 0.8266 | 0.8283 |
| ann | information_gain | 942 | 0.8200 | 0.8198 | 0.8416 |

**Leakage prevention:** training-only vectorization and filters; validation-only method choice; held-out test.

**Limitations:** one seed, possibly substitute IMDB data, optimizer convergence ambiguity (OR is monotone), non-paper ANN hyperparameters. Do not claim reproduction of paper's reported accuracy.
