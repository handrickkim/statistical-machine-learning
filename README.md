# Statistical Analysis and Machine Learning

A portfolio index for undergraduate statistical analysis and machine learning coursework.

## Portfolio highlights
- Reconstructed AIC forward/backward/stepwise selection on Boston Housing (excluding `chas`): all three methods selected 10 predictors, adjusted R² = 0.7299.
- Reconstructed regression diagnostics, hypothesis tests, ANOVA, logistic regression and PCA on documented public datasets.
- Identified feature-selection leakage in archived Wine Quality analysis; the follow-up uses in-fold feature selection and training-only CV model choice. Reported test F1 = 0.799 and ROC-AUC = 0.781; the previously inspected split is reused, not a fresh independent evaluation.
- Documented data provenance with SHA-256 hashes and 23 unit/sanity tests (20 run without downloaded data; the 3 dataset sanity tests are skipped when `data/` is absent, as in CI). Original wine results were not reproduced; follow-up results are clearly separated from historical coursework.

## Project areas
- Regression modeling and AIC-based feature selection (forward, backward and stepwise).
- Hypothesis testing and chi-square independence tests.
- One-way ANOVA.
- Residual diagnostics and model evaluation.
- Multivariate analysis and dimensionality reduction (PCA).

## Tools
Python (NumPy, pandas, SciPy, scikit-learn, Matplotlib). The repository contains no R code: R appears only as the reference definition of `extractAIC` and as the source of the Boston (MASS) and airquality datasets.

## Status
This repository preserves original coursework notebooks and AI-assisted follow-up reconstructions. It is not independently published research.

## Original coursework (archived)

### Wine quality notebooks
- [Wine quality — logistic regression](notebooks/wine_quality_logistic_regression.ipynb)
- [Wine quality — model comparison](notebooks/wine_quality_model_comparison.ipynb)

Both are original coursework with outputs removed. Supply `wine_quality.csv` locally. The model comparison used correlations calculated before splitting and test F1 for model selection, so reported comparisons are exploratory. Not rerun for publication.

### Hypothesis testing
- [Original coursework](notebooks/hypothesis_testing_original.ipynb) — archived with a note about the two-sided variance-test critical value error.
- [Reconstructed statistical examples](statistical_examples.py) — corrected variance test and synthetic examples of Welch t-test, ANOVA and chi-square independence. Requires NumPy and SciPy. Not rerun for this upload.

## Reconstructed analyses (new, December 2026)
Original code for most topics below was not archived, so these are **reconstructions** on public datasets. They are not the original coursework results and make no claim to reproduce them. Code: [`analysis/`](analysis/), results: [`results/SUMMARY.md`](results/SUMMARY.md), tests: [`tests/`](tests/).

| Topic | Dataset (public, SHA-256 pinned) | What was run | Status |
|---|---|---|---|
| AIC forward/backward/both selection | Boston (MASS), `chas` excluded | `extractAIC` formula as defined in R, re-implemented with own NumPy OLS (no R code is run) | Ran; all three directions select the same 10 variables |
| Regression and residual diagnostics | airquality, complete cases n = 111 | OLS, Shapiro-Wilk, Breusch-Pagan, Durbin-Watson, VIF, Cook's distance; log(Ozone) variant added | Ran |
| Chi-square independence | Titanic (seaborn) | survived vs sex, vs class | Ran; association only |
| Independent-samples t-test | Penguins (seaborn) | Welch test, male vs female body mass per species (hypothesis chosen by me) | Ran |
| One-way ANOVA | Diamonds (seaborn) | price and log(price) by cut, Tukey HSD, Kruskal-Wallis | Ran; assumptions violated on raw scale, confounding by carat not controlled |
| Logistic regression | Wine Quality (public mirror, red + white = 6,497 rows) | archived protocol (A) vs in-fold-selection `Pipeline` + CV-only model choice (C) | Ran; **archived numbers not reproduced** (see results) |
| PCA | Penguins | SVD on standardized variables | Ran |

Run: `pip install -r requirements.txt`, then `python -m analysis.run_all` (downloads the public datasets from GitHub raw URLs into `data/`, which is git-ignored) and `python -m unittest discover -s tests`.

Verification: 23 unit/sanity tests compare the code with independent computations (scikit-learn, SciPy, brute-force leave-one-out Cook's distance, hand-computed chi-square/ANOVA) and with planted synthetic effects. The 3 dataset sanity tests are skipped when `data/` is absent, so 20 of the 23 tests run in CI. Test results do not validate any substantive conclusion.

Known limitations: single train/test splits; no multiple-testing correction beyond the stated Bonferroni threshold for the three penguin tests; the Boston `black` variable is ethically problematic and is not interpreted; the Wine Quality mirror is not the file used in the original coursework.


## Wine Quality: evaluation protocols (reconstructed, re-run)
- **A. Archived protocol** — correlations from all rows; model picked by test F1.
- **B. Interim correction** — correlations from training rows, then CV (selection still saw validation folds).
- **C. Improved protocol (new)** — selection, scaling and logistic regression in one scikit-learn `Pipeline` (`TopKCorrelated`), so selection is re-fitted inside each CV fold; the model is chosen by training-set CV F1 only and **only that model** is scored on the test set (chosen: top-4 correlated; test F1 0.799, AUC 0.781; see `results/SUMMARY.md` and `results/wine_cv_pipeline_protocol.png`).
Selection was identical in all 5 folds here, so C's CV scores equal B's; the value of C is procedural correctness, demonstrated on synthetic noise in `tests/test_analysis.py`. Differences among candidates are below the fold-to-fold sd.
