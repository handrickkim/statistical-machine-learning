# Statistical Analysis and Machine Learning

A portfolio index for undergraduate statistical analysis and machine learning coursework.

## Project areas
- Regression modeling and AIC-based feature selection (forward, backward and stepwise).
- Hypothesis testing and chi-square independence tests.
- One-way ANOVA.
- Residual diagnostics and model evaluation.
- Multivariate analysis and dimensionality reduction (PCA).

## Tools
Python, R, statistical modeling and data visualization.

## Status
This is an overview of coursework, not a claim of independently published research. Selected original notebooks are linked below; remaining coursework is not yet archived.

## Archived notebooks
- [Wine quality — logistic regression](notebooks/wine_quality_logistic_regression.ipynb)
- [Wine quality — model comparison](notebooks/wine_quality_model_comparison.ipynb)

Both are original coursework with outputs removed. Supply `wine_quality.csv` locally. The model comparison used correlations calculated before splitting and test F1 for model selection, so reported comparisons are exploratory. Not rerun for publication.

## Hypothesis testing
- [Original coursework](notebooks/hypothesis_testing_original.ipynb) — archived with a note about the two-sided variance-test critical value error.
- [Reconstructed statistical examples](statistical_examples.py) — corrected variance test and synthetic examples of Welch t-test, ANOVA and chi-square independence. Requires NumPy and SciPy. Not rerun for this upload.

## Reconstructed analyses (new, December 2026)
Original code for most topics below was not archived, so these are **reconstructions** on public datasets. They are not the original coursework results and make no claim to reproduce them. Code: [`analysis/`](analysis/), results: [`results/SUMMARY.md`](results/SUMMARY.md), tests: [`tests/`](tests/).

| Topic | Dataset (public, SHA-256 pinned) | What was run | Status |
|---|---|---|---|
| AIC forward/backward/both selection | Boston (MASS), `chas` excluded | R-style `extractAIC`, own NumPy OLS | Ran; all three directions select the same 10 variables |
| Regression and residual diagnostics | airquality, complete cases n = 111 | OLS, Shapiro-Wilk, Breusch-Pagan, Durbin-Watson, VIF, Cook's distance; log(Ozone) variant added | Ran |
| Chi-square independence | Titanic (seaborn) | survived vs sex, vs class | Ran; association only |
| Independent-samples t-test | Penguins (seaborn) | Welch test, male vs female body mass per species (hypothesis chosen by me) | Ran |
| One-way ANOVA | Diamonds (seaborn) | price and log(price) by cut, Tukey HSD, Kruskal-Wallis | Ran; assumptions violated on raw scale, confounding by carat not controlled |
| Logistic regression | Wine Quality (public mirror, red + white = 6,497 rows) | archived protocol plus a leakage-aware comparison | Ran; **archived numbers not reproduced** (see results) |
| PCA | Penguins | SVD on standardized variables | Ran |

Run: `pip install -r requirements.txt`, then `python -m analysis.run_all` (downloads the public datasets from GitHub raw URLs into `data/`, which is git-ignored) and `python -m unittest discover -s tests`.

Verification: 17 unit/sanity tests compare the code with independent computations (scikit-learn, SciPy, brute-force leave-one-out Cook's distance, hand-computed chi-square/ANOVA) and with planted synthetic effects. The dataset sanity tests are skipped when `data/` is absent. Test results do not validate any substantive conclusion.

Known limitations: single train/test splits; no multiple-testing correction beyond the stated Bonferroni threshold for the three penguin tests; the Boston `black` variable is ethically problematic and is not interpreted; the Wine Quality mirror is not the file used in the original coursework.

