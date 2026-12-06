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
