"""Reconstructed coursework examples, not the historical notebook.
Run: python statistical_examples.py
Uses small built-in synthetic examples to verify statistical procedures.
"""
import numpy as np
from scipy import stats

def variance_test(sample_variance, n, null_variance, alpha=.05):
    if n < 2 or sample_variance < 0 or null_variance <= 0 or not 0 < alpha < 1:
        raise ValueError("Invalid variance-test inputs")
    statistic = (n-1)*sample_variance/null_variance
    lower, upper = stats.chi2.ppf([alpha/2, 1-alpha/2], n-1)
    p = min(1., 2*min(stats.chi2.cdf(statistic,n-1), stats.chi2.sf(statistic,n-1)))
    return statistic, p, (lower,upper), p < alpha

def main():
    # Historical exercise inputs; corrected two-sided critical values.
    print("Variance test:", variance_test(3.84, 50, 6.25))
    # Synthetic demonstrations, not recovered historical datasets/results.
    a, b = [4,5,6,7,8], [6,7,8,9,10]
    print("Welch t-test:", stats.ttest_ind(a,b,equal_var=False))
    print("ANOVA:", stats.f_oneway(a,b,[8,9,10,11,12]))
    print("Chi-square independence:", stats.chi2_contingency(np.array([[20,10],[12,18]]), correction=False))
    stat,p,(lo,hi),reject = variance_test(3.84,50,6.25)
    assert reject == (stat < lo or stat > hi)

if __name__ == "__main__":
    main()
