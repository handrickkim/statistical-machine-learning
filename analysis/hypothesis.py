"""Chi-square independence, Welch t-test and one-way ANOVA with assumption checks."""
import numpy as np
import pandas as pd
from scipy import stats


def chi_square_independence(table):
    table = np.asarray(table, float)
    chi2, p, dof, expected = stats.chi2_contingency(table, correction=False)
    n = table.sum()
    v = np.sqrt(chi2 / (n * (min(table.shape) - 1)))
    return dict(chi2=float(chi2), p=float(p), dof=int(dof), cramers_v=float(v),
                min_expected=float(expected.min()), n=int(n))


def welch_t(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    res = stats.ttest_ind(a, b, equal_var=False)
    ci = res.confidence_interval(0.95)
    sp = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    return dict(t=float(res.statistic), p=float(res.pvalue), df=float(res.df),
                mean_diff=float(a.mean() - b.mean()), ci_low=float(ci.low), ci_high=float(ci.high),
                cohens_d=float((a.mean() - b.mean()) / sp), n_a=len(a), n_b=len(b),
                levene_p=float(stats.levene(a, b).pvalue),
                shapiro_p_a=float(stats.shapiro(a).pvalue), shapiro_p_b=float(stats.shapiro(b).pvalue))


def one_way_anova(groups):
    groups = [np.asarray(g, float) for g in groups]
    f = stats.f_oneway(*groups)
    allv = np.concatenate(groups)
    ss_between = sum(len(g) * (g.mean() - allv.mean()) ** 2 for g in groups)
    ss_total = ((allv - allv.mean()) ** 2).sum()
    return dict(F=float(f.statistic), p=float(f.pvalue), df_between=len(groups) - 1,
                df_within=len(allv) - len(groups), eta_squared=float(ss_between / ss_total),
                levene_p=float(stats.levene(*groups).pvalue),
                kruskal_H=float(stats.kruskal(*groups).statistic),
                kruskal_p=float(stats.kruskal(*groups).pvalue))


def titanic_results(df):
    out = {}
    for var in ("sex", "pclass"):
        t = pd.crosstab(df[var], df["survived"])
        out[var] = (t, chi_square_independence(t.to_numpy()))
    return out


def penguin_results(df):
    d = df.dropna(subset=["sex", "body_mass_g"])
    d = d[d["sex"].isin(["MALE", "FEMALE"])]
    rows = []
    for sp, g in d.groupby("species"):
        r = welch_t(g.loc[g.sex == "MALE", "body_mass_g"], g.loc[g.sex == "FEMALE", "body_mass_g"])
        rows.append(dict(species=sp, **r))
    return pd.DataFrame(rows)


def diamond_results(df):
    order = ["Fair", "Good", "Very Good", "Premium", "Ideal"]
    raw = [df.loc[df.cut == c, "price"] for c in order]
    logp = [np.log(g) for g in raw]
    means = pd.DataFrame({"n": [len(g) for g in raw], "mean_price": [g.mean() for g in raw],
                          "mean_log_price": [g.mean() for g in logp]}, index=order)
    tuk = stats.tukey_hsd(*logp)
    pairs = [(order[i], order[j], float(tuk.statistic[i, j]), float(tuk.pvalue[i, j]))
             for i in range(len(order)) for j in range(i + 1, len(order))]
    return means, one_way_anova(raw), one_way_anova(logp), pd.DataFrame(
        pairs, columns=["group_a", "group_b", "mean_diff_log_price", "tukey_p"])
