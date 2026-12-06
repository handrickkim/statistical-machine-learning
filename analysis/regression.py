"""OLS, AIC-based stepwise selection and residual diagnostics (NumPy/SciPy only)."""
import numpy as np
import pandas as pd
from scipy import stats


def design(df, cols):
    return np.column_stack([np.ones(len(df))] + [df[c].to_numpy(float) for c in cols])


def ols(y, X):
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    n, p = X.shape
    rss = float(resid @ resid)
    tss = float(((y - y.mean()) ** 2).sum())
    s2 = rss / (n - p)
    cov = s2 * np.linalg.inv(X.T @ X)
    se = np.sqrt(np.diag(cov))
    t = beta / se
    return dict(beta=beta, resid=resid, fitted=X @ beta, n=n, p=p, rss=rss, s2=s2, se=se, t=t,
                pval=2 * stats.t.sf(np.abs(t), n - p), r2=1 - rss / tss,
                adj_r2=1 - (rss / (n - p)) / (tss / (n - 1)))


def aic_r(y, X):
    """R's extractAIC for lm: n*log(RSS/n) + 2*edf (edf counts the intercept)."""
    n, p = X.shape
    fit = ols(y, X)
    return n * np.log(fit["rss"] / n) + 2 * p


def stepwise(df, response, candidates, direction):
    """direction: 'forward' (from null), 'backward' (from full), 'both' (from null)."""
    y = df[response].to_numpy(float)
    current = list(candidates) if direction == "backward" else []
    best = aic_r(y, design(df, current))
    path = [("start", None, round(best, 3))]
    while True:
        moves = []
        if direction in ("forward", "both"):
            moves += [("add", c, current + [c]) for c in candidates if c not in current]
        if direction in ("backward", "both"):
            moves += [("drop", c, [v for v in current if v != c]) for c in current]
        if not moves:
            break
        scored = [(aic_r(y, design(df, m[2])), m) for m in moves]
        aic, move = min(scored, key=lambda t: t[0])
        if aic >= best - 1e-9:
            break
        best, current = aic, move[2]
        path.append((move[0], move[1], round(aic, 3)))
    return current, best, path


def vif(df, cols):
    out = {}
    for c in cols:
        others = [k for k in cols if k != c]
        fit = ols(df[c].to_numpy(float), design(df, others))
        out[c] = 1 / (1 - fit["r2"])
    return pd.Series(out)


def diagnostics(y, X):
    fit = ols(y, X)
    e, n, p = fit["resid"], fit["n"], fit["p"]
    sw = stats.shapiro(e)
    # Koenker (studentized) Breusch-Pagan: n * R^2 of e^2 on the regressors
    aux = ols(e ** 2, X)
    bp_lm = n * aux["r2"]
    bp_p = stats.chi2.sf(bp_lm, p - 1)
    dw = float(np.sum(np.diff(e) ** 2) / np.sum(e ** 2))
    h = np.einsum("ij,ji->i", X, np.linalg.solve(X.T @ X, X.T))
    cooks = (e ** 2 / (p * fit["s2"])) * h / (1 - h) ** 2
    return dict(shapiro_W=float(sw.statistic), shapiro_p=float(sw.pvalue), bp_lm=float(bp_lm),
                bp_p=float(bp_p), durbin_watson=dw, leverage=h, cooks=cooks,
                n_cooks_gt_4n=int((cooks > 4 / n).sum()), max_cooks=float(cooks.max()))


def diagnostic_plot(fit, diag, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    e, f = fit["resid"], fit["fitted"]
    std = e / np.sqrt(fit["s2"] * (1 - diag["leverage"]))
    fig, ax = plt.subplots(2, 2, figsize=(9, 7))
    ax[0, 0].scatter(f, e, s=12); ax[0, 0].axhline(0, c="k", lw=.8)
    ax[0, 0].set(title="Residuals vs fitted", xlabel="Fitted", ylabel="Residual")
    stats.probplot(std, plot=ax[0, 1]); ax[0, 1].set_title("Normal Q-Q (standardized)")
    ax[1, 0].scatter(f, np.sqrt(np.abs(std)), s=12)
    ax[1, 0].set(title="Scale-location", xlabel="Fitted", ylabel="sqrt|std. residual|")
    ax[1, 1].stem(diag["cooks"], markerfmt=" "); ax[1, 1].axhline(4 / fit["n"], c="r", lw=.8, ls="--")
    ax[1, 1].set(title="Cook's distance (dashed: 4/n)", xlabel="Observation")
    fig.suptitle(title); fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def boston_stepwise(df, exclude=("chas",)):
    cands = [c for c in df.columns if c not in ("medv", *exclude)]
    rows = []
    for d in ("forward", "backward", "both"):
        sel, aic, path = stepwise(df, "medv", cands, d)
        fit = ols(df["medv"].to_numpy(float), design(df, sel))
        rows.append(dict(direction=d, n_vars=len(sel), aic=round(aic, 3), adj_r2=round(fit["adj_r2"], 4),
                         selected=", ".join(sorted(sel)), dropped=", ".join(sorted(set(cands) - set(sel))) or "-",
                         steps=len(path) - 1))
    return pd.DataFrame(rows), cands
