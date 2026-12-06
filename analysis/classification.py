"""Wine-quality logistic regression: original protocol vs a leakage-aware protocol."""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def prepare(df):
    d = df.copy()
    d["quality_binary"] = (d["quality"] >= 6).astype(int)
    X = d.drop(columns=["type", "quality", "quality_binary"])
    return X, d["quality_binary"]


def irls(Xc, y, iters=100, tol=1e-10):
    """Unpenalized logistic regression by Newton-Raphson (IRLS); Xc includes the intercept column."""
    y = np.asarray(y, float)
    beta = np.zeros(Xc.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-Xc @ beta))
        grad = Xc.T @ (y - p)
        hess = Xc.T @ (Xc * (p * (1 - p))[:, None])
        try:
            step = np.linalg.solve(hess, grad)
        except np.linalg.LinAlgError as exc:
            raise RuntimeError("IRLS failed: singular information matrix (collinearity or separation)") from exc
        beta = beta + step
        if np.max(np.abs(step)) < tol:
            break
    else:
        raise RuntimeError("IRLS did not converge (possible separation)")
    return beta


def logit_wald(X, y):
    """Unpenalized logistic regression with Wald z-tests (X standardized by the caller)."""
    Xc = np.column_stack([np.ones(len(X)), np.asarray(X, float)])
    beta = irls(Xc, y)
    p = 1 / (1 + np.exp(-Xc @ beta))
    se = np.sqrt(np.diag(np.linalg.inv(Xc.T @ (Xc * (p * (1 - p))[:, None]))))
    z = beta / se
    names = ["const"] + list(X.columns)
    return pd.DataFrame({"coef": beta, "odds_ratio": np.exp(beta), "se": se, "z": z,
                         "p": 2 * stats.norm.sf(np.abs(z))}, index=names)


def metrics(y, pred, prob):
    return dict(accuracy=accuracy_score(y, pred), precision=precision_score(y, pred),
                recall=recall_score(y, pred), f1=f1_score(y, pred), auc=roc_auc_score(y, prob),
                tn_fp_fn_tp=confusion_matrix(y, pred).ravel().tolist())


def original_logit(df):
    """Mirrors wine_quality_logistic_regression.ipynb: 7:3 split (random_state=42), z-score, 0.5 cut."""
    X, y = prepare(df)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=42)
    sc = StandardScaler().fit(Xtr)
    Xtr_s = pd.DataFrame(sc.transform(Xtr), columns=X.columns, index=Xtr.index)
    Xte_s = pd.DataFrame(sc.transform(Xte), columns=X.columns, index=Xte.index)
    table = logit_wald(Xtr_s, ytr)
    prob = 1 / (1 + np.exp(-(np.column_stack([np.ones(len(Xte_s)), Xte_s.to_numpy()]) @ table["coef"].to_numpy())))
    return table, metrics(yte, (prob >= .5).astype(int), prob), len(Xtr), len(Xte)


def _pipe():
    return Pipeline([("s", StandardScaler()), ("l", LogisticRegression(max_iter=5000, solver="liblinear"))])


def compare_protocols(df, seed=42):
    """Four feature sets as in the archived comparison notebook, under two protocols.

    original: correlations from ALL rows, final model chosen by TEST F1 (as archived).
    corrected: correlations from TRAIN rows only, model chosen by 5-fold CV F1 on train,
               test set scored once for the chosen model.
    """
    X, y = prepare(df)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=seed, stratify=y)
    interp = ["alcohol", "volatile_acidity", "density", "sulphates"]

    def sets(corr_frame_X, corr_frame_y):
        c = corr_frame_X.apply(lambda col: np.corrcoef(col, corr_frame_y)[0, 1]).abs().sort_values(ascending=False)
        return {"all variables": list(X.columns), "top-6 correlated": c.head(6).index.tolist(),
                "top-4 correlated": c.head(4).index.tolist(), "interpretation set": interp}

    def run(feature_sets, select_by):
        rows = []
        for name, cols in feature_sets.items():
            m = _pipe().fit(Xtr[cols], ytr)
            prob = m.predict_proba(Xte[cols])[:, 1]
            cv = cross_val_score(_pipe(), Xtr[cols], ytr, scoring="f1",
                                 cv=StratifiedKFold(5, shuffle=True, random_state=seed)).mean()
            r = metrics(yte, m.predict(Xte[cols]), prob)
            rows.append(dict(model=name, n_vars=len(cols), cv_f1_train=cv, test_f1=r["f1"],
                             test_auc=r["auc"], test_acc=r["accuracy"]))
        t = pd.DataFrame(rows)
        t["chosen"] = t[select_by] == t[select_by].max()
        return t

    orig = run(sets(X, y), "test_f1")
    corr = run(sets(Xtr, ytr), "cv_f1_train")
    return orig, corr
