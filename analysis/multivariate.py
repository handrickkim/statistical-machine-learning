"""PCA via SVD on standardized variables."""
import numpy as np
import pandas as pd


def pca(df, cols):
    X = df[cols].to_numpy(float)
    Z = (X - X.mean(0)) / X.std(0, ddof=1)
    U, S, Vt = np.linalg.svd(Z, full_matrices=False)
    eig = S ** 2 / (len(Z) - 1)
    for k in range(Vt.shape[0]):  # deterministic sign: largest-magnitude loading positive
        if Vt[k, np.argmax(np.abs(Vt[k]))] < 0:
            Vt[k] *= -1
            U[:, k] *= -1
    scores = Z @ Vt.T
    load = pd.DataFrame(Vt.T, index=cols, columns=[f"PC{i+1}" for i in range(len(cols))])
    ev = pd.DataFrame({"eigenvalue": eig, "explained": eig / eig.sum(), "cumulative": np.cumsum(eig) / eig.sum()},
                      index=load.columns)
    return ev, load, scores


def penguin_pca(df):
    cols = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]
    d = df.dropna(subset=cols + ["species"]).reset_index(drop=True)
    ev, load, scores = pca(d, cols)
    return d, ev, load, scores
