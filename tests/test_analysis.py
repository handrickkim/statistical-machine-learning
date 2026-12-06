"""Verification of the reconstructed analysis code.

Unit tests use synthetic data and independent computations (brute force, scikit-learn, SciPy).
Dataset tests run only when data/ has been fetched (python -m analysis.run_all) and are skipped otherwise.
Run from the repository root: python -m unittest discover -s tests
"""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression, LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import classification as clf, hypothesis as hyp, multivariate as mv, regression as reg  # noqa: E402
from analysis.common import available, load, load_wine  # noqa: E402
import statistical_examples as ex  # noqa: E402


def synth(n=300, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(rng.normal(size=(n, 5)), columns=[f"x{i}" for i in range(5)])
    df["y"] = 2 + 3 * df.x0 - 2 * df.x1 + rng.normal(scale=.5, size=n)
    return df


class RegressionTest(unittest.TestCase):
    def test_ols_matches_sklearn(self):
        df = synth(); cols = ["x0", "x1", "x2"]
        fit = reg.ols(df.y.to_numpy(), reg.design(df, cols))
        sk = LinearRegression().fit(df[cols], df.y)
        np.testing.assert_allclose(fit["beta"], np.r_[sk.intercept_, sk.coef_], atol=1e-10)
        self.assertAlmostEqual(fit["r2"], sk.score(df[cols], df.y), places=10)

    def test_aic_formula(self):
        df = synth(); X = reg.design(df, ["x0"]); y = df.y.to_numpy()
        rss = reg.ols(y, X)["rss"]
        self.assertAlmostEqual(reg.aic_r(y, X), len(y) * np.log(rss / len(y)) + 4)

    def test_stepwise_recovers_planted_predictors(self):
        df = synth()
        for d in ("forward", "backward", "both"):
            sel, aic, _ = reg.stepwise(df, "y", [f"x{i}" for i in range(5)], d)
            self.assertTrue({"x0", "x1"} <= set(sel), d)
            self.assertLessEqual(len(sel), 4)

    def test_cooks_distance_matches_leave_one_out(self):
        df = synth(25, 3).head(25); cols = ["x0", "x1"]
        X, y = reg.design(df, cols), df.y.to_numpy()
        fit, dg = reg.ols(y, X), reg.diagnostics(y, X)
        for i in (0, 7, 20):
            keep = np.arange(len(y)) != i
            b_i = reg.ols(y[keep], X[keep])["beta"]
            d = ((X @ fit["beta"] - X @ b_i) ** 2).sum() / (fit["p"] * fit["s2"])
            self.assertAlmostEqual(dg["cooks"][i], d, places=10)

    def test_breusch_pagan_flags_heteroscedasticity(self):
        rng = np.random.default_rng(1); n = 400
        x = rng.uniform(1, 5, n)
        df = pd.DataFrame({"x": x})
        homo = 1 + 2 * x + rng.normal(size=n)
        hetero = 1 + 2 * x + rng.normal(size=n) * x ** 2
        X = reg.design(df, ["x"])
        self.assertGreater(reg.diagnostics(homo, X)["bp_p"], .01)
        self.assertLess(reg.diagnostics(hetero, X)["bp_p"], 1e-4)

    def test_durbin_watson_detects_autocorrelation(self):
        rng = np.random.default_rng(2); n = 300
        e = np.zeros(n)
        for t in range(1, n):
            e[t] = .8 * e[t - 1] + rng.normal()
        X = reg.design(pd.DataFrame({"x": np.arange(n, dtype=float)}), ["x"])
        self.assertLess(reg.diagnostics(5 + .01 * np.arange(n) + e, X)["durbin_watson"], 1.0)

    def test_vif_detects_collinearity(self):
        rng = np.random.default_rng(4); a = rng.normal(size=500)
        df = pd.DataFrame({"a": a, "b": a + .05 * rng.normal(size=500), "c": rng.normal(size=500)})
        v = reg.vif(df, ["a", "b", "c"])
        self.assertGreater(v["a"], 100); self.assertLess(v["c"], 1.5)


class HypothesisTest(unittest.TestCase):
    def test_chi_square_hand_computation(self):
        t = np.array([[10, 20], [30, 40]]); r = hyp.chi_square_independence(t)
        exp = np.outer(t.sum(1), t.sum(0)) / t.sum()
        self.assertAlmostEqual(r["chi2"], ((t - exp) ** 2 / exp).sum(), places=10)
        self.assertEqual(r["dof"], 1)

    def test_welch_matches_formula(self):
        a, b = np.array([4, 5, 6, 7, 9.]), np.array([6, 7, 8, 9, 10, 14.])
        r = hyp.welch_t(a, b)
        se2a, se2b = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
        self.assertAlmostEqual(r["t"], (a.mean() - b.mean()) / np.sqrt(se2a + se2b), places=10)
        self.assertAlmostEqual(r["df"], (se2a + se2b) ** 2 / (se2a ** 2 / (len(a) - 1) + se2b ** 2 / (len(b) - 1)), places=8)

    def test_anova_matches_mean_squares(self):
        g = [np.array([1, 2, 3, 4.]), np.array([3, 4, 5, 9.]), np.array([6, 8, 7, 10.])]
        r = hyp.one_way_anova(g); allv = np.concatenate(g)
        ssb = sum(len(x) * (x.mean() - allv.mean()) ** 2 for x in g)
        ssw = sum(((x - x.mean()) ** 2).sum() for x in g)
        self.assertAlmostEqual(r["F"], (ssb / 2) / (ssw / 9), places=10)
        self.assertAlmostEqual(r["eta_squared"], ssb / (ssb + ssw), places=10)

    def test_variance_test_two_sided_critical_values(self):
        stat, p, (lo, hi), reject = ex.variance_test(3.84, 50, 6.25)
        self.assertAlmostEqual(stat, 49 * 3.84 / 6.25, places=10)
        self.assertAlmostEqual(lo, 31.555, places=2); self.assertAlmostEqual(hi, 70.222, places=2)
        self.assertEqual(reject, stat < lo or stat > hi)


class ClassificationAndPCATest(unittest.TestCase):
    def test_irls_matches_sklearn(self):
        rng = np.random.default_rng(5); X = rng.normal(size=(500, 3))
        y = (rng.uniform(size=500) < 1 / (1 + np.exp(-(.5 + X @ [1., -1., .5])))).astype(int)
        beta = clf.irls(np.column_stack([np.ones(500), X]), y)
        sk = LogisticRegression(C=1e10, max_iter=10000, tol=1e-12).fit(X, y)
        np.testing.assert_allclose(beta, np.r_[sk.intercept_, sk.coef_[0]], atol=1e-3)

    def test_irls_rejects_perfect_separation(self):
        X = np.column_stack([np.ones(20), np.arange(20.)]); y = (np.arange(20) >= 10).astype(int)
        with self.assertRaises(RuntimeError):
            clf.irls(X, y)

    def test_pca_matches_sklearn(self):
        rng = np.random.default_rng(6)
        df = pd.DataFrame(rng.normal(size=(200, 4)) @ rng.normal(size=(4, 4)), columns=list("abcd"))
        ev, load_df, _ = mv.pca(df, list("abcd"))
        sk = PCA().fit((df - df.mean()) / df.std(ddof=1))
        np.testing.assert_allclose(ev.explained, sk.explained_variance_ratio_, atol=1e-10)
        np.testing.assert_allclose(np.abs(load_df.to_numpy().T), np.abs(sk.components_), atol=1e-8)


def synth_wine(n=600, seed=1):
    rng = np.random.default_rng(seed)
    cols = ["fixed_acidity", "volatile_acidity", "citric_acid", "residual_sugar", "chlorides", "free_sulfur_dioxide",
            "total_sulfur_dioxide", "density", "pH", "sulphates", "alcohol"]
    df = pd.DataFrame(rng.normal(size=(n, 11)), columns=cols)
    df["quality"] = np.where(df.alcohol + 0.5 * df.sulphates + rng.normal(scale=1.5, size=n) > 0, 6, 5)
    df.insert(0, "type", "synthetic")
    return df


class InFoldSelectionTest(unittest.TestCase):
    """Synthetic data only: verifies procedure, not wine-quality performance."""

    def test_selector_uses_only_rows_given_to_fit(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(200, 6)); y = (X[:, 0] > 0).astype(int)
        A, B = slice(0, 100), slice(100, 200)
        Xb = X.copy(); Xb[B, 3] = y[B] * 5.0 + rng.normal(size=100) * .01  # feature 3 informative only in rows B
        sel = clf.TopKCorrelated(1).fit(Xb[A], y[A])
        self.assertEqual(list(sel.support_), [0])           # unaffected by the held-out rows
        self.assertEqual(list(clf.TopKCorrelated(1).fit(Xb[B], y[B]).support_), [3])

    def test_selector_matches_numpy_corrcoef(self):
        rng = np.random.default_rng(1)
        X = rng.normal(size=(150, 8)); y = (X[:, 2] - X[:, 5] + rng.normal(size=150) > 0).astype(int)
        r = np.abs([np.corrcoef(X[:, j], y)[0, 1] for j in range(8)])
        self.assertEqual(sorted(clf.TopKCorrelated(3).fit(X, y).support_), sorted(np.argsort(-r)[:3]))

    def test_selection_inside_cv_removes_optimism_on_pure_noise(self):
        from sklearn.model_selection import StratifiedKFold, cross_val_score
        from sklearn.pipeline import Pipeline
        rng = np.random.default_rng(3)
        X = rng.normal(size=(100, 500)); y = rng.integers(0, 2, 100)   # no signal
        cv = StratifiedKFold(5, shuffle=True, random_state=0)
        lr = LogisticRegression(max_iter=2000)
        top = clf.TopKCorrelated(10).fit(X, y).transform(X)              # WRONG: selection before CV
        leaky = cross_val_score(lr, top, y, cv=cv, scoring="roc_auc").mean()
        proper = cross_val_score(Pipeline([("sel", clf.TopKCorrelated(10)), ("l", lr)]), X, y, cv=cv, scoring="roc_auc").mean()
        self.assertGreater(leaky, 0.75)
        self.assertLess(proper, 0.65)

    def test_protocol_chooses_by_cv_and_never_uses_test_labels(self):
        from sklearn.model_selection import train_test_split
        df = synth_wine()
        t1, ch1, m1, cols1, _ = clf.cv_pipeline_protocol(df)
        self.assertEqual(ch1, t1.loc[t1.cv_f1_mean.idxmax(), "model"])
        self.assertEqual(int(t1.chosen.sum()), 1)
        # replace every TEST-row feature vector by noise (labels, hence the stratified split, stay identical):
        # the CV table and chosen model must not change; only the test metrics may
        X, y = clf.prepare(df)
        _, Xte, _, _ = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
        df2 = df.copy()
        feat = [c for c in df.columns if c not in ("type", "quality")]
        df2.loc[Xte.index, feat] = np.random.default_rng(9).normal(size=(len(Xte), len(feat)))
        t2, ch2, m2, _, _ = clf.cv_pipeline_protocol(df2)
        pd.testing.assert_frame_equal(t1, t2)
        self.assertEqual(ch1, ch2)
        self.assertNotAlmostEqual(m1["f1"], m2["f1"])
        self.assertEqual(sum(m1["tn_fp_fn_tp"]), len(Xte))

    def test_fold_selection_stability_counts_sets(self):
        st = clf.fold_selection_stability(synth_wine())
        self.assertTrue(all(1 <= v <= 5 for v in st.values()))

    def test_selected_columns_reported(self):
        _, _, _, cols, _ = clf.cv_pipeline_protocol(synth_wine())
        self.assertTrue(set(cols) <= set(synth_wine().columns) - {"type", "quality"})


@unittest.skipUnless(available("boston", "airquality", "titanic", "penguins", "diamonds", "wine_red", "wine_white"),
                     "datasets not fetched; run python -m analysis.run_all")
class DatasetSanityTest(unittest.TestCase):
    def test_dimensions(self):
        self.assertEqual(load("boston").shape, (506, 14))
        self.assertEqual(len(load("diamonds")), 53940)
        self.assertEqual(len(load("titanic")), 891)
        self.assertEqual(len(load_wine()), 6497)
        aq = load("airquality").dropna(subset=["Ozone", "Solar.R", "Wind", "Temp"])
        self.assertEqual(len(aq), 111)

    def test_known_airquality_fit(self):
        aq = load("airquality").dropna(subset=["Ozone", "Solar.R", "Wind", "Temp"])
        fit = reg.ols(aq.Ozone.to_numpy(float), reg.design(aq, ["Solar.R", "Wind", "Temp"]))
        self.assertEqual(fit["n"] - fit["p"], 107)
        # cross-check against scikit-learn on the same rows
        sk = LinearRegression().fit(aq[["Solar.R", "Wind", "Temp"]], aq.Ozone)
        self.assertAlmostEqual(fit["r2"], sk.score(aq[["Solar.R", "Wind", "Temp"]], aq.Ozone), places=10)

    def test_boston_selection_excludes_chas(self):
        sel, cands = reg.boston_stepwise(load("boston"))
        self.assertNotIn("chas", cands)
        self.assertTrue((sel.n_vars <= 12).all())


if __name__ == "__main__":
    unittest.main()
