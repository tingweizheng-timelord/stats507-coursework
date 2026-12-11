# Unit tests: run with  python -m unittest discover -s tests -v  (from final_project/).

import unittest
import numpy as np
import pandas as pd
from src.config import ASPECTS, MANIFEST
from src.evaluate import metric_rows
from src.infer import sample
from src.rules import classify
from src.stats import ppi_mean, ppi_ols, weighted_ols

class RuleTests(unittest.TestCase):
    def test_explicit_complaints(self):
        r = classify("The staff were rude. Food was terrible. There were long queues.")
        for a in ["staff", "food", "wait"]:
            self.assertEqual(r["strict_" + a], 1)

    def test_praise_is_not_a_complaint(self):
        r = classify("The food was good and the queues moved quickly.")
        for a in ASPECTS:
            self.assertEqual(r["rule_" + a], 0)

    def test_negation(self):
        r = classify("The food was not terrible. There were no long queues.")
        self.assertEqual(r["strict_wait"], 0)
        self.assertEqual(r["strict_food"], 0)

class DesignTests(unittest.TestCase):
    def test_proportional_allocation(self):
        d = pd.DataFrame({"park": ["Paris"] * 20, "rating_group": ["1-2"] * 4 + ["3"] * 4 + ["4-5"] * 12,
                          "review_id": range(20)})
        s = sample(d, 10)
        self.assertEqual(len(s), 10)
        self.assertEqual(s.rating_group.value_counts().to_dict(), {"4-5": 6, "1-2": 2, "3": 2})

    def test_frozen_manifest(self):
        m = pd.read_csv(MANIFEST)
        self.assertEqual(m.review_id.nunique(), 300)
        self.assertEqual(m.split.value_counts().to_dict(), {"test": 200, "dev": 100})
        self.assertEqual(m.groupby("split").stratum.nunique().to_dict(), {"dev": 9, "test": 9})
        self.assertEqual(int(m.repeat.sum()), 30)

class MetricTests(unittest.TestCase):
    def test_macro_f1(self):
        y = pd.DataFrame([[1, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0]], columns=ASPECTS)
        rows = metric_rows(y, y.to_numpy())
        self.assertEqual(rows[0]["f1"], 1)
        self.assertAlmostEqual(rows[-1]["f1"], 2 / 6)

class PredictionPoweredTests(unittest.TestCase):
    # Differential misclassification biases the naive slope; the PPI estimator removes the bias.

    def test_ppi_regression_is_unbiased(self):
        rng = np.random.default_rng(1)
        naive, ppi, cover = [], [], 0
        reps = 120
        for _ in range(reps):
            N = 20000
            z = rng.binomial(1, 0.15, N)
            y = 4.4 - 1.0 * z + rng.normal(0, 1, N)
            zh = np.where(z == 1, rng.binomial(1, 0.7, N), rng.binomial(1, np.clip(0.03 + 0.08 * (y < 3.5), 0, 1)))
            X, Xh = np.c_[np.ones(N), z], np.c_[np.ones(N), zh]
            S, T = rng.choice(N, 3000, replace=False), rng.choice(N, 300, replace=False)
            wS, vT = np.full(3000, N / 3000), np.full(300, N / 300)
            naive.append(weighted_ols(y[S], Xh[S], wS, np.zeros(3000))[0][1])
            th, cov = ppi_ols(y[S], Xh[S], wS, np.zeros(3000), y[T], X[T], Xh[T], vT, np.zeros(300), N)
            ppi.append(th[1])
            se = np.sqrt(cov[1, 1])
            cover += th[1] - 1.96 * se < -1.0 < th[1] + 1.96 * se
        self.assertGreater(np.mean(naive), -0.9)
        self.assertAlmostEqual(np.mean(ppi), -1.0, delta=0.05)
        self.assertGreater(cover / reps, 0.88)

    def test_ppi_mean(self):
        rng = np.random.default_rng(2)
        z = rng.binomial(1, 0.2, 10000)
        zh = np.where(rng.random(10000) < 0.1, 1 - z, z)
        S, T = np.arange(10000), rng.choice(10000, 500, replace=False)
        est, se = ppi_mean(zh[S], np.ones(10000), np.zeros(10000), z[T], zh[T], np.full(500, 20.0), np.zeros(500))
        self.assertLess(abs(est - z.mean()), 4 * se)

if __name__ == "__main__":
    unittest.main()
