from __future__ import annotations

import unittest

import numpy as np

from ml.objectives import asymmetric_mae_objective, resolve_objective


class DummyDataset:
    def __init__(self, label):
        self._label = np.asarray(label, dtype=float)

    def get_label(self):
        return self._label


class ObjectiveTests(unittest.TestCase):
    def test_resolve_objective_backward_compatible_regression_l1(self):
        cfg = {"model": {"params": {"objective": "regression_l1", "n_estimators": 100}}}
        patch, fobj = resolve_objective(cfg)
        self.assertIsNone(fobj)
        self.assertEqual(patch["objective"], "regression_l1")
        self.assertEqual(patch["metric"], "l1")

    def test_resolve_objective_quantile(self):
        cfg = {"model": {"objective": "quantile", "objective_params": {"alpha": 0.6}}}
        patch, fobj = resolve_objective(cfg)
        self.assertIsNone(fobj)
        self.assertEqual(patch["objective"], "quantile")
        self.assertAlmostEqual(float(patch["alpha"]), 0.6)

    def test_resolve_objective_tweedie(self):
        cfg = {"model": {"objective": "tweedie", "objective_params": {"tweedie_variance_power": 1.3}}}
        patch, fobj = resolve_objective(cfg)
        self.assertIsNone(fobj)
        self.assertEqual(patch["objective"], "tweedie")
        self.assertAlmostEqual(float(patch["tweedie_variance_power"]), 1.3)

    def test_asymmetric_objective_penalizes_underforecast_more(self):
        fobj = asymmetric_mae_objective(under_weight=3.0)
        ds = DummyDataset([10.0, 10.0])
        preds = np.array([12.0, 8.0])  # over, under
        grad, hess = fobj(preds, ds)
        self.assertEqual(float(grad[0]), 1.0)
        self.assertEqual(float(grad[1]), -3.0)
        self.assertTrue(np.allclose(hess, 1.0))

    def test_asymmetric_objective_reduces_underforecast_bias_on_toy(self):
        rng = np.random.default_rng(0)
        x = rng.normal(size=300)
        y = np.maximum(0.0, 2.0 * x + 1.0)
        # start below target
        pred = np.zeros_like(y)
        fobj = asymmetric_mae_objective(under_weight=4.0)
        ds = DummyDataset(y)
        lr = 0.1
        for _ in range(200):
            grad, _ = fobj(pred, ds)
            pred = np.clip(pred - lr * grad, 0.0, None)
        bias = (pred.sum() - y.sum()) / y.sum()
        self.assertGreater(bias, -0.05)


if __name__ == "__main__":
    unittest.main()
