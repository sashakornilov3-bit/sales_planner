from __future__ import annotations

import unittest

import pandas as pd

from experiments.entity_wape_study import (
    _level_metrics,
    _merge,
    _render_markdown,
    _verdict,
)
from storage import load_yaml_config


def _predictions(wape_value: float) -> pd.DataFrame:
    """Две fold-строки: заданный WAPE при нулевом среднем смещении."""
    actual = 100.0
    return pd.DataFrame(
        {
            "Клиент": ["C1", "C1"],
            "Номенклатура": ["SKU1", "SKU1"],
            "Дата": pd.to_datetime(["2023-10-18", "2023-10-25"]),
            "fold": [1, 2],
            "y_true_nonpromo": [actual, actual],
            "y_pred_raw": [
                actual * (1.0 + wape_value),
                actual * (1.0 - wape_value),
            ],
        }
    )


class EntityWapeStudyTests(unittest.TestCase):
    """Проверяет чистые функции исследования без запуска обучения."""

    def test_merge_replaces_objective_params(self) -> None:
        base = {
            "model": {"objective": "tweedie", "objective_params": {"tweedie_variance_power": 1.3}},
            "features": {"lags": [1, 2]},
        }
        merged = _merge(base, {"model": {"objective": "quantile", "objective_params": {"alpha": 0.55}}})
        self.assertEqual(merged["model"]["objective_params"], {"alpha": 0.55})
        self.assertEqual(merged["features"]["lags"], [1, 2])
        self.assertEqual(base["model"]["objective"], "tweedie")

    def test_level_metrics_are_mean_of_fold(self) -> None:
        metrics = _level_metrics(_predictions(0.2))
        self.assertAlmostEqual(metrics["entity_week"]["wape_mean"], 0.2)
        self.assertAlmostEqual(metrics["client_week"]["wape_mean"], 0.2)
        self.assertAlmostEqual(metrics["portfolio_week"]["wape_mean"], 0.2)
        self.assertAlmostEqual(metrics["portfolio_week"]["bias_mean"], 0.0)
        self.assertEqual(len(metrics["entity_week"]["folds"]), 2)

    def test_verdict_fails_when_target_not_reached(self) -> None:
        grid = {
            "target_wape": 0.15,
            "max_fold_wape": 0.2,
            "bias_limit": 0.03,
        }
        results = [{
            "name": "candidate",
            "run_id": "abc",
            "metrics": _level_metrics(_predictions(0.3)),
        }]
        verdict = _verdict(grid, results)
        self.assertEqual(verdict["status"], "fail")
        self.assertIn("15%", verdict["reason"])

    def test_verdict_passes_only_with_all_guards(self) -> None:
        grid = {
            "target_wape": 0.15,
            "max_fold_wape": 0.2,
            "bias_limit": 0.03,
        }
        results = [{
            "name": "candidate",
            "run_id": "abc",
            "metrics": _level_metrics(_predictions(0.1)),
        }]
        self.assertEqual(_verdict(grid, results)["status"], "pass")
        grid["bias_limit"] = 0.05
        self.assertEqual(_verdict(grid, results)["status"], "pass")
        grid["bias_limit"] = 0.03
        results[0]["metrics"]["client_week"]["bias_mean"] = -0.04
        self.assertEqual(_verdict(grid, results)["status"], "fail")

    def test_render_markdown_contains_verdict_and_folds(self) -> None:
        grid = load_yaml_config("configs/entity_wape_grid.yaml")
        results = [{
            "name": "candidate",
            "run_id": "abc",
            "seed": 42,
            "metrics": _level_metrics(_predictions(0.3)),
            "bootstrap": {"low": 0.2, "high": 0.4},
        }]
        report = {
            "grid": grid,
            "variants": results,
            "best_folds": results[0]["metrics"]["entity_week"]["folds"],
            "allocation": {"wape_mean": 0.5},
            "verdict": _verdict(grid, results),
        }
        text = _render_markdown(report)
        self.assertIn("FAIL", text)
        self.assertIn("| 1 | 0.3000 |", text)
        self.assertIn("0.5000", text)

    def test_grid_keeps_honest_fold_settings(self) -> None:
        grid = load_yaml_config("configs/entity_wape_grid.yaml")
        base = load_yaml_config(str(grid["base_config"]))
        self.assertEqual(base["validation"]["n_folds"], 4)
        self.assertEqual(base["validation"]["embargo_days"], 7)
        self.assertFalse(base["features"]["allow_yearly_lag"])
        self.assertGreaterEqual(len(grid["variants"]), 5)


if __name__ == "__main__":
    unittest.main()
